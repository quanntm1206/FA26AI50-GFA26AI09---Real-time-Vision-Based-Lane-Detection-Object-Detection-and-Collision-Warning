"""Tests of scripts/phone/score_g3_frame.py (per-frame lane G3 agreement): synthetic lanes only."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import score_g3_frame as g3  # noqa: E402

W, H = 1000, 720
CROP_TOP, CROP_H = 120, 600          # y_ref = 120 + 0.85 * 600 = 630


def lane(x_bottom, x_top=None, y0=700.0, y1=400.0, n=31):
    x_top = x_bottom if x_top is None else x_top
    ys = np.linspace(y0, y1, n)
    return np.stack([np.linspace(x_bottom, x_top, n), ys], 1)


def shifted(ln, dx):
    return ln + np.array([dx, 0.0])


def test_identical_lanes_agree():
    lanes = [lane(300, 450), lane(700, 550)]
    r = g3.frame_agree(lanes, [l.copy() for l in lanes], W, H, CROP_TOP, CROP_H)
    assert r == {"left": True, "right": True, "agree": True}


def test_shift_005w_disagrees_and_003w_agrees():
    ref = [lane(300, 450), lane(700, 550)]
    far = g3.frame_agree([shifted(l, 0.05 * W) for l in ref], ref, W, H, CROP_TOP, CROP_H)
    assert far == {"left": False, "right": False, "agree": False}
    near = g3.frame_agree([shifted(l, 0.03 * W) for l in ref], ref, W, H, CROP_TOP, CROP_H)
    assert near == {"left": True, "right": True, "agree": True}


def test_missing_ego_side_on_one_only_disagrees():
    ref = [lane(300, 450), lane(700, 550)]
    r = g3.frame_agree([ref[0]], ref, W, H, CROP_TOP, CROP_H)
    assert r == {"left": True, "right": False, "agree": False}
    r = g3.frame_agree(ref, [ref[1]], W, H, CROP_TOP, CROP_H)
    assert r == {"left": False, "right": True, "agree": False}


def test_both_missing_agrees():
    assert g3.frame_agree([], [], W, H, CROP_TOP, CROP_H) == {"left": True, "right": True, "agree": True}
    # lanes that do not reach y_ref count as missing
    short = lane(300, 300, y0=500.0, y1=400.0)
    assert g3.frame_agree([short], [], W, H, CROP_TOP, CROP_H)["agree"] is True


def test_parse_lanes_round_trip_with_kotlin_example():
    s = "100.0:600.0;110.0:590.0|900.0:600.0;890.0:590.0"
    lanes = g3.parse_lanes(s)
    assert len(lanes) == 2
    np.testing.assert_allclose(lanes[0], [[100.0, 600.0], [110.0, 590.0]])
    np.testing.assert_allclose(lanes[1], [[900.0, 600.0], [890.0, 590.0]])
    assert g3.encode_lanes(lanes) == s
    assert g3.parse_lanes("") == []


def test_parse_lanes_sorts_y_descending():
    (ln,) = g3.parse_lanes("110.0:590.0;100.0:600.0;105.0:595.0")
    assert list(ln[:, 1]) == [600.0, 595.0, 590.0]
    assert list(ln[:, 0]) == [100.0, 105.0, 110.0]


def test_x_at_interpolates_inside_range_only():
    ln = g3.parse_lanes("100.0:600.0;200.0:500.0")[0]
    assert g3.x_at(ln, 550.0) == pytest.approx(150.0)
    assert g3.x_at(ln, 600.0) == pytest.approx(100.0)
    assert g3.x_at(ln, 601.0) is None
    assert g3.x_at(ln, 499.0) is None


def test_ego_pair_picks_nearest_each_side():
    a, b, c, d = lane(100), lane(400), lane(600), lane(900)
    left, right = g3.ego_pair([a, b, c, d], W, 630.0)
    assert left is b and right is c
    assert g3.ego_pair([a, b], W, 630.0) == (b, None)
    assert g3.ego_pair([c, d], W, 630.0) == (None, c)
    # x == w/2 counts as right
    mid = lane(500)
    assert g3.ego_pair([mid], W, 630.0) == (None, mid)


def test_side_agree_none_cases_and_no_shared_row():
    a = lane(300, y0=700.0, y1=600.0)
    assert g3.side_agree(None, None, 630.0, 40.0) is True
    assert g3.side_agree(a, None, 630.0, 40.0) is False
    assert g3.side_agree(None, a, 630.0, 40.0) is False
    top = lane(300, y0=500.0, y1=400.0)         # rows 630..600 only; top has none of them -> no shared row
    assert g3.side_agree(a, top, 630.0, 40.0) is False


def test_side_agree_mean_over_rows_down_to_shorter_lane():
    a = lane(300, y0=700.0, y1=400.0)
    b = lane(300, y0=700.0, y1=600.0)           # rows 630..600 only; constant 30 px offset
    assert g3.side_agree(a, shifted(b, 30.0), 630.0, 40.0) is True
    assert g3.side_agree(a, shifted(b, 50.0), 630.0, 40.0) is False


def test_summarize_rates_by_hand():
    rows = [
        {"left": True, "right": True},
        {"left": True, "right": False},
        {"left": False, "right": False},
        {"left": True, "right": True},
    ]
    s = g3.summarize(rows)
    assert s == {"n": 4, "agree_rate": 0.5, "left_rate": 0.75, "right_rate": 0.5}
    assert g3.summarize([])["n"] == 0


def test_app_crop_matches_cropspec():
    assert g3.app_crop(1280, 720, 0.3) == (216, 460)
    assert g3.app_crop(1280, 720, 0.9) == (260, 460)

