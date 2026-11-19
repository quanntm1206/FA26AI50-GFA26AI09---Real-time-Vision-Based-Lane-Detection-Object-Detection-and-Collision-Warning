"""Tests of scripts/phone/score_g3_frame.py (per-frame lane G3 agreement): synthetic lanes only."""

import json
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



# ---------------------------------------------------------------- G4 (amendment_5): mean |dx| with vehicle-box rows excluded

def ramp_pair():
    """run lane vertical at x = 300; reference x = 300 + 0.1 * (630 - y): dx = 0, 1, 2, ... 23 at the rows 630, 620, ... 400."""
    run = lane(300, 300, y0=700.0, y1=400.0)
    ref = np.array([[293.0, 700.0], [323.0, 400.0]])
    return run, ref


def test_g4_side_mean_without_boxes():
    run, ref = ramp_pair()
    mean, used, excl = g3.g4_side(run, ref, 630.0)
    assert (used, excl) == (24, 0)
    assert mean == pytest.approx(11.5)
    assert g3.g4_side(run, run.copy(), 630.0)[0] == pytest.approx(0.0)
    assert g3.g4_side(run, shifted(run, 12.0), 630.0)[0] == pytest.approx(12.0)


def test_g4_side_excludes_rows_inside_a_vehicle_box_of_the_run_lane():
    run, ref = ramp_pair()
    boxes = np.array([[290.0, 600.0, 310.0, 630.0]])            # run x = 300 is inside for the rows 630, 620, 610, 600
    mean, used, excl = g3.g4_side(run, ref, 630.0, boxes)
    assert (used, excl) == (20, 4)
    assert mean == pytest.approx(13.5)                          # dx 4 .. 23
    # a box beside the lane excludes nothing; the test is on the RUN lane point, not on the reference point
    assert g3.g4_side(run, ref, 630.0, np.array([[320.0, 0.0, 340.0, 1000.0]]))[1:] == (24, 0)
    ref_in = np.array([[293.0, 700.0], [323.0, 400.0]])
    assert g3.g4_side(run, ref_in, 630.0, np.array([[310.0, 0.0, 330.0, 1000.0]]))[1:] == (24, 0)


def test_g4_side_all_rows_excluded_or_missing_side_has_no_value():
    run, ref = ramp_pair()
    mean, used, excl = g3.g4_side(run, ref, 630.0, np.array([[0.0, 0.0, 1000.0, 1000.0]]))
    assert mean is None and used == 0 and excl == 24
    assert g3.g4_side(None, ref, 630.0) == (None, 0, 0)
    assert g3.g4_side(run, None, 630.0) == (None, 0, 0)
    assert g3.g4_side(run, np.zeros((0, 2)), 630.0) == (None, 0, 0)


def test_frame_g4_sides_present_in_both_only():
    ref = [lane(300, 450), lane(700, 550)]
    both = g3.frame_g4([shifted(l, 7.0) for l in ref], ref, W, CROP_TOP, CROP_H)
    assert both["left"] == pytest.approx(7.0) and both["right"] == pytest.approx(7.0) and both["excluded"] == 0
    one = g3.frame_g4([ref[0]], ref, W, CROP_TOP, CROP_H)
    assert one["left"] == pytest.approx(0.0) and one["right"] is None
    none = g3.frame_g4([], ref, W, CROP_TOP, CROP_H)
    assert none == {"left": None, "right": None, "excluded": 0}


def test_g4_stats_by_hand():
    rows = [{"left": 10.0, "right": 20.0, "excluded": 3}, {"left": 30.0, "right": 40.0, "excluded": 2},
            {"left": None, "right": None, "excluded": 5}]
    s = g3.g4_stats(rows)
    assert s["g4_mean_px"] == pytest.approx(25.0)
    assert s["g4_p50_px"] == pytest.approx(25.0)
    assert s["g4_p90_px"] == pytest.approx(37.0)
    assert (s["g4_frames"], s["g4_sides"], s["g4_excluded_rows"]) == (2, 4, 10)
    empty = g3.g4_stats([])
    assert empty["g4_mean_px"] is None and empty["g4_p50_px"] is None and empty["g4_p90_px"] is None
    assert empty["g4_frames"] == 0 and empty["g4_excluded_rows"] == 0


TRACK_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"


def write_tracks(path, rows):
    """rows: (video_ms, cls, conf, x1, y1, x2, y2, predicted)."""
    lines = [TRACK_HEADER]
    for i, (ms, cls, conf, x1, y1, x2, y2, pred) in enumerate(rows):
        lines.append(f"{i},{i},{ms},{i},{cls},{conf},{x1},{y1},{x2},{y2},,,,0,0,,{pred}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def test_run_boxes_filter_and_nearest_frame(tmp_path):
    p = tmp_path / "tracks.csv"
    write_tracks(p, [
        (0, "car", 0.9, 10, 10, 20, 20, 0),
        (0, "person", 0.9, 30, 30, 40, 40, 0),          # not a vehicle
        (0, "truck", 0.2, 50, 50, 60, 60, 0),           # conf < 0.3
        (100, "bus", 0.5, 70, 70, 80, 80, 0),
        (100, "car", 0.9, 90, 90, 99, 99, 1),           # predicted row: not real
        (150, "motorcycle", 0.3, 1, 2, 3, 4, 1),        # a frame with predicted rows only does not exist
    ])
    rb = g3.read_run_boxes(p)
    np.testing.assert_allclose(rb.vehicle_boxes_at(10), [[10, 10, 20, 20]])
    np.testing.assert_allclose(rb.vehicle_boxes_at(60), [[70, 70, 80, 80]])
    np.testing.assert_allclose(rb.vehicle_boxes_at(50), [[10, 10, 20, 20]])      # tie -> earlier frame
    np.testing.assert_allclose(rb.vehicle_boxes_at(9999), [[70, 70, 80, 80]])
    assert g3.read_run_boxes(tmp_path / "missing.csv") is None
    assert g3.RunBoxes({}).vehicle_boxes_at(0).shape == (0, 4)


def test_run_boxes_missing_column_fails_closed(tmp_path):
    p = tmp_path / "tracks.csv"
    p.write_text("video_ms,cls\n0,car\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        g3.read_run_boxes(p)


def _items_and_refs():
    """two lane results at 0 / 100 ms; run left lane 20 px right of the reference, right lane identical."""
    w, h = 1000, 720
    top, ch = g3.app_crop(w, h, 0.17)
    left, right = lane(300, 300, y0=720.0, y1=100.0), lane(700, 700, y0=720.0, y1=100.0)
    ref = [shifted(left, -20.0), right.copy()]
    items = [{"seq": i, "video_ms": ms, "img_w": w, "img_h": h, "lanes": g3.encode_lanes([left, right])} for i, ms in enumerate((0, 100))]
    return items, [ref, [r.copy() for r in ref]], top, ch


def test_score_items_keeps_g3_rows_and_adds_g4():
    items, refs, top, ch = _items_and_refs()
    rows, g4 = g3.score_items(items, refs, None, 0.17)
    assert [(r["seq"], r["video_ms"]) for r in rows] == [(0, 0), (1, 100)]
    assert all(set(r) == {"seq", "video_ms", "left", "right"} for r in rows)
    assert all(r["left"] is True and r["right"] is True for r in rows)       # 20 px < 0.04 * 1000
    s = g3.g4_stats(g4)
    assert s["g4_mean_px"] == pytest.approx(10.0) and s["g4_p50_px"] == pytest.approx(10.0)
    assert (s["g4_frames"], s["g4_sides"], s["g4_excluded_rows"]) == (2, 4, 0)


def test_score_items_excludes_rows_with_the_tracks_frame_nearest_to_each_result():
    items, refs, top, ch = _items_and_refs()
    # a vehicle covering the whole left lane in the frame at 90 ms (nearest to the 100 ms result only); nothing at 0 ms
    rb = g3.RunBoxes({0: [(0.0, 0.0, 10.0, 10.0, 0.9, "car")], 90: [(280.0, 0.0, 320.0, 1000.0, 0.9, "car")]})
    rows, g4 = g3.score_items(items, refs, rb, 0.17)
    assert g4[0]["left"] == pytest.approx(20.0) and g4[0]["excluded"] == 0
    assert g4[1]["left"] is None and g4[1]["right"] == pytest.approx(0.0)
    assert g4[1]["excluded"] == 33                                           # rows 427.15 .. 107.15 every 10 px
    assert [r["left"] for r in rows] == [True, True]                         # G3 is not affected by the boxes
    s = g3.g4_stats(g4)
    assert (s["g4_frames"], s["g4_sides"], s["g4_excluded_rows"]) == (2, 3, 33)
    assert s["g4_mean_px"] == pytest.approx(20.0 / 3)


def test_hud_jsonl_scored_against_the_nearest_lane_result(tmp_path):
    items, refs, top, ch = _items_and_refs()
    left, right = lane(300, 300, y0=720.0, y1=100.0), lane(700, 700, y0=720.0, y1=100.0)
    hud_path = tmp_path / "hud_lanes.jsonl"
    exact = g3.encode_lanes([shifted(left, -20.0), right])               # = reference
    hud_path.write_text("".join(json.dumps({"video_ms": ms, "lanes": s}) + "\n" for ms, s in (
        (130, exact), (30, exact), (50, g3.encode_lanes([left, right])), (70, "")
    )), encoding="utf-8")
    hud = g3.read_hud_jsonl(hud_path)
    assert [h["video_ms"] for h in hud] == [30, 50, 70, 130]               # ascending
    r = g3.score_hud(hud, items, refs, None, 0.17)
    # nearest result: 30 -> 0 (30), 50 -> 0 (tie, earlier: 50), 70 -> 100 (30), 130 -> 100 (30)
    assert r["n"] == 4
    assert r["time_offset_ms_p50"] == pytest.approx(30.0)
    assert r["time_offset_ms_p95"] == pytest.approx(30.0 + 0.85 * 20.0)    # numpy linear percentile of [30, 30, 30, 50]
    assert r["g4_frames"] == 3 and r["g4_sides"] == 6                       # the empty HUD frame has no side
    assert r["g4_mean_px"] == pytest.approx(20.0 / 6)                       # only the 50 ms frame (left 20 px) is off
    assert r["agree_rate"] == pytest.approx(0.75)                           # 20 px < 40 px agrees; the empty HUD frame disagrees
    assert g3.score_hud([], items, refs, None, 0.17)["time_offset_ms_p50"] is None


def test_hud_frames_use_the_tracks_frame_nearest_to_the_hud_frame():
    items, refs, top, ch = _items_and_refs()
    left, right = lane(300, 300, y0=720.0, y1=100.0), lane(700, 700, y0=720.0, y1=100.0)
    lanes_s = g3.encode_lanes([left, right])
    rb = g3.RunBoxes({40: [(280.0, 0.0, 320.0, 1000.0, 0.9, "bus")]})
    r = g3.score_hud([{"video_ms": 45, "lanes": lanes_s}], items, refs, rb, 0.17)
    assert r["g4_excluded_rows"] == 33 and r["g4_sides"] == 1
