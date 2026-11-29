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


# ---------------------------------------------------------------- amendment_6: NL / JA / OV, --window-min

def test_nl_empty_reference_with_a_drawn_ego_lane():
    run = [lane(300, 300, y0=700.0, y1=100.0), lane(700, 700, y0=700.0, y1=100.0)]
    r = g3.frame_extra(run, [], W, CROP_TOP, CROP_H)
    assert r["nl"] is True and r["ref_empty"] is True
    # a reference lane that does not reach y_ref is no ego pair either
    short = lane(300, 300, y0=500.0, y1=400.0)
    assert g3.frame_extra(run, [short], W, CROP_TOP, CROP_H)["nl"] is True
    # one drawn side is enough
    assert g3.frame_extra(run[:1], [], W, CROP_TOP, CROP_H)["nl"] is True


def test_nl_not_counted_when_reference_has_a_side_or_run_draws_nothing():
    run = [lane(300, 300, y0=700.0, y1=100.0), lane(700, 700, y0=700.0, y1=100.0)]
    r = g3.frame_extra(run, [lane(300)], W, CROP_TOP, CROP_H)           # reference has the left side only
    assert r["nl"] is False and r["ref_empty"] is False
    r = g3.frame_extra([], [], W, CROP_TOP, CROP_H)                     # both empty: reference empty, nothing drawn
    assert r["nl"] is False and r["ref_empty"] is True
    r = g3.frame_extra([lane(300, 300, y0=500.0, y1=400.0)], [], W, CROP_TOP, CROP_H)   # drawn lane does not reach y_ref: no ego side
    assert r["nl"] is False and r["ref_empty"] is True


def test_ja_straight_and_exact_quadratic_lanes_have_zero_residual():
    assert g3.lane_ja(lane(300, 450)) == pytest.approx(0.0, abs=1e-6)
    ys = np.linspace(700.0, 400.0, 9)
    quad = np.stack([200.0 + 0.001 * (ys - 500.0) ** 2, ys], 1)
    assert g3.lane_ja(quad) == pytest.approx(0.0, abs=1e-6)
    assert g3.lane_ja(quad[::-1]) == pytest.approx(0.0, abs=1e-6)     # point order does not matter


def test_ja_noisy_lane_matches_numpy_polyfit_and_short_lane_is_skipped():
    ln = lane(300, 300, y0=700.0, y1=400.0, n=31)
    ln[:, 0] += 3.0 * np.where(np.arange(31) % 2 == 0, 1.0, -1.0)
    c = np.polyfit(ln[:, 1], ln[:, 0], 2)
    expected = float(np.sqrt(np.mean((ln[:, 0] - np.polyval(c, ln[:, 1])) ** 2)))
    got = g3.lane_ja(ln)
    assert got == pytest.approx(expected, rel=1e-6)
    assert 2.5 < got <= 3.0
    assert g3.lane_ja(lane(300, 450, n=4)) is None
    assert g3.lane_ja(lane(300, 450, n=5)) == pytest.approx(0.0, abs=1e-6)     # 5 points are scored
    assert g3.lane_ja(np.zeros((0, 2))) is None


def test_ja_frame_marks_ego_and_adjacent_lanes():
    noisy = lane(100, 100, y0=700.0, y1=400.0)
    noisy[:, 0] += 4.0 * np.where(np.arange(len(noisy)) % 2 == 0, 1.0, -1.0)
    run = [noisy, lane(300, 300, y0=700.0, y1=100.0), lane(700, 700, y0=700.0, y1=100.0), lane(900, 900, n=3)]
    r = g3.frame_extra(run, [], W, CROP_TOP, CROP_H)
    assert [ego for _, ego in r["ja"]] == [False, True, True]            # the 3-point lane has no JA
    assert r["ja"][0][0] > 3.0 and r["ja"][1][0] == pytest.approx(0.0, abs=1e-6)


def test_ov_lane_over_a_lead_box_by_hand():
    run = [lane(300, 300, y0=700.0, y1=100.0), lane(700, 700, y0=700.0, y1=100.0), lane(100, 100, y0=700.0, y1=100.0)]
    # y = 700, 680, ... 100 (31 points per lane); the left ego lane is inside the box x-range; the box bottom edge is y = 400
    box = (280.0, 300.0, 320.0, 400.0)
    r = g3.frame_extra(run, [], W, CROP_TOP, CROP_H, box)
    # points with y < 400: 380, 360, ... 100 = 15 (the point at y == 400 is on the edge, not above; points above the box top count too);
    # the right ego lane (x = 700) is outside the box and the lane at x = 100 is not an ego lane
    assert r["ov"] == (15, 62)
    assert g3.frame_extra(run, [], W, CROP_TOP, CROP_H, None)["ov"] is None      # no lead: frame not counted


def test_ov_box_is_widened_by_10_percent_of_its_width_on_each_side():
    box = (280.0, 300.0, 320.0, 400.0)                                 # width 40 -> x in [276, 324]
    assert g3.ego_over_lead([lane(323, 323, y0=700.0, y1=100.0)], box) == (15, 31)
    assert g3.ego_over_lead([lane(277, 277, y0=700.0, y1=100.0)], box) == (15, 31)
    assert g3.ego_over_lead([lane(325, 325, y0=700.0, y1=100.0)], box) == (0, 31)
    assert g3.ego_over_lead([lane(275, 275, y0=700.0, y1=100.0)], box) == (0, 31)
    assert g3.ego_over_lead([None, None], box) == (0, 0)
    # a lane entirely below the box bottom edge is not over it
    assert g3.ego_over_lead([lane(300, 300, y0=700.0, y1=410.0)], box)[0] == 0


def test_extra_stats_by_hand():
    frames = [
        {"nl": True, "ref_empty": True, "ja": [(1.0, True), (3.0, False)], "ov": (15, 62)},
        {"nl": False, "ref_empty": True, "ja": [(5.0, False), (7.0, False)], "ov": (5, 38)},
        {"nl": False, "ref_empty": False, "ja": [], "ov": None},
    ]
    s = g3.extra_stats(frames)
    assert s["nl_rate"] == pytest.approx(1 / 3) and s["nl_frames"] == 1 and s["ref_empty_frames"] == 2
    assert s["ja_p50_px"] == pytest.approx(4.0) and s["ja_p90_px"] == pytest.approx(6.4) and s["ja_lanes"] == 4
    assert s["ja_adj_p90_px"] == pytest.approx(6.6) and s["ja_adj_lanes"] == 3         # lanes 3, 5, 7
    assert (s["ov_points"], s["ego_points"], s["ov_frames"]) == (20, 100, 2)
    assert s["ov_rate"] == pytest.approx(0.2)
    e = g3.extra_stats([])
    assert e["nl_rate"] is None and e["ja_p50_px"] is None and e["ja_p90_px"] is None and e["ja_adj_p90_px"] is None
    assert e["ov_rate"] is None and (e["nl_frames"], e["ja_lanes"], e["ov_points"], e["ego_points"]) == (0, 0, 0, 0)


def write_lead_tracks(path, rows):
    """rows: (video_ms, is_lead, x1, y1, x2, y2, predicted)."""
    lines = [TRACK_HEADER]
    for i, (ms, lead, x1, y1, x2, y2, pred) in enumerate(rows):
        lines.append(f"{i},{i},{ms},{i},car,0.9,{x1},{y1},{x2},{y2},,,,0,{lead},,{pred}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def test_lead_boxes_nearest_frame_and_no_lead(tmp_path):
    p = tmp_path / "tracks.csv"
    write_lead_tracks(p, [
        (0, 0, 1, 1, 2, 2, 0),                 # frame 0: a car that is not the lead
        (100, 0, 5, 5, 6, 6, 0),
        (100, 1, 280, 300, 320, 400, 0),       # frame 100: lead
        (200, 1, 10, 20, 30, 40, 1),           # frame 200: lead (a predicted row counts)
    ])
    lb = g3.read_lead_boxes(p)
    assert lb.lead_at(0) is None and lb.lead_at(40) is None            # nearest frame 0 has no lead
    assert lb.lead_at(60) == (280.0, 300.0, 320.0, 400.0)
    assert lb.lead_at(50) is None                                      # tie 0 / 100 -> earlier frame
    assert lb.lead_at(150) == (280.0, 300.0, 320.0, 400.0)             # tie 100 / 200 -> earlier frame
    assert lb.lead_at(151) == (10.0, 20.0, 30.0, 40.0)
    assert lb.lead_at(99999) == (10.0, 20.0, 30.0, 40.0)
    assert g3.read_lead_boxes(tmp_path / "missing.csv") is None
    assert g3.LeadBoxes({}).lead_at(0) is None


def test_lead_boxes_missing_column_fails_closed(tmp_path):
    p = tmp_path / "tracks.csv"
    p.write_text("video_ms,x1,y1,x2,y2\n0,1,2,3,4\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        g3.read_lead_boxes(p)


def test_score_extra_uses_the_lead_of_the_tracks_frame_nearest_to_each_result():
    items, refs, top, ch = _items_and_refs()              # results at 0 / 100 ms, reference non-empty
    lb = g3.LeadBoxes({0: None, 90: (280.0, 300.0, 320.0, 400.0)})
    fr = g3.score_extra(items, refs, lb, 0.17)
    assert fr[0]["ov"] is None                            # nearest frame (0 ms) has no lead
    left = lane(300, 300, y0=720.0, y1=100.0)
    assert fr[1]["ov"] == (int((left[:, 1] < 400.0).sum()), 62)
    assert all(f["nl"] is False and f["ref_empty"] is False for f in fr)
    assert g3.extra_stats(fr)["ov_frames"] == 1
    assert g3.score_extra(items, refs, None, 0.17)[0]["ov"] is None
    # existing outputs of score_items are unchanged by the extra pass
    rows, g4 = g3.score_items(items, refs, None, 0.17)
    assert all(set(r) == {"seq", "video_ms", "left", "right"} for r in rows)


def test_score_extra_nl_on_a_road_without_markings():
    items, _, top, ch = _items_and_refs()
    fr = g3.score_extra(items, [[], []], None, 0.17)       # CLRNet draws nothing, the app draws an ego pair
    s = g3.extra_stats(fr)
    assert (s["nl_frames"], s["ref_empty_frames"]) == (2, 2) and s["nl_rate"] == pytest.approx(1.0)


def test_hud_block_has_nl_ja_ov():
    items, refs, top, ch = _items_and_refs()
    left, right = lane(300, 300, y0=720.0, y1=100.0), lane(700, 700, y0=720.0, y1=100.0)
    hud = [{"video_ms": 45, "lanes": g3.encode_lanes([left, right])}]
    lb = g3.LeadBoxes({40: (280.0, 300.0, 320.0, 400.0)})
    r = g3.score_hud(hud, items, refs, None, 0.17, lb)
    assert r["nl_rate"] == pytest.approx(0.0) and r["nl_frames"] == 0
    assert r["ja_lanes"] == 2 and r["ja_p90_px"] == pytest.approx(0.0, abs=1e-6) and r["ja_adj_p90_px"] is None
    assert (r["ov_points"], r["ego_points"]) == (int((left[:, 1] < 400.0).sum()), 62)
    assert r["ov_rate"] == pytest.approx(r["ov_points"] / 62)
    # without a lead structure OV has no value and the G3 / G4 keys stay as before
    r0 = g3.score_hud(hud, items, refs, None, 0.17)
    assert r0["ov_rate"] is None and r0["ego_points"] == 0 and r0["n"] == 1 and r0["agree_rate"] == pytest.approx(1.0)
    # empty reference: NL on the HUD lanes
    assert g3.score_hud(hud, items, [[], []], None, 0.17)["nl_frames"] == 1


def test_window_min_selects_clip_minutes_by_video_ms():
    assert g3.parse_window_min("5,15") == (5.0, 15.0)
    assert g3.parse_window_min("0,1e9") == g3.DEFAULT_WINDOW_MIN
    for bad in ("15,5", "5,5", "x", "5", "-1,5"):
        with pytest.raises(SystemExit):
            g3.parse_window_min(bad)
    recs = [{"video_ms": ms} for ms in (0, 299999, 300000, 899999, 900000, 5_000_000)]
    assert [r["video_ms"] for r in g3.filter_window(recs, (5.0, 15.0))] == [300000, 899999]
    assert [r["video_ms"] for r in g3.filter_window(recs, (0.0, 5.0))] == [0, 299999]
    assert g3.filter_window(recs) == recs                               # default window keeps everything
    assert g3.filter_window([], (5.0, 15.0)) == []
