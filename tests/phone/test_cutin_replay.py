"""Tests of scripts/phone/cutin_replay.py (amendment 5, CI): the Python mirror of CutInDetector.kt on hand-made sequences (the cases of
CutInDetectorTest.kt), the ego pair of lanes.csv, a synthetic run on disk, the labels score and the CLI. numpy + the standard library only;
synthetic data in tmp_path."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import cutin_replay as cr  # noqa: E402

DT = 0.125                      # exact in binary: the 1 s release is exact
M_PER_PX = 3.5 / 400.0
EGO = ([(300.0, 100.0), (300.0, 700.0)], [(700.0, 100.0), (700.0, 700.0)])
T0_MS = 300_000                 # frames start at minute 5 (the VN window)


def trk(tid, x, range_m=20.0, ttc=None, sampled=True, y=500.0):
    return cr.CutInTrack(tid, float(x), y, range_m, ttc, sampled)


def closing_left_x(i):
    """Left adjacent lane, closing 18 px per frame (144 px/s = 1.26 m/s) from 108 px outside: d = 108 - 18 i px."""
    return 300.0 - (108 - 18 * i)


def feed(det, xs, lead=None, ego=EGO, **kw):
    return [det.update(i * DT, ego, [trk(1, x, **kw)], lead) for i, x in enumerate(xs)]


# ---------------------------------------------------------------- constants and geometry


def test_constants_are_the_registered_values():
    assert (cr.TLC_MAX_S, cr.RANGE_MAX_M, cr.TTC_MAX_S, cr.CONFIRM_FRAMES, cr.HISTORY_S) == (1.0, 30.0, 3.0, 3, 0.6)
    assert (cr.LANE_WIDTH_M, cr.ADJACENT_MAX_M, cr.RELEASE_HOLD_S, cr.MIN_SAMPLES) == (3.5, 1.75, 1.0, 3)
    assert (cr.FROM_MIN, cr.TO_MIN, cr.MIN_LEAD_S) == (5.0, 15.0, 0.5)


def test_lateral_gap_is_positive_outside_and_non_positive_inside():
    assert cr.lateral_gap_m(EGO, 200.0, 500.0) == pytest.approx(100 * M_PER_PX)
    assert cr.lateral_gap_m(EGO, 750.0, 500.0) == pytest.approx(50 * M_PER_PX)
    assert cr.lateral_gap_m(EGO, 400.0, 500.0) == pytest.approx(-100 * M_PER_PX)
    assert cr.lateral_gap_m(EGO, 650.0, 500.0) == pytest.approx(-50 * M_PER_PX)
    assert cr.lateral_gap_m(EGO, 300.0, 500.0) <= 0.0


def test_lateral_gap_scales_with_the_lane_width_at_that_y():
    narrow = ([(450.0, 300.0), (300.0, 600.0)], [(550.0, 300.0), (700.0, 600.0)])
    assert cr.lateral_gap_m(narrow, 400.0, 300.0) == pytest.approx(1.75)
    assert cr.lateral_gap_m(narrow, 250.0, 600.0) == pytest.approx(0.4375)


def test_lateral_gap_is_none_without_lane_width():
    same = ([(300.0, 100.0), (300.0, 700.0)], [(300.0, 100.0), (300.0, 700.0)])
    assert cr.lateral_gap_m(same, 200.0, 500.0) is None
    assert cr.lateral_gap_m(([], EGO[1]), 200.0, 500.0) is None


def test_slope_and_tlc():
    assert cr.slope([0.0, 0.1, 0.2], [1.0, 0.8, 0.6]) == pytest.approx(-2.0)
    assert cr.slope([0.0, 0.1], [1.0, 0.8]) is None
    assert cr.slope([1.0, 1.0, 1.0], [1.0, 0.8, 0.6]) is None
    assert cr.time_to_line_crossing_s([0.0, 0.1, 0.2], [1.2, 1.1, 1.0], 0.5) == pytest.approx(0.5)
    assert cr.time_to_line_crossing_s([0.0, 0.1, 0.2], [1.0, 1.1, 1.2], 1.2) is None
    assert cr.time_to_line_crossing_s([0.0, 0.1, 0.2], [1.0, 1.0, 1.0], 1.0) is None


def test_ego_pair_is_chosen_like_the_app():
    lanes = [[(100.0, 100.0), (100.0, 700.0)], [(300.0, 100.0), (300.0, 700.0)],
             [(700.0, 100.0), (700.0, 700.0)], [(900.0, 100.0), (900.0, 700.0)]]
    left, right = cr.ego_lane_from_ufld(lanes, 1000.0, 800.0)
    assert left[0][0] == 300.0 and right[0][0] == 700.0           # nearest to the centre x = 500 on each side
    assert cr.ego_lane_from_ufld(lanes[:2], 1000.0, 800.0) is None  # both lanes on the left: no right boundary
    assert cr.ego_lane_from_ufld([lanes[1]], 1000.0, 800.0) is None
    assert cr.ego_lane_from_ufld([], 1000.0, 800.0) is None


def test_interp_x_clamps_outside_the_lane_and_interpolates_inside():
    pts = [(100.0, 300.0), (200.0, 600.0)]
    assert cr.interp_x(pts, 450.0) == pytest.approx(150.0)
    assert cr.interp_x(pts, 100.0) == 100.0 and cr.interp_x(pts, 900.0) == 200.0
    assert cr.interp_x([], 5.0) is None


# ---------------------------------------------------------------- hand-made sequences (CutInDetectorTest.kt)


def test_closing_track_triggers_on_the_third_candidate_frame():
    det = cr.CutInDetectorMirror()
    seen = feed(det, [closing_left_x(i) for i in range(8)])
    for i in range(4):
        assert seen[i] == ([], []), f"frame {i}"       # frames 0, 1: < 3 samples; 2, 3 are candidate frames 1 and 2
    ids, started = seen[4]                              # candidate frame 3
    assert ids == [1] and len(started) == 1
    ev = started[0]
    assert ev["track"] == 1 and ev["t_s"] == pytest.approx(4 * DT) and ev["range"] == 20.0
    assert ev["tlc"] == pytest.approx(36 * M_PER_PX / 1.26)   # d = 36 px, closing at 144 px/s
    for i in range(5, 8):
        assert seen[i][0] == [1] and seen[i][1] == []   # kept, one event only


def test_warning_is_kept_one_second_after_the_line_then_released():
    det = cr.CutInDetectorMirror()
    events, ids_per_frame = 0, []
    for i in range(21):
        x = closing_left_x(i) if i <= 6 else 300.0 + 18.0 * (i - 6)       # d <= 0 from frame 6 on
        ids, started = det.update(i * DT, EGO, [trk(1, x)], None)
        events += len(started)
        ids_per_frame.append(ids)
    assert events == 1
    assert all(ids_per_frame[i] == [1] for i in range(4, 14))             # d <= 0 first at t = 0.75 s; released at t = 1.75 s = frame 14
    assert all(ids_per_frame[i] == [] for i in range(14, 21))


def test_track_that_becomes_the_lead_keeps_its_warning():
    det = cr.CutInDetectorMirror()
    feed(det, [closing_left_x(i) for i in range(5)])
    assert det.update(5 * DT, EGO, [trk(1, closing_left_x(5))], 1)[0] == [1]


def test_parallel_track_never_warns():
    det = cr.CutInDetectorMirror()
    for i in range(41):
        assert det.update(i * DT, EGO, [trk(1, 200.0), trk(2, 800.0)], None) == ([], [])


def test_track_moving_away_never_warns():
    det = cr.CutInDetectorMirror()
    for i in range(21):
        assert det.update(i * DT, EGO, [trk(1, 250.0 - 10.0 * i)], None) == ([], [])


@pytest.mark.parametrize("kw", [dict(range_m=80.0, ttc=None), dict(range_m=80.0, ttc=3.5), dict(range_m=None, ttc=None)])
def test_far_track_never_warns(kw):
    det = cr.CutInDetectorMirror()
    assert all(s == ([], []) for s in feed(det, [closing_left_x(i) for i in range(8)], **kw))


def test_track_ttc_alone_is_enough():
    det = cr.CutInDetectorMirror()
    seen = feed(det, [closing_left_x(i) for i in range(6)], range_m=80.0, ttc=3.0)
    assert seen[4][0] == [1] and seen[4][1][0]["range"] == 80.0


def test_slow_closing_track_with_tlc_over_one_second_never_warns():
    det = cr.CutInDetectorMirror()
    assert all(s == ([], []) for s in feed(det, [300.0 - (150 - 4 * i) for i in range(21)]))


def test_track_beyond_the_adjacent_lane_never_warns():
    det = cr.CutInDetectorMirror()                      # closing 2.8 m/s from 3.5 m: TLC <= 1 s, but d stays above 1.75 m
    assert all(s == ([], []) for s in feed(det, [300.0 - (400 - 40 * i) for i in range(5)]))


def test_no_ego_lane_gives_no_event():
    det = cr.CutInDetectorMirror()
    assert all(s == ([], []) for s in feed(det, [closing_left_x(i) for i in range(11)], ego=None))


def test_lost_ego_lane_restarts_the_confirmation():
    det = cr.CutInDetectorMirror()
    feed(det, [closing_left_x(i) for i in range(4)])
    assert det.update(4 * DT, None, [trk(1, closing_left_x(4))], None) == ([], [])
    assert det.update(5 * DT, EGO, [trk(1, closing_left_x(5))], None) == ([], [])


def test_lead_is_never_a_candidate():
    det = cr.CutInDetectorMirror()
    assert all(s == ([], []) for s in feed(det, [closing_left_x(i) for i in range(11)], lead=1))


def test_right_side_is_symmetric():
    det = cr.CutInDetectorMirror()
    seen = [det.update(i * DT, EGO, [trk(7, 700.0 + (108 - 18 * i))], None) for i in range(6)]
    assert seen[4][0] == [7] and len(seen[4][1]) == 1


def test_predicted_frames_give_no_sample_and_do_not_break_the_confirmation():
    det = cr.CutInDetectorMirror()
    seen = [det.update(i * DT, EGO, [trk(1, 300.0 - max(108.0 - 12.0 * i, 1.0), sampled=(i % 2 == 0))], None) for i in range(10)]
    assert all(seen[i][0] == [] for i in range(8))
    assert seen[8][0] == [1] and seen[9][0] == [1]
    assert sum(len(s[1]) for s in seen) == 1


def test_gone_track_is_forgotten_and_can_warn_again():
    det = cr.CutInDetectorMirror()
    n1 = sum(len(s[1]) for s in feed(det, [closing_left_x(i) for i in range(8)]))
    assert n1 == 1
    assert det.update(8 * DT, EGO, [], None) == ([], [])
    n2 = sum(len(det.update((9 + i) * DT, EGO, [trk(1, closing_left_x(i))], None)[1]) for i in range(8))
    assert n2 == 1


def test_two_tracks_are_independent():
    det = cr.CutInDetectorMirror()
    last = None
    for i in range(6):
        last = det.update(i * DT, EGO, [trk(1, closing_left_x(i)), trk(2, 150.0)], None)
    assert last[0] == [1]


# ---------------------------------------------------------------- a synthetic run on disk

TRACKS_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted"
LANES_HEADER = "seq,video_ms,img_w,img_h,n_lanes,lanes"
EGO_LANES = "300.0:100.0;300.0:700.0|700.0:100.0;700.0:700.0"


def track_row(i, tid, x, cls="car", rng="20.0", lead=0, pred=0, t0_ms=T0_MS):
    ms = t0_ms + int(i * DT * 1000)
    return (f"{ms * 1_000_000},{i},{ms},{tid},{cls},0.9,{x - 20},400,{x + 20},500,{rng},,,0,{lead},,{pred}")


def write_run(tmp_path, rows, lanes=EGO_LANES, name="run"):
    run = tmp_path / name
    run.mkdir()
    (run / "tracks.csv").write_text(TRACKS_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    (run / "lanes.csv").write_text(LANES_HEADER + "\n" + f"1,{T0_MS},1000,800,2,{lanes}\n", encoding="utf-8")
    return run


def closing_rows(**kw):
    rows = []
    for i in range(10):
        rows.append(track_row(i, 1, closing_left_x(i), **kw))                  # left closing: warns on frame 4
        rows.append(track_row(i, 2, 700.0 + (108 - 18 * i), **kw))             # right closing: warns on frame 4
    return rows


def test_replay_of_a_run_on_disk(tmp_path):
    run = write_run(tmp_path, closing_rows())
    res = cr.replay(cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv"))
    assert [(e["frame_id"], e["track"]) for e in res["events"]] == [(4, 1), (4, 2)]
    assert res["events"][0]["t_s"] == pytest.approx(300.5)
    assert res["frames_in_window"] == 10
    assert res["window_minutes"] == pytest.approx(9 * DT / 60.0)
    assert res["events_per_10min"] == pytest.approx(2 * 10.0 / (9 * DT / 60.0))


def test_events_outside_the_window_are_not_counted_but_warm_the_state(tmp_path):
    run = write_run(tmp_path, closing_rows())
    frames, lanes = cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv")
    assert cr.replay(frames, lanes, 0.0, 1.0)["events"] == []            # the run is at minute 5
    assert cr.replay(frames, lanes, 5.0, 5.005)["events"] == []          # frames up to t = 300.3 s only: the events are at 300.5 s
    # the window starts at 300.396 s, after the frames that confirm the warning (2, 3): the state is warm, both events are inside
    assert len(cr.replay(frames, lanes, 5.0066, 6.0)["events"]) == 2
    assert cr.replay(frames, lanes, 6.0, 7.0)["events_per_10min"] is None


def test_no_ego_lane_on_disk_gives_no_event(tmp_path):
    run = write_run(tmp_path, closing_rows(), lanes="300.0:100.0;300.0:700.0")
    res = cr.replay(cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv"))
    assert res["events"] == []


def test_other_classes_and_the_lead_row_are_ignored(tmp_path):
    rows = [track_row(i, 1, closing_left_x(i), cls="traffic light") for i in range(10)]
    rows += [track_row(i, 2, closing_left_x(i), lead=1) for i in range(10)]
    run = write_run(tmp_path, rows)
    res = cr.replay(cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv"))
    assert res["events"] == []


def test_predicted_rows_are_not_samples(tmp_path):
    rows = [track_row(i, 1, 300.0 - max(108.0 - 12.0 * i, 1.0), pred=0 if i % 2 == 0 else 1) for i in range(10)]
    run = write_run(tmp_path, rows)
    res = cr.replay(cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv"))
    assert [e["frame_id"] for e in res["events"]] == [8]


def test_nearest_lane_result_in_time():
    res = [{"video_ms": 1000, "ego": "a"}, {"video_ms": 2000, "ego": "b"}, {"video_ms": 4000, "ego": "c"}]
    assert cr.nearest_lane_result(res, 0)["ego"] == "a"
    assert cr.nearest_lane_result(res, 1400)["ego"] == "a"
    assert cr.nearest_lane_result(res, 1600)["ego"] == "b"
    assert cr.nearest_lane_result(res, 1500)["ego"] == "a"              # tie: the earlier result
    assert cr.nearest_lane_result(res, 3100)["ego"] == "c"
    assert cr.nearest_lane_result(res, 9000)["ego"] == "c"
    assert cr.nearest_lane_result([], 5) is None


# ---------------------------------------------------------------- labels


def test_recall_and_false_events():
    events = [{"t_s": 300.5, "track": 1}, {"t_s": 300.5, "track": 2}]
    labels = [{"t_s": 301.2, "track": 1},      # warned 0.7 s before the crossing: detected
              {"t_s": 450.0, "track": 9}]      # no event
    sc = cr.score_labels(events, labels, 5.0, 15.0)
    assert sc["labels_in_window"] == 2 and sc["detected"] == 1 and sc["recall"] == 0.5
    assert sc["false_events"] == 1 and sc["false_event_list"][0]["track"] == 2
    assert sc["labels"][0]["lead_s"] == pytest.approx(0.7)


def test_warning_less_than_half_a_second_before_the_crossing_is_not_detected():
    events = [{"t_s": 300.5, "track": 1}]
    sc = cr.score_labels(events, [{"t_s": 300.9, "track": 1}], 5.0, 15.0)
    assert sc["detected"] == 0 and sc["recall"] == 0.0 and sc["late_or_missed_with_event"] == 1
    assert sc["false_events"] == 0                                        # a late event of a labelled track is not false
    assert cr.score_labels(events, [{"t_s": 301.0, "track": 1}], 5.0, 15.0)["detected"] == 1      # exactly 0.5 s
    assert cr.score_labels(events, [{"t_s": 300.95, "track": 1}], 5.0, 15.0, min_lead_s=0.4)["detected"] == 1


def test_labels_outside_the_window_are_not_counted():
    sc = cr.score_labels([], [{"t_s": 10.0, "track": 1}], 5.0, 15.0)
    assert sc["labels_in_window"] == 0 and sc["recall"] is None


# ---------------------------------------------------------------- cli


def test_cli_writes_json_and_one_summary_line(tmp_path, capsys):
    run = write_run(tmp_path, closing_rows())
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"events": [{"t_s": 301.2, "track": 1}]}), encoding="utf-8")
    out = tmp_path / "o" / "cutin.json"
    assert cr.main(["--run", str(run), "--out", str(out), "--labels", str(labels)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["cmd"] == "cutin_replay" and summary["n_events"] == 2 and summary["recall"] == 1.0
    assert summary["false_events"] == 1
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["params"]["window_min"] == [5.0, 15.0] and d["params"]["cutin"]["confirm_frames"] == 3
    assert d["n_events"] == 2 and d["labels"]["detected"] == 1
    assert d["labels"]["false_events_per_10min"] == pytest.approx(10.0 / (9 * DT / 60.0))


def test_cli_without_labels_and_missing_files(tmp_path, capsys):
    run = write_run(tmp_path, closing_rows())
    out = tmp_path / "cutin.json"
    assert cr.main(["--run", str(run), "--out", str(out), "--from-min", "5", "--to-min", "15"]) == 0
    assert "recall" not in json.loads(capsys.readouterr().out.strip())
    assert "labels" not in json.loads(out.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        cr.main(["--run", str(tmp_path / "nope"), "--out", str(out)])


def test_run_without_video_ms_is_refused(tmp_path):
    rows = [track_row(i, 1, closing_left_x(i)).replace(f",{T0_MS + int(i * DT * 1000)},", ",,", 1) for i in range(3)]
    run = write_run(tmp_path, rows)
    with pytest.raises(SystemExit):
        cr.replay(cr.read_track_frames(run / "tracks.csv"), cr.read_lane_results(run / "lanes.csv"))
