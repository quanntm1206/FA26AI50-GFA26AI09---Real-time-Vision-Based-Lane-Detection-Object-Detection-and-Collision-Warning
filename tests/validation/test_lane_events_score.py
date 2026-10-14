import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "lane_events_score", Path(__file__).resolve().parents[2] / "scripts" / "validation" / "lane_events_score.py")
S = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(S)


def _ev(t, d, sess="s1"):
    return {"session": sess, "t": t, "dir": d}


def test_greedy_match_one_to_one_and_direction():
    sil = [_ev(10.0, "left"), _ev(20.0, "right")]
    det = [_ev(10.4, "left"), _ev(10.9, "left"), _ev(20.2, "left")]
    assert S.greedy_match(sil, det, same_dir=True) == [(0, 0)]
    assert sorted(S.greedy_match(sil, det, same_dir=False)) == [(0, 0), (1, 2)]


def test_greedy_match_respects_window_and_session():
    assert S.greedy_match([_ev(10.0, "left")], [_ev(11.6, "left")], True) == []
    assert S.greedy_match([_ev(10.0, "left")], [_ev(10.0, "left", "s2")], True) == []


def test_score_end_to_end(tmp_path):
    run = tmp_path / "run" / "s1"
    run.mkdir(parents=True)
    (run / "events.json").write_text(json.dumps([
        {"type": "LANE_CHANGE_LEFT", "timestamp_ns": 10_300_000_000, "severity": "LANE_CHANGE"},
        {"type": "LANE_CHANGE_RIGHT", "timestamp_ns": 50_000_000_000, "severity": "VIOLATION_SOLID"},
        {"type": "CROSSING_LEFT", "timestamp_ns": 70_000_000_000, "severity": "x"},
    ]))
    rev = tmp_path / "rev"
    rev.mkdir()
    wins = [
        {"window_id": "s1_0010000", "session_id": "s1", "t_center_s": 10.0, "sources": ["detector"]},
        {"window_id": "s1_0050000", "session_id": "s1", "t_center_s": 50.0, "sources": ["detector", "random"]},
        {"window_id": "s1_0090000", "session_id": "s1", "t_center_s": 90.0, "sources": ["imu"]},
    ]
    (rev / "candidates.json").write_text(json.dumps({"windows": wins}))
    (rev / "silver_labels.json").write_text(json.dumps({
        "s1_0010000": {"lane_change": "left", "t_ms": 10000, "crossed_marking": "broken"},
        "s1_0050000": {"lane_change": "none", "t_ms": None, "crossed_marking": "none"},
        "s1_0090000": {"lane_change": "right", "t_ms": 90000, "crossed_marking": "solid"},
    }))
    m = S.score(tmp_path / "run", rev)
    assert m["n_detector_lane_changes"] == 2
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert m["direction_accuracy"] == 1.0 and m["crossed_marking_accuracy"] == 1.0
    assert m["random_false_alarms"] == 1
    assert m["gates"]["G1_recall"] is False
