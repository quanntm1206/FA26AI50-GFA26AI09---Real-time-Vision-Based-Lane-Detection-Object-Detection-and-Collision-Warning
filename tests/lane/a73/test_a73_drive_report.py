import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "a73_drive_report", Path(__file__).resolve().parents[3] / "scripts/lane/a73_drive_report.py"
)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def test_light_classification_uses_pixels_not_mtime():
    assert report.classify_light(45, 0.70) == "night"
    assert report.classify_light(110, 0.15) == "day"
    assert report.classify_light(85, 0.40) == "dusk"


def test_filtered_distance_rejects_inaccurate_and_impossible_fixes():
    fixes = [
        {"lat": 10.0, "lon": 106.0, "ns": 0, "acc": 4.0},
        {"lat": 10.0001, "lon": 106.0, "ns": 1e9, "acc": 4.0},
        {"lat": 11.0, "lon": 106.0, "ns": 2e9, "acc": 4.0},
        {"lat": 10.0002, "lon": 106.0, "ns": 3e9, "acc": 40.0},
    ]
    kept, km, jumps = report.filter_track(fixes)
    assert len(kept) == 3
    assert 0.010 < km < 0.012
    assert jumps == 1


def test_turn_candidates_wrap_heading_and_reject_bad_accuracy():
    fixes = [
        {"ns": i * 1e9, "vms": i * 1000, "bearing_deg": b, "speed_mps": 12, "acc": a}
        for i, (b, a) in enumerate([(358, 4), (2, 4), (4, 30), (15, 4)])
    ]
    turns = report.turn_candidates(fixes, threshold_deg_s=3)
    assert len(turns) == 1
    assert turns[0][0:2] == (0.0, 1.0)
    assert turns[0][2] == 4.0


def test_zero_meter_accuracy_is_valid_not_missing():
    fixes = [
        {"ns": 0, "vms": 0, "bearing_deg": 358, "speed_mps": 12, "acc": 0},
        {"ns": 1e9, "vms": 1000, "bearing_deg": 2, "speed_mps": 12, "acc": 0},
    ]
    assert len(report.turn_candidates(fixes, threshold_deg_s=3)) == 1
    assert report.nearest_fix(fixes, 500) is not None


def test_merge_intervals_pads_and_coalesces():
    assert report.merge_intervals([(20, 22), (26, 29)], duration_s=50, pad_s=5, join_s=2) == [(15, 34)]


def test_manual_review_parses_bounded_evidence_rows(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text("session,t_start_s,t_end_s,reason,evidence_frame\n"
                    "20261004_105903,30,75,visual_double_yellow_candidate,20261004_105903/frames/00060000_grid.jpg\n",
                    encoding="utf-8")
    rows = report.load_manual_review(path)
    assert rows["20261004_105903"][0][0:3] == (30.0, 75.0, "visual_double_yellow_candidate")
