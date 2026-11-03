from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "a73_safe_gap", Path(__file__).resolve().parents[2] / "scripts/risk/a73_safe_gap.py"
)
sg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sg)


def _write_fixture(tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    gps = tmp / "gps.csv"
    with gps.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_ms", "speed_mps", "speed_acc_mps"])
        w.writeheader()
        # 50 km/h -> time headway; 70 km/h -> 55m table
        w.writerow({"video_ms": "0", "speed_mps": str(50 / 3.6), "speed_acc_mps": "0.1"})
        w.writerow({"video_ms": "1000", "speed_mps": str(70 / 3.6), "speed_acc_mps": "0.1"})
        w.writerow({"video_ms": "2000", "speed_mps": str(70 / 3.6), "speed_acc_mps": "0.1"})

    frames = tmp / "frames.csv"
    with frames.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_id", "timestamp_ns", "video_ms"])
        w.writeheader()
        w.writerow({"frame_id": "1", "timestamp_ns": "1000000000", "video_ms": "0"})
        w.writerow({"frame_id": "2", "timestamp_ns": "2000000000", "video_ms": "1000"})
        w.writerow({"frame_id": "3", "timestamp_ns": "3000000000", "video_ms": "2000"})

    tracks = tmp / "tracks.jsonl"
    # frame1: lead at 40m, speed 50km/h req=2*v≈27.78 -> SAFE
    # frame2: lead at 10m, speed 70 req=55 -> TOO_CLOSE
    # frame3: no lead -> UNKNOWN
    recs = [
        {
            "frame_id": "1",
            "track_id": "A",
            "timestamp_ns": 1000000000,
            "lane_relation": {"relation": "SAME_LANE"},
            "fused": {"stale": False, "range_longitudinal_m": 40.0, "range_sigma_m": 0.2},
        },
        {
            "frame_id": "2",
            "track_id": "B",
            "timestamp_ns": 2000000000,
            "lane_relation": {"relation": "SAME_LANE"},
            "fused": {"stale": False, "range_longitudinal_m": 10.0, "range_sigma_m": 0.2},
        },
    ]
    with tracks.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + chr(10))
    return gps, tracks, frames


def test_safe_gap_join_states_and_bands(tmp_path: Path):
    gps, tracks, frames = _write_fixture(tmp_path / "in")
    out = tmp_path / "out"
    summary = sg.run(gps, tracks, frames, out)
    rows = list(csv.DictReader((out / "safe_gap_frames.csv").open(encoding="utf-8")))
    assert rows[0]["state"] == "SAFE"
    assert rows[1]["state"] == "TOO_CLOSE"
    assert rows[2]["state"] == "UNKNOWN"
    assert summary["overall"]["counts"]["SAFE"] == 1
    assert summary["overall"]["counts"]["TOO_CLOSE"] == 1
    assert summary["overall"]["counts"]["UNKNOWN"] == 1
    assert "[30,60)" in summary["by_speed_band_kmh"]
    assert summary["by_speed_band_kmh"]["[30,60)"]["counts"]["SAFE"] == 1
    assert summary["by_speed_band_kmh"]["[60,80)"]["counts"]["TOO_CLOSE"] == 1
    assert "note" in summary


def test_refuses_overwrite(tmp_path: Path):
    gps, tracks, frames = _write_fixture(tmp_path / "in")
    out = tmp_path / "out"
    sg.run(gps, tracks, frames, out)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        sg.run(gps, tracks, frames, out)

def test_corridor_mode_without_frames(tmp_path: Path):
    gps = tmp_path / "gps.csv"
    with gps.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_ms", "speed_mps", "speed_acc_mps"])
        w.writeheader()
        w.writerow({"video_ms": "0", "speed_mps": str(50 / 3.6), "speed_acc_mps": "0.1"})
        w.writerow({"video_ms": "10000", "speed_mps": str(50 / 3.6), "speed_acc_mps": "0.1"})
    fid0 = "LaneTeach_20261004_120000_000000"
    fid1 = "LaneTeach_20261004_120000_000297"
    tracks = tmp_path / "tracks.jsonl"
    recs = [
        {
            "frame_id": fid0,
            "track_id": "A",
            "timestamp_ns": 1_000_000_000,
            "lane_relation": {"relation": "UNKNOWN"},
            "fused": {"stale": False, "range_longitudinal_m": 40.0, "range_lateral_m": 0.0, "range_sigma_m": 0.2},
        },
        {
            "frame_id": fid1,
            "track_id": "B",
            "timestamp_ns": 2_000_000_000,
            "lane_relation": {"relation": "UNKNOWN"},
            "fused": {"stale": False, "range_longitudinal_m": 40.0, "range_lateral_m": 0.0, "range_sigma_m": 0.2},
        },
    ]
    with tracks.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + chr(10))
    corridor = tmp_path / "corridor.jsonl"
    with corridor.open("w", encoding="utf-8") as f:
        for fid, ts in ((fid0, 1_000_000_000), (fid1, 2_000_000_000)):
            f.write(json.dumps({
                "frame_id": fid,
                "timestamp_ns": ts,
                "corridor": {
                    "source": "detected",
                    "width_m": 3.0,
                    "centerline_coeffs": [0.0, 0.0, 0.0],
                    "reject_reason": None,
                },
            }) + chr(10))
    out = tmp_path / "out"
    sg.main([
        "--gps", str(gps), "--tracks", str(tracks), "--corridor", str(corridor),
        "--lead-mode", "corridor", "--video-fps", "29.7",
        "--calibration-unverified", "--out", str(out),
    ])
    rows = list(csv.DictReader((out / "safe_gap_frames.csv").open(encoding="utf-8")))
    assert len(rows) == 2
    assert abs(float(rows[1]["video_ms"]) - (297 / 29.7 * 1000)) < 1e-6
    assert "CALIBRATION_UNVERIFIED" in rows[0]["reason_codes"]
    assert rows[0]["lead_mode"] == "corridor"
    assert "LEAD_BY_CORRIDOR" in rows[0]["lead_reason_codes"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["calibration_verified"] is False


def test_missing_fps_errors(tmp_path: Path):
    gps, tracks, frames = _write_fixture(tmp_path / "in")
    with pytest.raises(SystemExit, match="video-fps"):
        sg.main(["--gps", str(gps), "--tracks", str(tracks), "--out", str(tmp_path / "o")])
