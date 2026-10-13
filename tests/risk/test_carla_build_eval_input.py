from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "carla_build_eval_input",
    Path(__file__).resolve().parents[2] / "scripts/risk/carla_build_eval_input.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_join_frames_tracks_and_missing(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    tracks = tmp_path / "tracks.jsonl"
    with frames.open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "episode": "ep0",
            "frame_file": "frames/ep0_000000.jpg",
            "t_s": 0.1,
            "gt_speed_mps": 10.0,
            "gt_gap_m": 20.0,
            "sim_gps_speed_mps_L0.5": 9.5,
            "sim_gps_sigma_mps": 0.2,
            "weather_adverse": False,
            "timestamp_ns": 100_000_000,
        }) + "\n")
        f.write(json.dumps({
            "episode": "ep0",
            "frame_file": "frames/ep0_000001.jpg",
            "t_s": 0.2,
            "gt_speed_mps": 10.0,
            "gt_gap_m": 19.0,
            "sim_gps_speed_mps_L0.5": 9.6,
            "sim_gps_sigma_mps": 0.2,
            "weather_adverse": False,
            "timestamp_ns": 200_000_000,
        }) + "\n")
    with tracks.open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "frame_id": "ep0_000000",
            "track_id": "L1",
            "timestamp_ns": 100_000_000,
            "lane_relation": {"relation": "SAME_LANE"},
            "fused": {"stale": False, "range_longitudinal_m": 18.0, "range_sigma_m": 0.3},
        }) + "\n")
        # no track for ep0_000001

    out = tmp_path / "episodes.jsonl"
    mod.main([
        "--frames", str(frames),
        "--tracks", str(tracks),
        "--lead-mode", "same_lane",
        "--latency", "0.5",
        "--out", str(out),
    ])
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert rows[0]["pred_range_m"] == 18.0
    assert rows[0]["sim_gps_speed_mps"] == 9.5
    assert rows[1]["pred_range_m"] is None
    assert rows[1]["pred_range_sigma_m"] is None


def test_refuses_overwrite(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    tracks = tmp_path / "tracks.jsonl"
    frames.write_text("{}\n", encoding="utf-8")
    tracks.write_text("", encoding="utf-8")
    out = tmp_path / "episodes.jsonl"
    mod.main(["--frames", str(frames), "--tracks", str(tracks), "--out", str(out)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        mod.main(["--frames", str(frames), "--tracks", str(tracks), "--out", str(out)])
