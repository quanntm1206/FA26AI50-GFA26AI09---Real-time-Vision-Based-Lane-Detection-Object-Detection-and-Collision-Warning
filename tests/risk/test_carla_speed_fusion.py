from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


csf = _load("carla_speed_fusion", "scripts/risk/carla_speed_fusion.py")
bei = _load("carla_build_eval_input", "scripts/risk/carla_build_eval_input.py")


def _mini_protocol() -> dict:
    return {
        "sim_gps": {
            "rate_hz": 1.0,
            "latencies_s": [0.0, 0.5],
            "primary_latency_s": 0.5,
            "noise_sigma_mps": 0.05,
        },
        "sim_imu": {"rate_hz": 10.0, "noise_sigma_mps2": 0.05},
        "fusion": {
            "tuning": "q_acc in {0.1,0.2} m/s2 and q_bias in {0.001,0.005}",
        },
    }


def _synth_frames() -> list[dict]:
    rows = []
    for ep_i, ep in enumerate(["ep0", "ep1"]):
        for i in range(51):
            t = i * 0.1
            v = 5.0 + 1.0 * t
            row = {
                "episode": ep,
                "frame_id": f"{ep}_{i:06d}",
                "t_s": t,
                "gt_speed_mps": v,
                "gt_gap_m": 30.0,
                "weather_adverse": False,
                "sim_gps_sigma_mps": 0.05,
            }
            for lat in (0.0, 0.5):
                ft = float(np.floor(t))
                sample_t = ft - lat
                val = None if sample_t < 0 else 5.0 + 1.0 * sample_t
                row[f"sim_gps_speed_mps_L{lat:g}"] = val
            rows.append(row)
    return rows


def test_tune_apply_and_refuse(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    with frames.open("w", encoding="utf-8") as f:
        for r in _synth_frames():
            f.write(json.dumps(r) + chr(10))
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(_mini_protocol(), indent=1), encoding="utf-8")

    params_out = tmp_path / "params.json"
    csf.main(["--frames", str(frames), "--protocol", str(protocol), "--mode", "tune", "--out", str(params_out)])
    params = json.loads(params_out.read_text(encoding="utf-8"))
    assert "best" in params and "q_acc" in params["best"]
    assert "grid" in params and len(params["grid"]) == 4
    assert "dev_capture_sha256" in params and "protocol_sha256" in params

    with pytest.raises(SystemExit, match="refusing"):
        csf.main(["--frames", str(frames), "--protocol", str(protocol), "--mode", "tune", "--out", str(params_out)])

    apply_out = tmp_path / "fused.jsonl"
    csf.main([
        "--frames", str(frames), "--protocol", str(protocol), "--mode", "apply",
        "--params", str(params_out), "--out", str(apply_out),
    ])
    rows = [json.loads(l) for l in apply_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == len(_synth_frames())
    assert "fused_speed_mps_L0.5" in rows[10]
    assert "zoh_speed_mps_L0.5" in rows[10]
    phase = json.loads((tmp_path / "fused.jsonl.phase.json").read_text(encoding="utf-8"))
    assert "fused" in phase and "zoh" in phase

    with pytest.raises(SystemExit, match="refusing"):
        csf.main([
            "--frames", str(frames), "--protocol", str(protocol), "--mode", "apply",
            "--params", str(params_out), "--out", str(apply_out),
        ])


def test_build_eval_input_fused(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    fusion = tmp_path / "fusion.jsonl"
    tracks = tmp_path / "tracks.jsonl"
    fr = {
        "episode": "ep0",
        "frame_id": "ep0_000000",
        "t_s": 0.1,
        "gt_speed_mps": 10.0,
        "gt_gap_m": 20.0,
        "sim_gps_speed_mps_L0.5": 9.0,
        "sim_gps_sigma_mps": 0.2,
        "weather_adverse": False,
        "timestamp_ns": 100_000_000,
    }
    frames.write_text(json.dumps(fr) + chr(10), encoding="utf-8")
    fusion.write_text(json.dumps({
        "frame_id": "ep0_000000",
        "fused_speed_mps_L0.5": 9.7,
        "zoh_speed_mps_L0.5": 9.0,
    }) + chr(10), encoding="utf-8")
    tracks.write_text(json.dumps({
        "frame_id": "ep0_000000",
        "track_id": "L1",
        "timestamp_ns": 100_000_000,
        "lane_relation": {"relation": "SAME_LANE"},
        "fused": {"stale": False, "range_longitudinal_m": 18.0, "range_sigma_m": 0.3},
    }) + chr(10), encoding="utf-8")
    out = tmp_path / "episodes.jsonl"
    bei.main([
        "--frames", str(frames), "--tracks", str(tracks),
        "--latency", "0.5", "--speed-source", "fused", "--fusion-rows", str(fusion),
        "--out", str(out),
    ])
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["sim_gps_speed_mps"] == 9.7
    assert row["sim_gps_sigma_mps"] == 0.1
