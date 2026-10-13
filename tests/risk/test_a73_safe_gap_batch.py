from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "a73_safe_gap_batch",
    Path(__file__).resolve().parents[2] / "scripts/risk/a73_safe_gap_batch.py",
)
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


def _session(root: Path, sid: str) -> None:
    d = root / sid
    d.mkdir(parents=True, exist_ok=True)
    with (d / "gps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_ms", "speed_mps", "speed_acc_mps"])
        w.writeheader()
        w.writerow({"video_ms": "0", "speed_mps": str(50 / 3.6), "speed_acc_mps": "0.1"})
        w.writerow({"video_ms": "1000", "speed_mps": str(50 / 3.6), "speed_acc_mps": "0.1"})


def _run(root: Path, sid: str, suffix: str = "_safegap") -> Path:
    name = f"demo_par_LaneTeach_{sid}{suffix}"
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    fid = f"LaneTeach_20261004_120000_000000"
    with (d / "track_range_risk.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "frame_id": fid,
            "track_id": "T1",
            "timestamp_ns": 1_000_000_000,
            "lane_relation": {"relation": "UNKNOWN"},
            "fused": {
                "stale": False,
                "range_longitudinal_m": 40.0,
                "range_lateral_m": 0.0,
                "range_sigma_m": 0.2,
            },
        }) + "\n")
    with (d / "corridor_frames.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "frame_id": fid,
            "timestamp_ns": 1_000_000_000,
            "corridor": {
                "source": "detected",
                "width_m": 3.0,
                "centerline_coeffs": [0.0, 0.0, 0.0],
                "reject_reason": None,
            },
        }) + "\n")
    return d


def test_batch_pooled_and_skip_aborted(tmp_path: Path):
    sessions = tmp_path / "sessions"
    runs = tmp_path / "runs"
    _session(sessions, "sidA")
    _session(sessions, "sidB")
    _run(runs, "sidA", "_safegap")
    _run(runs, "sidB", "_safegap")
    _run(runs, "sidA", "_safegap_aborted_fps10")  # must be ignored

    fps = tmp_path / "fps.json"
    fps.write_text(json.dumps({"sidA": 29.7, "sidB": 30.0}), encoding="utf-8")
    out = tmp_path / "out"
    batch.main([
        "--sessions-root", str(sessions),
        "--runs-root", str(runs),
        "--fps-json", str(fps),
        "--out", str(out),
    ])
    pooled = json.loads((out / "pooled_summary.json").read_text(encoding="utf-8"))
    assert pooled["n_sessions"] == 2
    assert pooled["overall"]["n"] >= 2
    assert (out / "pooled_states_by_band.png").exists()
    assert (out / "sidA" / "summary.json").exists()
    assert (out / "sidB" / "summary.json").exists()
    # aborted folder ignored => no extra skip for it
    skipped_sids = {s["sid"] for s in pooled.get("skipped", [])}
    assert "sidA" not in skipped_sids or all(
        s["reason"] != "missing_run" for s in pooled.get("skipped", []) if s["sid"] == "sidA"
    )


def test_batch_refuses_overwrite(tmp_path: Path):
    sessions = tmp_path / "sessions"
    runs = tmp_path / "runs"
    _session(sessions, "sidA")
    _run(runs, "sidA", "_safegap")
    fps = tmp_path / "fps.json"
    fps.write_text(json.dumps({"sidA": 30.0}), encoding="utf-8")
    out = tmp_path / "out"
    batch.main([
        "--sessions-root", str(sessions),
        "--runs-root", str(runs),
        "--fps-json", str(fps),
        "--out", str(out),
    ])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        batch.main([
            "--sessions-root", str(sessions),
            "--runs-root", str(runs),
            "--fps-json", str(fps),
            "--out", str(out),
        ])
