from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/risk/a73_speed_fusion_eval.py"
    spec = importlib.util.spec_from_file_location("a73_speed_fusion_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_session(root: Path, name: str) -> Path:
    sess = root / name
    sess.mkdir(parents=True)
    # 40 s session: first half axis fit, second half eval
    # GPS 1 Hz, IMU 50 Hz, forward axis along Y (rotated)
    axis = np.array([0.0, 1.0 / math.sqrt(2), 1.0 / math.sqrt(2)])
    g = np.array([0.0, 0.0, 9.81])
    t_gps = np.arange(0.0, 40.0, 1.0)
    # first half: varying accel for axis fit; second half: stronger accel/brake for eval
    a_prof = np.where(t_gps < 20, 0.6 * np.sin(0.8 * t_gps), 0.0)
    a_prof = np.where((t_gps >= 20) & (t_gps < 30), 1.5, a_prof)
    a_prof = np.where(t_gps >= 30, -1.0, a_prof)
    v = np.zeros_like(t_gps)
    v[0] = 8.0
    for i in range(1, len(t_gps)):
        v[i] = max(3.0, v[i - 1] + a_prof[i - 1] * (t_gps[i] - t_gps[i - 1]))
    # gps.csv
    with (sess / "gps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["elapsed_ns", "lat", "lon", "speed_mps", "speed_acc_mps"])
        w.writeheader()
        for ti, vi in zip(t_gps, v):
            w.writerow({
                "elapsed_ns": int(ti * 1e9),
                "lat": 10.0,
                "lon": 100.0,
                "speed_mps": float(vi),
                "speed_acc_mps": 0.1,
            })
    # imu.csv 50 Hz
    t_imu = np.arange(0.0, 40.0, 0.02)
    a_long = np.interp(t_imu, t_gps, a_prof)
    rng = np.random.default_rng(7)
    with (sess / "imu.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["elapsed_ns", "sensor", "x", "y", "z"])
        w.writeheader()
        for ti, al in zip(t_imu, a_long):
            acc = g + al * axis + rng.normal(0, 0.01, size=3)
            w.writerow({
                "elapsed_ns": int(ti * 1e9),
                "sensor": "accel",
                "x": float(acc[0]),
                "y": float(acc[1]),
                "z": float(acc[2]),
            })
            # gyro quiet
            w.writerow({
                "elapsed_ns": int(ti * 1e9) + 1,
                "sensor": "gyro",
                "x": 0.0, "y": 0.0, "z": 0.0,
            })
    return sess


def test_fused_beats_zoh(tmp_path: Path):
    mod = _load()
    raw = tmp_path / "raw"
    _write_session(raw, "sessA")
    out = tmp_path / "out"
    mod.main(["--raw", str(raw), "--out", str(out)])
    data = json.loads((out / "fusion_eval.json").read_text(encoding="utf-8"))
    assert (out / "fusion_eval.png").exists()
    assert len(data["sessions"]) == 1
    s = data["sessions"][0]
    assert s["fused"]["p95"] is not None and s["zoh"]["p95"] is not None
    assert s["fused"]["p95"] < s["zoh"]["p95"]


def test_refuse_overwrite(tmp_path: Path):
    mod = _load()
    raw = tmp_path / "raw"
    _write_session(raw, "sessA")
    out = tmp_path / "out"
    mod.main(["--raw", str(raw), "--out", str(out)])
    with pytest.raises(SystemExit, match="refusing"):
        mod.main(["--raw", str(raw), "--out", str(out)])
