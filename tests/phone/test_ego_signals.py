"""amendment 38: ego speed / longitudinal acceleration (scripts/phone/ego_signals.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import ego_signals as es  # noqa: E402


def test_kitti_ego_columns_and_values(tmp_path):
    lines = []
    for i in range(3):
        f = ["0"] * 30
        f[8], f[14] = str(5.0 + i), str(0.5 * i)
        lines.append(" ".join(f))
    p = tmp_path / "0000.txt"
    p.write_text("\n".join(lines) + "\n")
    df = es.kitti_ego(p)
    assert list(df.columns) == ["frame", "video_ms", "speed_mps", "along_mps2"]
    assert df.frame.tolist() == [0, 1, 2] and df.video_ms.tolist() == [0, 100, 200]
    assert df.speed_mps.tolist() == [5.0, 6.0, 7.0] and df.along_mps2.tolist() == [0.0, 0.5, 1.0]


def test_kitti_short_line_raises(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text(" ".join(["0"] * 14) + "\n")
    with pytest.raises(ValueError):
        es.kitti_ego(p)


def make_seg(tmp_path, imu_kind="axis_y", n_s=1500, seed=0):
    rng = np.random.default_rng(seed)
    seg = tmp_path / "seg1"
    seg.mkdir()
    tg = np.arange(0, n_s)
    speed = 10 + (4 / (2 * np.pi)) * (1 - np.cos(2 * np.pi * tg / 4))   # integral of sin(2 pi t / 4); period < gravity window keeps it after the 2 s high-pass
    off_ns = 5_000_000_000
    pd.DataFrame({
        "elapsed_ns": (tg * 1e9 + off_ns).astype("int64"), "utc_ms": 0, "lat": 0.0, "lon": 0.0, "alt_m": 0.0, "h_acc_m": 1.0,
        "speed_mps": speed, "speed_acc_mps": 0.1, "bearing_deg": 0.0, "bearing_acc_deg": 1.0, "video_ms": tg * 1000 - 300,
    }).to_csv(seg / "gps.csv", index=False)
    ti = np.arange(0, n_s - 1, 0.02)
    a_long = np.sin(2 * np.pi * ti / 4)
    th = 0.3
    if imu_kind == "axis_y":
        acc = np.column_stack([9.81 * np.cos(th) * np.ones_like(ti), 9.81 * np.sin(th) + a_long, 0.3 * np.ones_like(ti)])
        acc = acc + rng.normal(0, 0.05, acc.shape)
    else:
        acc = rng.normal(0, 1.0, (len(ti), 3))
    rows = [pd.DataFrame({"elapsed_ns": (ti * 1e9 + off_ns).astype("int64"), "sensor": "accel", "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]}),
            pd.DataFrame({"elapsed_ns": (ti * 1e9 + off_ns).astype("int64"), "sensor": "gyro", "x": 0.0, "y": 0.0, "z": 0.0})]
    pd.concat(rows).sort_values("elapsed_ns").to_csv(seg / "imu.csv", index=False)
    vms = [int(i * 1000 / 3) for i in range(0, 3 * (n_s - 2) + 1)]
    pd.DataFrame({"frame": range(len(vms)), "video_ms": vms}).to_csv(seg / "frames.csv", index=False)
    return seg, tg, speed


def test_a73_axis_recovers_y(tmp_path):
    seg, _, _ = make_seg(tmp_path)
    u, r = es.a73_axis(seg)
    assert u.shape == (3,)
    assert abs(u[1]) / np.linalg.norm(u) > 0.95
    assert r > 0.9


def test_a73_ego_grid_and_interp(tmp_path):
    seg, tg, speed = make_seg(tmp_path)
    df = es.a73_ego(seg)
    assert list(df.columns) == ["video_ms", "speed_mps", "along_mps2", "along_src"]
    last = pd.read_csv(seg / "frames.csv").video_ms.max()
    assert np.all(np.diff(df.video_ms) == 100) and df.video_ms.iloc[0] == 0 and df.video_ms.iloc[-1] == (last // 100) * 100
    assert (df.along_src == "imu").all()
    for t, v in list(zip(tg * 1000 - 300, speed))[1:50:7]:
        if t % 100 == 0 and t >= 0:
            assert df.speed_mps[df.video_ms == t].iloc[0] == pytest.approx(v)


def test_a73_ego_falls_back_to_gps_on_noise(tmp_path):
    seg, _, _ = make_seg(tmp_path, imu_kind="noise", seed=3)
    df = es.a73_ego(seg)
    assert (df.along_src == "gps").all()
    assert np.isfinite(df.along_mps2).all()


def test_a73_few_gps_rows_raises(tmp_path):
    seg, _, _ = make_seg(tmp_path, n_s=120)
    pd.read_csv(seg / "gps.csv").head(5).to_csv(seg / "gps.csv", index=False)
    with pytest.raises(ValueError):
        es.a73_axis(seg)


def test_comma_ego_duplicate_timestamp_and_grid(tmp_path):
    t = np.array([0.0, 0.5, 1.0, 1.0, 1.00001, 1.5, 2.0, 2.5, 3.0])
    v = np.array([0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    df = es.comma_signal(t, v, 3.0)
    assert list(df.columns) == ["video_ms", "speed_mps", "along_mps2", "along_src"]
    assert df.video_ms.tolist() == list(range(0, 3001, 100))
    assert np.isfinite(df[["speed_mps", "along_mps2"]].to_numpy()).all() and (df.along_src == "can").all()
    assert df.along_mps2.iloc[15] == pytest.approx(2.0, abs=1e-6)


def test_comma_cli_index(tmp_path):
    seg = tmp_path / "seg"
    (seg / "global_pose").mkdir(parents=True)
    (seg / "processed_log" / "CAN" / "speed").mkdir(parents=True)
    ft = 100.0 + np.arange(0, 30) / 20.0
    with open(seg / "global_pose" / "frame_times", "wb") as f:
        np.save(f, ft)
    with open(seg / "processed_log" / "CAN" / "speed" / "t", "wb") as f:
        np.save(f, np.array([99.9, 100.5, 100.5, 101.0, 101.5, 102.0]))
    with open(seg / "processed_log" / "CAN" / "speed" / "value", "wb") as f:
        np.save(f, np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0]))
    idx = tmp_path / "idx.txt"
    idx.write_text(f"c001 {seg}\n", encoding="utf-8")
    out = tmp_path / "out"
    assert es.main(["comma", "--index", str(idx), "--out", str(out)]) == 0
    df = pd.read_csv(out / "comma_c001.csv")
    assert df.video_ms.iloc[0] == 0 and np.isfinite(df.along_mps2).all()
    assert es.main(["comma", "--seg", str(seg), "--name", "c002", "--out", str(out)]) == 0
    assert (out / "comma_c002.csv").is_file()
