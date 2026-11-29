from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "a73_speed_audit", Path(__file__).resolve().parents[2] / "scripts/risk/a73_speed_audit.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

LAT0 = 10.0
LON0 = 106.0
M_PER_DEG_LAT = 111320.0


def write_gps(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["elapsed_ns", "lat", "lon", "speed_mps", "speed_acc_mps", "video_ms", "bearing_deg"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row = {k: r.get(k, "") for k in fields}
            w.writerow(row)


def write_imu(path: Path, n_sec: int, still_from_s: float | None = None, hz: int = 50) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["elapsed_ns", "sensor", "x", "y", "z"])
        w.writeheader()
        for i in range(n_sec * hz):
            t_s = i / hz
            ns = int(t_s * 1e9)
            still = still_from_s is not None and t_s >= still_from_s
            if still:
                ax, ay, az = 0.0, 0.0, 9.81
                gx, gy, gz = 0.001, 0.0, 0.0
            else:
                ax, ay, az = 0.5 * ((i % 5) - 2), 0.4 * ((i % 3) - 1), 9.81
                gx, gy, gz = 0.5, 0.2, 0.1
            w.writerow({"elapsed_ns": ns, "sensor": "accel", "x": ax, "y": ay, "z": az})
            w.writerow({"elapsed_ns": ns, "sensor": "gyro", "x": gx, "y": gy, "z": gz})


def write_imu_still(path: Path, n_sec: int = 15, hz: int = 50) -> None:
    write_imu(path, n_sec=n_sec, still_from_s=0.0, hz=hz)


def north_track(
    n: int = 40,
    speed: float = 15.0,
    doppler_bias: float = 0.0,
    dt_s: float = 1.0,
    bearing: float | None = 0.0,
    jitter_m: float = 0.0,
    seed: int = 0,
    jitter_cross_track: bool = False,
):
    import random
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        dist = speed * i * dt_s
        lat = LAT0 + dist / M_PER_DEG_LAT
        lon = LON0
        if jitter_m:
            if jitter_cross_track:
                # +/- jitter only in longitude so short C1 baselines inflate, long C1b chords do not
                sign = 1.0 if rng.random() < 0.5 else -1.0
                lon += (sign * jitter_m) / (M_PER_DEG_LAT * math.cos(math.radians(LAT0)))
            else:
                lat += (rng.uniform(-1, 1) * jitter_m) / M_PER_DEG_LAT
                lon += (rng.uniform(-1, 1) * jitter_m) / (M_PER_DEG_LAT * math.cos(math.radians(LAT0)))
        row = {
            "elapsed_ns": int(i * dt_s * 1e9),
            "lat": f"{lat:.10f}",
            "lon": f"{lon:.10f}",
            "speed_mps": f"{speed + doppler_bias:.6f}",
            "speed_acc_mps": "0.05",
            "video_ms": f"{i * dt_s * 1000:.1f}",
        }
        if bearing is not None:
            row["bearing_deg"] = f"{bearing:.2f}"
        rows.append(row)
    return rows


def test_c1b_pass_straight_with_bearing(tmp_path: Path):
    raw = tmp_path / "raw" / "sess_ok"
    out = tmp_path / "out_ok"
    rows = north_track(40, speed=15.0, bearing=0.0)
    # add still segment for C2
    last_lat = float(rows[-1]["lat"])
    still_start = 45
    for i in range(15):
        rows.append({
            "elapsed_ns": int((still_start + i) * 1e9),
            "lat": f"{last_lat:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": "0.0",
            "speed_acc_mps": "0.02",
            "video_ms": f"{(still_start + i) * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu(raw / "imu.csv", n_sec=65, still_from_s=float(still_start))
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    data = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))
    sess = data["sessions"][0]
    assert sess["c1b"]["n"] >= 30
    assert sess["c1b"]["abs_diff_kmh"]["p95"] <= 2.0
    assert sess["status"] == "PASS"
    assert (out / "speed_c1_hist.png").exists()


def test_c1b_pass_noisy_positions_c1_large(tmp_path: Path):
    raw = tmp_path / "raw" / "sess_jitter"
    out = tmp_path / "out_jitter"
    rows = north_track(40, speed=15.0, bearing=0.0, jitter_m=3.0, seed=1, jitter_cross_track=True)
    last_lat = float(rows[-1]["lat"])
    still_start = 45
    for i in range(15):
        rows.append({
            "elapsed_ns": int((still_start + i) * 1e9),
            "lat": f"{last_lat:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": "0.0",
            "speed_acc_mps": "0.02",
            "video_ms": f"{(still_start + i) * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu(raw / "imu.csv", n_sec=65, still_from_s=float(still_start))
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c1"]["abs_diff_kmh"]["p95"] > 2.0
    assert sess["c1b"]["abs_diff_kmh"]["p95"] <= 2.0
    assert sess["status"] == "PASS"


def test_c1b_excludes_curved_bearing(tmp_path: Path):
    raw = tmp_path / "raw" / "curved"
    rows = []
    for i in range(40):
        # gentle curve in position + bearing sweeps > 5 deg over 6-fix windows
        ang = i * 2.0  # deg
        dist = 15.0 * i
        lat = LAT0 + (dist * math.cos(math.radians(ang))) / M_PER_DEG_LAT
        lon = LON0 + (dist * math.sin(math.radians(ang))) / (M_PER_DEG_LAT * math.cos(math.radians(LAT0)))
        rows.append({
            "elapsed_ns": int(i * 1e9),
            "lat": f"{lat:.10f}",
            "lon": f"{lon:.10f}",
            "speed_mps": "15.0",
            "speed_acc_mps": "0.05",
            "video_ms": f"{i * 1000:.1f}",
            "bearing_deg": f"{ang:.2f}",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu(raw / "imu.csv", n_sec=45, still_from_s=None)
    out = tmp_path / "out_curve"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c1b"]["n"] == 0


def test_c1b_insufficient_few_windows(tmp_path: Path):
    raw = tmp_path / "raw" / "few"
    rows = north_track(20, speed=15.0, bearing=0.0)  # at most 15 windows < 30
    write_gps(raw / "gps.csv", rows)
    write_imu(raw / "imu.csv", n_sec=25, still_from_s=None)
    out = tmp_path / "out_few"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c1b"]["n"] < 30
    assert sess["status"] == "INSUFFICIENT"


def test_c2_pass_still_zero_speed(tmp_path: Path):
    raw = tmp_path / "raw" / "still_ok"
    rows = []
    for i in range(15):
        rows.append({
            "elapsed_ns": int(i * 1e9),
            "lat": f"{LAT0:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": "0.0",
            "speed_acc_mps": "0.02",
            "video_ms": f"{i * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu_still(raw / "imu.csv", n_sec=20)
    out = tmp_path / "out_c2ok"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c2"]["n"] >= 10
    assert sess["c2"]["doppler_kmh"]["p95"] <= 1.0


def test_c2_fail_still_nonzero_speed(tmp_path: Path):
    raw = tmp_path / "raw" / "still_bad"
    rows = []
    for i in range(15):
        rows.append({
            "elapsed_ns": int(i * 1e9),
            "lat": f"{LAT0:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": "2.0",
            "speed_acc_mps": "0.02",
            "video_ms": f"{i * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu_still(raw / "imu.csv", n_sec=20)
    out = tmp_path / "out_c2bad"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c2"]["doppler_kmh"]["p95"] > 1.0
    assert sess["status"] == "FAIL"


def test_c2_insufficient_few_still_fixes(tmp_path: Path):
    raw = tmp_path / "raw" / "still_few"
    rows = []
    for i in range(5):
        rows.append({
            "elapsed_ns": int(i * 1e9),
            "lat": f"{LAT0:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": "0.0",
            "speed_acc_mps": "0.02",
            "video_ms": f"{i * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu_still(raw / "imu.csv", n_sec=8)
    out = tmp_path / "out_insuff"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c2"]["n"] < 10
    assert sess["status"] == "INSUFFICIENT"


def test_c3_fail_speed_jump(tmp_path: Path):
    raw = tmp_path / "raw" / "jump"
    rows = []
    for i in range(10):
        spd = 5.0 if i < 5 else 25.0
        rows.append({
            "elapsed_ns": int(i * 1e9),
            "lat": f"{LAT0 + (i * 5.0) / M_PER_DEG_LAT:.10f}",
            "lon": f"{LON0:.10f}",
            "speed_mps": f"{spd:.3f}",
            "speed_acc_mps": "0.05",
            "video_ms": f"{i * 1000:.1f}",
            "bearing_deg": "0.0",
        })
    write_gps(raw / "gps.csv", rows)
    write_imu(raw / "imu.csv", n_sec=12, still_from_s=None)
    out = tmp_path / "out_c3"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    sess = json.loads((out / "speed_audit.json").read_text(encoding="utf-8"))["sessions"][0]
    assert sess["c3"]["frac_accel_gt_8"] > 0.001
    assert sess["status"] == "FAIL"


def test_refuses_overwrite(tmp_path: Path):
    raw = tmp_path / "raw" / "s"
    write_gps(raw / "gps.csv", north_track(5, bearing=0.0))
    write_imu(raw / "imu.csv", n_sec=5, still_from_s=None)
    out = tmp_path / "out_ow"
    audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        audit.main(["--raw", str(tmp_path / "raw"), "--out", str(out)])
