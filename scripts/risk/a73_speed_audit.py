"""Audit A73 GPS Doppler speed quality vs position / still IMU (offline research only).

  python scripts/risk/a73_speed_audit.py --raw <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NOTE = "offline research analysis; not a real-vehicle safety system"
GATES = {
    "c1b_p95_kmh": 2.0,
    "c1b_min_n": 30,
    "c2_p95_kmh": 1.0,
    "c2_min_n": 10,
    "c3_frac": 0.001,
    "c1_reported_not_gated": True,
}


def fnum(v: str | None) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 4) if xs else None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))

def read_gps(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lat, lon, ns = fnum(row.get("lat")), fnum(row.get("lon")), fnum(row.get("elapsed_ns"))
            speed = fnum(row.get("speed_mps"))
            if lat is None or lon is None or ns is None:
                continue
            out.append({
                "lat": lat,
                "lon": lon,
                "ns": ns,
                "speed_mps": speed,
                "speed_acc_mps": fnum(row.get("speed_acc_mps")),
                "video_ms": fnum(row.get("video_ms")),
                "bearing_deg": fnum(row.get("bearing_deg")),
            })
    return sorted(out, key=lambda g: g["ns"])


def read_imu(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sensor = (row.get("sensor") or "").strip().lower()
            if sensor not in {"gyro", "accel"}:
                continue
            ns = fnum(row.get("elapsed_ns"))
            x, y, z = fnum(row.get("x")), fnum(row.get("y")), fnum(row.get("z"))
            if ns is None or x is None or y is None or z is None:
                continue
            out.append({"ns": ns, "sensor": sensor, "x": x, "y": y, "z": z,
                        "norm": math.sqrt(x * x + y * y + z * z)})
    return sorted(out, key=lambda r: r["ns"])


def find_sessions(raw: Path) -> list[Path]:
    sessions: dict[str, Path] = {}
    for gps in raw.rglob("gps.csv"):
        sessions[str(gps.parent.resolve())] = gps.parent
    return sorted(sessions.values(), key=lambda p: str(p))


def c1_diffs(fixes: list[dict], min_kmh: float) -> list[float]:
    diffs: list[float] = []
    min_mps = min_kmh / 3.6
    for a, b in zip(fixes, fixes[1:]):
        dt = (b["ns"] - a["ns"]) / 1e9
        if not (0.5 < dt <= 1.5):
            continue
        sa, sb = a["speed_mps"], b["speed_mps"]
        if sa is None or sb is None or sa <= min_mps or sb <= min_mps:
            continue
        pos_mps = haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]) / dt
        mean_dop = 0.5 * (sa + sb)
        diffs.append(abs(pos_mps - mean_dop) * 3.6)
    return diffs


def circular_range_deg(bearings: list[float]) -> float:
    if len(bearings) <= 1:
        return 0.0
    xs = sorted((b % 360.0) for b in bearings)
    max_gap = (xs[0] + 360.0) - xs[-1]
    for a, b in zip(xs, xs[1:]):
        max_gap = max(max_gap, b - a)
    return 360.0 - max_gap


def c1b_diffs(fixes: list[dict], min_kmh: float) -> list[float]:
    diffs: list[float] = []
    min_mps = min_kmh / 3.6
    for i in range(len(fixes) - 5):
        a = fixes[i]
        b = fixes[i + 5]
        window = fixes[i : i + 6]
        dt = (b["ns"] - a["ns"]) / 1e9
        if not (4.5 < dt <= 5.5):
            continue
        speeds = [g["speed_mps"] for g in window]
        if any(s is None or s <= min_mps for s in speeds):
            continue
        bearings = [g["bearing_deg"] for g in window]
        if any(br is None for br in bearings):
            continue
        if circular_range_deg([float(br) for br in bearings]) >= 5.0:
            continue
        chord_mps = haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]) / dt
        mean_dop = float(np.mean(speeds))
        diffs.append(abs(chord_mps - mean_dop) * 3.6)
    return diffs


def still_windows(imu: list[dict], still_acc_std: float, still_gyro: float) -> list[tuple[float, float]]:
    if not imu:
        return []
    accel = [r for r in imu if r["sensor"] == "accel"]
    gyro = [r for r in imu if r["sensor"] == "gyro"]
    if not accel or not gyro:
        return []
    accel_ns = np.asarray([r["ns"] for r in accel], dtype=np.float64)
    accel_norm = np.asarray([r["norm"] for r in accel], dtype=np.float64)
    gyro_ns = np.asarray([r["ns"] for r in gyro], dtype=np.float64)
    gyro_norm = np.asarray([r["norm"] for r in gyro], dtype=np.float64)
    t0 = float(imu[0]["ns"])
    t1 = float(imu[-1]["ns"])
    windows: list[tuple[float, float]] = []
    win = 1e9
    t = t0
    while t + win <= t1 + 1:
        end = t + win
        ai0 = int(np.searchsorted(accel_ns, t, side="left"))
        ai1 = int(np.searchsorted(accel_ns, end, side="left"))
        gi0 = int(np.searchsorted(gyro_ns, t, side="left"))
        gi1 = int(np.searchsorted(gyro_ns, end, side="left"))
        acc = accel_norm[ai0:ai1]
        gyr = gyro_norm[gi0:gi1]
        if len(acc) >= 2 and len(gyr) >= 1:
            if float(np.std(acc)) < still_acc_std and float(np.mean(gyr)) < still_gyro:
                windows.append((t, end))
        t += win
    return windows


def in_still(ns: float, windows: list[tuple[float, float]]) -> bool:
    for a, b in windows:
        if a <= ns < b:
            return True
    return False


def c2_still_speeds(fixes: list[dict], imu: list[dict], still_acc_std: float, still_gyro: float) -> list[float]:
    wins = still_windows(imu, still_acc_std, still_gyro)
    out: list[float] = []
    for g in fixes:
        if g["speed_mps"] is None:
            continue
        if in_still(g["ns"], wins):
            out.append(g["speed_mps"] * 3.6)
    return out


def c3_accel_frac(fixes: list[dict]) -> tuple[float | None, int]:
    n = 0
    bad = 0
    for a, b in zip(fixes, fixes[1:]):
        sa, sb = a["speed_mps"], b["speed_mps"]
        if sa is None or sb is None:
            continue
        dt = (b["ns"] - a["ns"]) / 1e9
        if dt <= 0:
            continue
        n += 1
        if abs(sb - sa) / dt > 8.0:
            bad += 1
    if n == 0:
        return None, 0
    return bad / n, n


def gate_status(
    c1b_p95: float | None,
    c1b_n: int,
    c2_p95: float | None,
    c2_n: int,
    c3_frac: float | None,
) -> str:
    fails: list[str] = []
    insuff: list[str] = []
    if c1b_n < GATES["c1b_min_n"] or c1b_p95 is None:
        insuff.append("C1b")
    elif c1b_p95 > GATES["c1b_p95_kmh"]:
        fails.append("C1b")
    if c2_n < GATES["c2_min_n"] or c2_p95 is None:
        insuff.append("C2")
    elif c2_p95 > GATES["c2_p95_kmh"]:
        fails.append("C2")
    if c3_frac is None:
        insuff.append("C3")
    elif c3_frac > GATES["c3_frac"]:
        fails.append("C3")
    if fails:
        return "FAIL"
    if insuff:
        return "INSUFFICIENT"
    return "PASS"

def audit_session(session: Path, min_kmh: float, still_acc_std: float, still_gyro: float) -> tuple[dict, list[float], list[float], list[float]]:
    fixes = read_gps(session / "gps.csv")
    imu = read_imu(session / "imu.csv")
    diffs = c1_diffs(fixes, min_kmh)
    diffs_b = c1b_diffs(fixes, min_kmh)
    still_speeds = c2_still_speeds(fixes, imu, still_acc_std, still_gyro)
    c3_frac, c3_n = c3_accel_frac(fixes)
    accs = [g["speed_acc_mps"] for g in fixes if g["speed_acc_mps"] is not None]
    speeds = [g["speed_mps"] for g in fixes if g["speed_mps"] is not None]
    span_s = (fixes[-1]["ns"] - fixes[0]["ns"]) / 1e9 if len(fixes) >= 2 else 0.0
    c1_p95 = pct(diffs, 95)
    c1b_p95 = pct(diffs_b, 95)
    c2_p95 = pct(still_speeds, 95)
    status = gate_status(c1b_p95, len(diffs_b), c2_p95, len(still_speeds), c3_frac)
    summary = {
        "session": session.name,
        "path": str(session),
        "fixes": len(fixes),
        "span_s": round(span_s, 3),
        "speed_acc_mps": {"p50": pct(accs, 50), "p95": pct(accs, 95)},
        "v_max_kmh": round(max(speeds) * 3.6, 4) if speeds else None,
        "c1": {"n": len(diffs), "abs_diff_kmh": {"p50": pct(diffs, 50), "p95": c1_p95}},
        "c1b": {"n": len(diffs_b), "abs_diff_kmh": {"p50": pct(diffs_b, 50), "p95": c1b_p95}},
        "c2": {"n": len(still_speeds), "doppler_kmh": {"p50": pct(still_speeds, 50), "p95": c2_p95}},
        "c3": {"n": c3_n, "frac_accel_gt_8": None if c3_frac is None else round(c3_frac, 6)},
        "status": status,
    }
    return summary, diffs, diffs_b, still_speeds


def write_plot(all_diffs: list[float], all_diffs_b: list[float], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title, color in (
        (axes[0], all_diffs, "C1 consecutive", "#4a6fa5"),
        (axes[1], all_diffs_b, "C1b chord (5s)", "#6b8f71"),
    ):
        if data:
            ax.hist(data, bins=min(40, max(5, len(data))), color=color, edgecolor="white")
        ax.set_xlabel("|position - Doppler| (km/h)")
        ax.set_ylabel("count")
        ax.set_title(title)
    fig.suptitle("Speed audit C1 / C1b (pooled)")
    fig.tight_layout()
    fig.savefig(out / "speed_c1_hist.png", dpi=120)
    plt.close(fig)


def overall_status(
    sessions: list[dict],
    all_diffs: list[float],
    all_diffs_b: list[float],
    all_still: list[float],
    c3_fracts: list[float],
) -> dict:
    c1_p95 = pct(all_diffs, 95)
    c1b_p95 = pct(all_diffs_b, 95)
    c2_p95 = pct(all_still, 95)
    c3_frac = float(np.mean(c3_fracts)) if c3_fracts else None
    status = gate_status(c1b_p95, len(all_diffs_b), c2_p95, len(all_still), c3_frac)
    if any(s["status"] == "FAIL" for s in sessions):
        status = "FAIL"
    elif status == "PASS" and any(s["status"] == "INSUFFICIENT" for s in sessions):
        status = "INSUFFICIENT"
    return {
        "c1": {"n": len(all_diffs), "abs_diff_kmh": {"p50": pct(all_diffs, 50), "p95": c1_p95}},
        "c1b": {"n": len(all_diffs_b), "abs_diff_kmh": {"p50": pct(all_diffs_b, 50), "p95": c1b_p95}},
        "c2": {"n": len(all_still), "doppler_kmh": {"p50": pct(all_still, 50), "p95": c2_p95}},
        "c3": {"frac_accel_gt_8": None if c3_frac is None else round(c3_frac, 6)},
        "status": status,
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-kmh", type=float, default=10.0)
    ap.add_argument("--still-acc-std", type=float, default=0.15)
    ap.add_argument("--still-gyro", type=float, default=0.05)
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "speed_audit.json"
    if json_path.exists():
        raise SystemExit(f"refusing to overwrite {json_path}")

    sessions_out: list[dict] = []
    all_diffs: list[float] = []
    all_diffs_b: list[float] = []
    all_still: list[float] = []
    c3_fracts: list[float] = []

    for session in find_sessions(args.raw):
        summary, diffs, diffs_b, still_speeds = audit_session(
            session, args.min_kmh, args.still_acc_std, args.still_gyro
        )
        sessions_out.append(summary)
        all_diffs.extend(diffs)
        all_diffs_b.extend(diffs_b)
        all_still.extend(still_speeds)
        frac = summary["c3"]["frac_accel_gt_8"]
        if frac is not None:
            c3_fracts.append(frac)

    overall = overall_status(sessions_out, all_diffs, all_diffs_b, all_still, c3_fracts)
    payload = {
        "note": NOTE,
        "gates": GATES,
        "min_kmh": args.min_kmh,
        "still_acc_std": args.still_acc_std,
        "still_gyro": args.still_gyro,
        "sessions": sessions_out,
        "overall": overall,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
        f.write(chr(10))

    csv_path = out / "speed_audit_sessions.csv"
    fields = [
        "session", "fixes", "span_s", "v_max_kmh", "c1_n", "c1_p50", "c1_p95",
        "c1b_n", "c1b_p50", "c1b_p95",
        "c2_n", "c2_p50", "c2_p95", "c3_frac", "status",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in sessions_out:
            w.writerow({
                "session": s["session"],
                "fixes": s["fixes"],
                "span_s": s["span_s"],
                "v_max_kmh": s["v_max_kmh"],
                "c1_n": s["c1"]["n"],
                "c1_p50": s["c1"]["abs_diff_kmh"]["p50"],
                "c1_p95": s["c1"]["abs_diff_kmh"]["p95"],
                "c1b_n": s["c1b"]["n"],
                "c1b_p50": s["c1b"]["abs_diff_kmh"]["p50"],
                "c1b_p95": s["c1b"]["abs_diff_kmh"]["p95"],
                "c2_n": s["c2"]["n"],
                "c2_p50": s["c2"]["doppler_kmh"]["p50"],
                "c2_p95": s["c2"]["doppler_kmh"]["p95"],
                "c3_frac": s["c3"]["frac_accel_gt_8"],
                "status": s["status"],
            })

    write_plot(all_diffs, all_diffs_b, out)
    print(json.dumps({"out": str(out), "overall": overall["status"], "sessions": len(sessions_out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
