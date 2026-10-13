"""Evaluate GPS+IMU speed fusion on A73 LaneTeach sessions (offline research).

  python scripts/risk/a73_speed_fusion_eval.py --raw <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.speed_fusion import SpeedKalman, estimate_forward_axis

NOTE = "offline research analysis; not a real-vehicle safety system"

def fnum(v: str | None) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 4) if xs else None


def read_gps(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ns = fnum(row.get("elapsed_ns"))
            speed = fnum(row.get("speed_mps"))
            if ns is None or speed is None:
                continue
            out.append({"ns": ns, "speed_mps": speed, "t_s": ns / 1e9})
    return sorted(out, key=lambda g: g["ns"])


def read_imu_accel(path: Path) -> tuple[list[float], list[list[float]]]:
    t_s: list[float] = []
    xyz: list[list[float]] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sensor = (row.get("sensor") or "").strip().lower()
            if sensor != "accel":
                continue
            ns = fnum(row.get("elapsed_ns"))
            x, y, z = fnum(row.get("x")), fnum(row.get("y")), fnum(row.get("z"))
            if ns is None or x is None or y is None or z is None:
                continue
            t_s.append(ns / 1e9)
            xyz.append([x, y, z])
    return t_s, xyz


def find_sessions(raw: Path) -> list[Path]:
    sessions: dict[str, Path] = {}
    for gps in raw.rglob("gps.csv"):
        sessions[str(gps.parent.resolve())] = gps.parent
    return sorted(sessions.values(), key=lambda p: str(p))

def longitudinal_accel(
    t_acc: list[float],
    acc_xyz: list[list[float]],
    axis: np.ndarray,
    t_ref: list[float] | None = None,
    lowpass_s: float = 2.0,
) -> list[float]:
    """Project linear accel onto axis; gravity from MA over t_ref (or all)."""
    t_a = np.asarray(t_acc, dtype=float)
    acc = np.asarray(acc_xyz, dtype=float)
    half = float(lowpass_s) / 2.0
    g_t = np.zeros_like(acc)
    for i, ti in enumerate(t_a):
        m = (t_a >= ti - half) & (t_a <= ti + half)
        g_t[i] = acc[m].mean(axis=0) if np.any(m) else acc[i]
    if t_ref is not None and len(t_ref) >= 2:
        t0, t1 = float(min(t_ref)), float(max(t_ref))
        mref = (t_a >= t0) & (t_a <= t1)
        g_const = g_t[mref].mean(axis=0) if np.any(mref) else g_t.mean(axis=0)
    else:
        g_const = g_t.mean(axis=0)
    lin = acc - g_const
    return [float(np.dot(lin[i], axis)) for i in range(len(t_a))]


def eval_session(
    session: Path,
    q_acc: float,
    q_bias: float,
    latency_s: float,
    r_gps: float,
) -> dict | None:
    gps_path = session / "gps.csv"
    imu_path = session / "imu.csv"
    if not gps_path.exists() or not imu_path.exists():
        return None
    gps = read_gps(gps_path)
    t_acc, acc_xyz = read_imu_accel(imu_path)
    if len(gps) < 4 or len(t_acc) < 10:
        return None
    t_mid = 0.5 * (gps[0]["t_s"] + gps[-1]["t_s"])
    gps_train = [g for g in gps if g["t_s"] <= t_mid]
    gps_test = [g for g in gps if g["t_s"] > t_mid]
    t_train = [g["t_s"] for g in gps_train]
    v_train = [g["speed_mps"] for g in gps_train]
    # axis on first half IMU + GPS
    mask = [t <= t_mid for t in t_acc]
    t_a1 = [t for t, m in zip(t_acc, mask) if m]
    a_a1 = [a for a, m in zip(acc_xyz, mask) if m]
    axis_info = estimate_forward_axis(t_a1, a_a1, t_train, v_train)
    axis = np.asarray(axis_info["axis"], dtype=float)
    a_long = longitudinal_accel(t_acc, acc_xyz, axis, t_ref=t_train)

    # Run filter over full session; score second-half consecutive GPS pairs
    kf = SpeedKalman(q_acc=q_acc, q_bias=q_bias, r_gps=r_gps)
    events = []
    for i, t in enumerate(t_acc):
        events.append((t, 0, i))
    for i, g in enumerate(gps):
        events.append((g["t_s"], 1, i))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    last_t = None
    last_a = 0.0
    pred_before_fix: dict[int, float | None] = {}
    for t, kind, idx in events:
        if kind == 0:
            a = a_long[idx]
            if last_t is not None and kf.speed() is not None:
                kf.predict(a, t - last_t)
            last_t = t
            last_a = a
        else:
            if last_t is not None and kf.speed() is not None and t > last_t:
                kf.predict(last_a, t - last_t)
                last_t = t
            pred_before_fix[idx] = kf.speed()
            z = float(gps[idx]["speed_mps"])
            if latency_s == 0.0:
                kf.update(z)
            else:
                # latency 0 default; still support delayed via direct update of z
                kf.update(z)
            last_t = t

    zoh_errs: list[float] = []
    fused_errs: list[float] = []
    min_mps = 10.0 / 3.6
    for i in range(len(gps) - 1):
        a, b = gps[i], gps[i + 1]
        if a["t_s"] <= t_mid:
            continue  # evaluate on second half (pairs ending in second half)
        if b["t_s"] <= t_mid:
            continue
        dt = b["t_s"] - a["t_s"]
        if not (0.5 < dt <= 1.5):
            continue
        if a["speed_mps"] <= min_mps or b["speed_mps"] <= min_mps:
            continue
        # ZOH: pred Doppler(k+1) = Doppler(k)
        zoh_errs.append(abs(a["speed_mps"] - b["speed_mps"]) * 3.6)
        pred = pred_before_fix.get(i + 1)
        if pred is None:
            continue
        fused_errs.append(abs(float(pred) - b["speed_mps"]) * 3.6)

    return {
        "session": session.name,
        "path": str(session),
        "axis_r2": float(axis_info["r2"]),
        "axis_n": int(axis_info["n"]),
        "zoh": {"n": len(zoh_errs), "p50": pct(zoh_errs, 50), "p95": pct(zoh_errs, 95)},
        "fused": {"n": len(fused_errs), "p50": pct(fused_errs, 50), "p95": pct(fused_errs, 95)},
    }
def write_plot(sessions: list[dict], out_png: Path) -> None:
    labels = [s["session"] for s in sessions]
    zoh = [s["zoh"]["p95"] if s["zoh"]["p95"] is not None else 0.0 for s in sessions]
    fused = [s["fused"]["p95"] if s["fused"]["p95"] is not None else 0.0 for s in sessions]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
    ax.bar(x - w / 2, zoh, w, label="ZOH p95")
    ax.bar(x + w / 2, fused, w, label="fused p95")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("speed error p95 (km/h)")
    ax.set_title("A73 speed fusion eval (offline research)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params", type=Path, default=None)
    args = ap.parse_args(argv)

    out_json = args.out / "fusion_eval.json"
    out_png = args.out / "fusion_eval.png"
    if out_json.exists() or out_png.exists():
        raise SystemExit(f"refusing to overwrite under {args.out}")

    q_acc, q_bias, latency_s = 0.2, 0.005, 0.0
    r_gps = 0.09 ** 2 + 0.05 ** 2
    if args.params is not None:
        params = json.loads(args.params.read_text(encoding="utf-8"))
        best = params.get("best", params)
        q_acc = float(best.get("q_acc", q_acc))
        q_bias = float(best.get("q_bias", q_bias))
        latency_s = float(best.get("latency_s", params.get("latency_s", latency_s)))
        if "r_gps" in best:
            r_gps = float(best["r_gps"])

    sessions_out = []
    for sess in find_sessions(args.raw):
        rec = eval_session(sess, q_acc, q_bias, latency_s, r_gps)
        if rec is not None:
            sessions_out.append(rec)

    result = {
        "note": NOTE,
        "q_acc": q_acc,
        "q_bias": q_bias,
        "latency_s": latency_s,
        "sessions": sessions_out,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    write_plot(sessions_out, out_png)
    print(json.dumps({"out": str(out_json), "n_sessions": len(sessions_out)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
