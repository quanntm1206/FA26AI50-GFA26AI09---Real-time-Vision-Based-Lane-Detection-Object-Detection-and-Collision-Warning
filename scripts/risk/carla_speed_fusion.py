"""Tune / apply GPS+IMU speed fusion on CARLA capture frames (offline research).

  python scripts/risk/carla_speed_fusion.py --frames frames.jsonl --protocol v3.json --mode tune|apply --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.speed_fusion import (
    fuse_offline,
    sim_imu_from_speed,
    speed_error_by_phase,
)

NOTE = "offline research analysis; not a real-vehicle safety system"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def parse_tuning_grid(tuning) -> tuple[list[float], list[float]]:
    if isinstance(tuning, dict):
        return [float(x) for x in tuning["q_acc"]], [float(x) for x in tuning["q_bias"]]
    text = str(tuning)
    sets = re.findall(r"{([^}]+)}", text)
    if len(sets) < 2:
        return [0.05, 0.1, 0.2, 0.4], [0.001, 0.005, 0.02]
    q_acc = [float(x.strip()) for x in sets[0].split(",")]
    q_bias = [float(x.strip()) for x in sets[1].split(",")]
    return q_acc, q_bias

def episode_order(frames: list[dict]) -> list[str]:
    seen: list[str] = []
    for fr in frames:
        ep = str(fr.get("episode"))
        if ep not in seen:
            seen.append(ep)
    return seen

def group_by_episode(frames: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for fr in frames:
        by[str(fr.get("episode"))].append(fr)
    for ep in by:
        by[ep].sort(key=lambda r: float(r["t_s"]))
    return by
def gps_fixes_from_frames(
    rows: list[dict],
    lat_key: str,
    rate_hz: float,
) -> tuple[list[float], list[float]]:
    t_list = [float(r["t_s"]) for r in rows]
    if not t_list:
        return [], []
    max_t = max(t_list)
    n_fixes = int(np.floor(max_t * float(rate_hz))) + 1
    t_gps: list[float] = []
    v_gps: list[float] = []
    for k in range(n_fixes):
        ft = k / float(rate_hz)
        chosen = None
        for r in rows:
            if float(r["t_s"]) >= ft:
                chosen = r
                break
        if chosen is None:
            continue
        val = chosen.get(lat_key)
        if val is None:
            continue
        t_gps.append(ft)
        v_gps.append(float(val))
    return t_gps, v_gps

def latency_keys(protocol: dict) -> list[float]:
    return [float(x) for x in protocol["sim_gps"]["latencies_s"]]

def fuse_episode(
    rows: list[dict],
    protocol: dict,
    ep_index: int,
    q_acc: float,
    q_bias: float,
    latency_s: float,
) -> list[float | None]:
    t = [float(r["t_s"]) for r in rows]
    v_gt = [float(r["gt_speed_mps"]) for r in rows]
    sim_imu = protocol["sim_imu"]
    noise = float(sim_imu["noise_sigma_mps2"])
    seed_base = int(protocol.get("carla", {}).get("seed", 2032))  # protocol sim_imu.seed = "<carla.seed> + episode index"
    rng = np.random.default_rng(seed_base + int(ep_index))
    bias = float(rng.normal(0.0, 0.10))
    a_imu = sim_imu_from_speed(t, v_gt, noise, bias, seed=seed_base + int(ep_index))
    lat_key = f"sim_gps_speed_mps_L{float(latency_s):g}"
    rate = float(protocol["sim_gps"]["rate_hz"])
    t_gps, v_gps = gps_fixes_from_frames(rows, lat_key, rate)
    sigma = float(protocol["sim_gps"]["noise_sigma_mps"])
    return fuse_offline(t, a_imu, t_gps, v_gps, sigma, float(latency_s), q_acc, q_bias, t)

def _phase_summ(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(xs),
        "p50": float(np.percentile(xs, 50)),
        "p95": float(np.percentile(xs, 95)),
    }
def pool_phase(
    episodes: list[tuple[list[float], list[float], list[float | None]]],
) -> dict:
    buckets: dict[str, list[float]] = {"startup": [], "transient": [], "steady": []}
    for t, v_gt, v_est in episodes:
        t0 = t[0] if t else 0.0
        n = len(t)
        a_gt = [0.0] * n
        for i in range(n):
            if i == 0 and n > 1 and t[1] != t[0]:
                a_gt[i] = (v_gt[1] - v_gt[0]) / (t[1] - t[0])
            elif i == n - 1 and n > 1 and t[-1] != t[-2]:
                a_gt[i] = (v_gt[-1] - v_gt[-2]) / (t[-1] - t[-2])
            elif 0 < i < n - 1 and t[i + 1] != t[i - 1]:
                a_gt[i] = (v_gt[i + 1] - v_gt[i - 1]) / (t[i + 1] - t[i - 1])
        for i in range(n):
            if v_est[i] is None:
                continue
            err = abs(float(v_est[i]) - float(v_gt[i])) * 3.6
            if t[i] - t0 < 10.0:
                buckets["startup"].append(err)
            elif abs(a_gt[i]) >= 0.5:
                buckets["transient"].append(err)
            else:
                buckets["steady"].append(err)
    return {k: _phase_summ(v) for k, v in buckets.items()}

def run_tune(frames_path: Path, protocol_path: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    frames = read_jsonl(frames_path)
    by_ep = group_by_episode(frames)
    order = episode_order(frames)
    q_accs, q_biases = parse_tuning_grid(protocol.get("fusion", {}).get("tuning", ""))
    primary = float(protocol["sim_gps"]["primary_latency_s"])
    grid = []
    best = None
    best_score = None
    for qa in q_accs:
        for qb in q_biases:
            all_errs: list[float] = []
            for ep_i, ep in enumerate(order):
                rows = by_ep[ep]
                fused = fuse_episode(rows, protocol, ep_i, qa, qb, primary)
                for r, v in zip(rows, fused):
                    if v is None:
                        continue
                    all_errs.append(abs(float(v) - float(r["gt_speed_mps"])) * 3.6)
            score = float(np.percentile(all_errs, 95)) if all_errs else float("inf")
            grid.append({
                "q_acc": qa,
                "q_bias": qb,
                "speed_p95_kmh": None if not all_errs else score,
                "n": len(all_errs),
            })
            if best_score is None or score < best_score:
                best_score = score
                best = {"q_acc": qa, "q_bias": qb}
    result = {
        "note": NOTE,
        "best": best,
        "grid": grid,
        "dev_capture_sha256": sha256_file(frames_path),
        "protocol_sha256": sha256_file(protocol_path),
        "primary_latency_s": primary,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    return result


def run_apply(frames_path: Path, protocol_path: Path, params_path: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    phase_path = Path(str(out) + ".phase.json")
    if phase_path.exists():
        raise SystemExit(f"refusing to overwrite {phase_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    params = json.loads(params_path.read_text(encoding="utf-8"))
    best = params.get("best", params)
    q_acc = float(best["q_acc"])
    q_bias = float(best["q_bias"])
    frames = read_jsonl(frames_path)
    by_ep = group_by_episode(frames)
    order = episode_order(frames)
    lats = latency_keys(protocol)

    fused_cache: dict[tuple[str, float], list[float | None]] = {}
    for lat in lats:
        for ep_i, ep in enumerate(order):
            fused_cache[(ep, lat)] = fuse_episode(by_ep[ep], protocol, ep_i, q_acc, q_bias, lat)

    phase: dict = {"note": NOTE, "fused": {}, "zoh": {}}
    for lat in lats:
        fused_eps = []
        zoh_eps = []
        lat_key = f"sim_gps_speed_mps_L{float(lat):g}"
        for ep in order:
            rows = by_ep[ep]
            t = [float(r["t_s"]) for r in rows]
            v_gt = [float(r["gt_speed_mps"]) for r in rows]
            fused = fused_cache[(ep, lat)]
            v_z = [None if r.get(lat_key) is None else float(r[lat_key]) for r in rows]
            fused_eps.append((t, v_gt, fused))
            zoh_eps.append((t, v_gt, v_z))
        phase["fused"][f"L{float(lat):g}"] = pool_phase(fused_eps)
        phase["zoh"][f"L{float(lat):g}"] = pool_phase(zoh_eps)

    ep_pos: dict[str, int] = defaultdict(int)
    n_out = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for fr in frames:
            ep = str(fr.get("episode"))
            pos = ep_pos[ep]
            ep_pos[ep] += 1
            row = {
                "episode": fr.get("episode"),
                "frame_id": fr.get("frame_id"),
                "t_s": fr.get("t_s"),
                "gt_speed_mps": fr.get("gt_speed_mps"),
                "gt_gap_m": fr.get("gt_gap_m"),
                "weather_adverse": fr.get("weather_adverse", False),
                "sim_gps_sigma_mps": fr.get("sim_gps_sigma_mps"),
                "note": NOTE,
            }
            for lat in lats:
                lat_key = f"sim_gps_speed_mps_L{float(lat):g}"
                row[f"zoh_speed_mps_L{float(lat):g}"] = fr.get(lat_key)
                row[f"fused_speed_mps_L{float(lat):g}"] = fused_cache[(ep, lat)][pos]
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
            n_out += 1
    with phase_path.open("w", encoding="utf-8") as f:
        json.dump(phase, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    return {"n": n_out, "phase": str(phase_path)}

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--mode", choices=("tune", "apply"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params", type=Path, default=None, help="fusion_params json (apply mode)")
    args = ap.parse_args(argv)

    if args.mode == "tune":
        result = run_tune(args.frames, args.protocol, args.out)
        print(json.dumps({"out": str(args.out), "best": result["best"]}, indent=1, ensure_ascii=False))
    else:
        if args.params is None:
            raise SystemExit("--params is required for --mode apply")
        result = run_apply(args.frames, args.protocol, args.params, args.out)
        print(json.dumps({"out": str(args.out), "n": result["n"], "phase": result["phase"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
