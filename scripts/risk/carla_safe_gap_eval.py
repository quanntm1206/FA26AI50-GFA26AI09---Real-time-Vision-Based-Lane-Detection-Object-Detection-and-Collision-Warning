"""Score CARLA safe-gap episodes against protocol gates (offline research only; no CARLA import).

  python scripts/risk/carla_safe_gap_eval.py --episodes episodes.jsonl --protocol protocol.json --out <dir>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from adas_baselines.risk.safe_gap import assess, load_rule, required_gap_m

NOTE = "offline research analysis; not a real-vehicle safety system"

def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 6) if xs else None


def prf(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6), "tp": tp, "fp": fp, "fn": fn}


def is_too_close_pred(state: str) -> bool:
    return state == "TOO_CLOSE"


def load_episodes(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def warning_latencies(frames: list[dict], pred_flags: list[bool]) -> dict:
    # frames sorted per episode by t_s; pred_flags aligned
    by_ep: dict[str, list[tuple[float, bool, bool]]] = defaultdict(list)
    for fr, pred in zip(frames, pred_flags):
        by_ep[str(fr["episode"])].append((float(fr["t_s"]), bool(fr["_gt_too_close"]), bool(pred)))
    lats: list[float] = []
    missed = 0
    for ep, seq in by_ep.items():
        seq = sorted(seq, key=lambda x: x[0])
        prev = False
        i = 0
        while i < len(seq):
            t, gt, pr = seq[i]
            if gt and not prev:
                # onset
                onset = t
                found = None
                for j in range(i, len(seq)):
                    if seq[j][2]:
                        found = seq[j][0] - onset
                        break
                    if not seq[j][1]:
                        break
                if found is None:
                    missed += 1
                else:
                    lats.append(found)
            prev = gt
            i += 1
    return {"p50_s": pct(lats, 50), "p95_s": pct(lats, 95), "n": len(lats), "missed": missed}

def evaluate(episodes: list[dict], protocol: dict, rule: dict, pred_k: float = 2.0) -> dict:
    gates = protocol.get("gates") or protocol
    speed_errs = []
    gap_errs = []
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    known_b = 0
    pred_a_flags = []
    pred_b_flags = []
    enriched = []

    for fr in episodes:
        gt_speed = float(fr["gt_speed_mps"])
        gt_gap = float(fr["gt_gap_m"])
        adverse = bool(fr.get("weather_adverse", False))
        sim_speed = fr.get("sim_gps_speed_mps")
        sim_sigma = fr.get("sim_gps_sigma_mps")
        pred_range = fr.get("pred_range_m")
        pred_rsigma = fr.get("pred_range_sigma_m")

        req_gt, _, _ = required_gap_m(gt_speed, rule, adverse=adverse)
        gt_too_close = req_gt is not None and gt_gap < req_gt
        row = dict(fr)
        row["_gt_too_close"] = gt_too_close
        enriched.append(row)

        if sim_speed is not None:
            speed_errs.append(abs(float(sim_speed) - gt_speed) * 3.6)
            req_sim, _, _ = required_gap_m(float(sim_speed), rule, adverse=adverse)
            if req_sim is not None and req_gt is not None:
                gap_errs.append(abs(req_sim - req_gt))

        # (a) GT range + sim speed
        a = assess(gt_gap, 0.0, None if sim_speed is None else float(sim_speed),
                   None if sim_sigma is None else float(sim_sigma), rule, adverse=adverse)
        pred_a = is_too_close_pred(a["state"])
        pred_a_flags.append(pred_a)
        if pred_a and gt_too_close:
            tp_a += 1
        elif pred_a and not gt_too_close:
            fp_a += 1
        elif (not pred_a) and gt_too_close:
            fn_a += 1

        # (b) predicted range + sim speed
        b = assess(None if pred_range is None else float(pred_range),
                   None if pred_rsigma is None else float(pred_rsigma),
                   None if sim_speed is None else float(sim_speed),
                   None if sim_sigma is None else float(sim_sigma), rule, adverse=adverse, k=pred_k)
        if b["state"] != "UNKNOWN":
            known_b += 1
        pred_b = is_too_close_pred(b["state"])
        pred_b_flags.append(pred_b)
        if pred_b and gt_too_close:
            tp_b += 1
        elif pred_b and not gt_too_close:
            fp_b += 1
        elif (not pred_b) and gt_too_close:
            fn_b += 1

    metrics_a = prf(tp_a, fp_a, fn_a)
    metrics_b = prf(tp_b, fp_b, fn_b)
    coverage_b = round(known_b / len(episodes), 6) if episodes else 0.0
    speed_p95 = pct(speed_errs, 95)
    lat = warning_latencies(enriched, pred_a_flags)

    gate_speed = float(gates["speed_p95_kmh"])
    gate_f1 = float(gates["f1_too_close_gt_range"])
    go = True
    reasons = []
    if speed_p95 is None or speed_p95 > gate_speed:
        go = False
        reasons.append("speed_p95_kmh")
    if metrics_a["f1"] < gate_f1:
        go = False
        reasons.append("f1_too_close_gt_range")

    return {
        "note": NOTE,
        "n_frames": len(episodes),
        "speed_error_kmh": {"p50": pct(speed_errs, 50), "p95": speed_p95},
        "required_gap_error_m": {"p50": pct(gap_errs, 50), "p95": pct(gap_errs, 95)},
        "too_close_gt_range": metrics_a,
        "too_close_pred_range": {**metrics_b, "coverage": coverage_b},
        "warning_latency_gt_range": lat,
        "gates": gates,
        "gate_failures": reasons,
        "decision": "GO" if go else "NO-GO",
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pred-k", type=float, default=2.0, help="uncertainty multiplier for the predicted-range assessment (b)")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    eval_path = out / "eval.json"
    if eval_path.exists():
        raise SystemExit(f"refusing to overwrite {eval_path}")
    with args.protocol.open(encoding="utf-8") as f:
        protocol = json.load(f)
    rule = load_rule()
    episodes = load_episodes(args.episodes)
    result = evaluate(episodes, protocol, rule, pred_k=args.pred_k)
    result["pred_k"] = args.pred_k
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    print(json.dumps({"out": str(out), "decision": result["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
