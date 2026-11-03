"""crash_closed_loop_v1: brake calibration + analytic outcome predictor.
calibrate(p1_dir, braked_dir, brake) -> mean ego deceleration a(tau) per 0.1 s since brake onset (averaged over calibration speeds).
predict(rows_pass1, t_brake, a_curve) -> predicted min gap / collision / impact speed, using the pass-1 lead (hazard) motion, which does not
react to the ego, and the ego speed integrated from the calibrated deceleration curve.
"""
import json, math
from collections import defaultdict
from pathlib import Path

DT = 0.1


def _rows(cap):
    out = defaultdict(list)
    for l in open(Path(cap) / "frames.jsonl", encoding="utf-8"):
        r = json.loads(l); out[r["episode"]].append(r)
    return {k: sorted(v, key=lambda r: r["t_s"]) for k, v in out.items()}


def calibrate(braked_dir):
    curves = []
    for ep, rows in _rows(braked_dir).items():
        br = [r for r in rows if r.get("ego_braking")]
        if len(br) < 3:
            continue
        pre = [r for r in rows if not r.get("ego_braking")]
        v_prev = pre[-1]["gt_speed_mps"] if pre else br[0]["gt_speed_mps"]
        c = []
        for r in br:
            if v_prev < 0.3:
                break
            c.append((v_prev - r["gt_speed_mps"]) / DT); v_prev = r["gt_speed_mps"]
        curves.append(c)
    n = max(len(c) for c in curves)
    mean = []
    for i in range(n):
        vals = [c[i] for c in curves if i < len(c)]
        mean.append(sum(vals) / len(vals))
    return mean


def predict(rows, t_brake, a_curve):
    """rows: pass-1 GT rows of one episode (10 Hz). Ego follows pass 1 until t_brake, then decelerates per a_curve
    (last value held). Hazard keeps its pass-1 speed history (held after the last row). Returns predicted min gap etc."""
    pre = [r for r in rows if r["t_s"] <= t_brake + 1e-9]
    if not pre or pre[-1].get("gt_gap_m") is None:
        g0 = next((r["gt_gap_m"] for r in rows if r["t_s"] >= t_brake and r.get("gt_gap_m") is not None), None)
        if g0 is None:
            return {"predictable": False}
        start = next(r for r in rows if r["t_s"] >= t_brake and r.get("gt_gap_m") is not None)
    else:
        start = pre[-1]
    gap, v = start["gt_gap_m"], start["gt_speed_mps"]
    lead_hist = [r for r in rows if r["t_s"] >= start["t_s"]]
    vl_last = start["lead_speed_mps"] or 0.0
    min_gap, i, tau = gap, 0, 0.0
    while v > 0.05 and tau < 15.0:
        a = a_curve[min(i, len(a_curve) - 1)] if a_curve else 6.0
        v_new = max(0.0, v - a * DT)
        vl = (lead_hist[i]["lead_speed_mps"] if i < len(lead_hist) and lead_hist[i].get("lead_speed_mps") is not None else vl_last) or 0.0
        vl_last = vl
        gap -= ((v + v_new) / 2 - vl) * DT
        if gap < min_gap:
            min_gap = gap
        if gap <= 0.0:
            return {"predictable": True, "pred_collision": True, "pred_min_gap_m": gap, "pred_impact_speed_mps": v_new}
        v, i, tau = v_new, i + 1, tau + DT
    return {"predictable": True, "pred_collision": False, "pred_min_gap_m": min_gap, "pred_impact_speed_mps": None}


if __name__ == "__main__":
    import sys
    out = {}
    for b, d in (("1.0", sys.argv[1]), ("0.4", sys.argv[2])):
        out[b] = calibrate(d)
        print(b, [round(x, 2) for x in out[b][:25]])
    Path(sys.argv[3]).write_text(json.dumps({"dt": DT, "a_curve_mps2": out}, indent=1), encoding="utf-8")
