"""crash_closed_loop_v1 scoring: pass 1 (no system) vs pass 2 (system: brake at t_w + 1.2 s) [+ oracle pass 2].
  python crash_score.py --p1 <pass1 cap> --p2 <pass2 cap> [--oracle <oracle pass2 cap>] --sched sched.json --detail warn_detail.json
                        --brake 1.0 --calib brake_calib_v1.json --out score.json
Avoided = pass-1 episode reached a crash (collision or gap <= 0.5 m) and the pass-2 episode has no collision.
Baseline impact speed = ego speed at the end of pass 1 (ego never brakes there)."""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import crash_predict as cp  # noqa: E402

REAR = ("CCRs", "CCRm", "CCRb", "MOTO", "MOTOm", "MOTOb")


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def rep(cap):
    return {e["name"]: e for e in json.load(open(Path(cap) / "capture_report.json"))["episodes"]}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--p1", "--p2", "--sched", "--detail", "--calib", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--oracle"); ap.add_argument("--brake", required=True)
    a = ap.parse_args()
    r1, r2 = rep(a.p1), rep(a.p2); ro = rep(a.oracle) if a.oracle else {}
    rows1 = cp._rows(a.p1); sched = json.load(open(a.sched)); det = json.load(open(a.detail))["episodes"]
    cal = json.load(open(a.calib))["a_curve_mps2"][a.brake]
    per = []
    for ep, e1 in r1.items():
        crash1 = bool(e1["collision"]) or (e1["min_gap_m"] is not None and e1["min_gap_m"] <= 0.5)
        if not crash1:
            continue
        scen = rows1[ep][0]["scenario"]; kmh = rows1[ep][0]["ego_kmh_target"]
        d = det.get(ep, {}); warned = ep in sched
        e2 = r2.get(ep) if warned else None
        avoided = bool(e2) and not e2["collision"]
        pred = cp.predict(rows1[ep], sched[ep]["t_brake_s"], cal) if warned else {}
        x = {"episode": ep, "scenario": scen, "ego_kmh": kmh, "warned": warned, "t_warn_s": d.get("t_warn_s"), "gt_ttc_at_warn_s": d.get("gt_ttc_at_warn_s"),
             "avoided": avoided, "impact_speed_no_system_mps": e1["ego_speed_at_end_mps"],
             "impact_speed_system_mps": (e2["impact_speed_mps"] if e2 and e2["collision"] else (0.0 if avoided else e1["ego_speed_at_end_mps"])),
             "p2_min_gap_m": e2["min_gap_m"] if e2 else None, "pred_min_gap_m": pred.get("pred_min_gap_m"), "pred_collision": pred.get("pred_collision")}
        if x["p2_min_gap_m"] is not None and x["pred_min_gap_m"] is not None:
            x["pred_err_m"] = x["pred_min_gap_m"] - x["p2_min_gap_m"]
        eo = ro.get(ep)
        x["oracle_avoided"] = (not eo["collision"]) if eo else None
        per.append(x)
    groups = defaultdict(list)
    for x in per:
        groups[x["scenario"]].append(x)
        groups["REAR_le50" if x["scenario"] in REAR and x["ego_kmh"] <= 50 else "REAR_gt50" if x["scenario"] in REAR else "other"].append(x)
        groups["ALL"].append(x)
    summ = {}
    for g, xs in groups.items():
        k = sum(x["avoided"] for x in xs); n = len(xs)
        ko = [x["oracle_avoided"] for x in xs if x["oracle_avoided"] is not None]
        summ[g] = {"n": n, "warned": sum(x["warned"] for x in xs), "avoided": k, "avoid_rate": k / n if n else None, "ci95": wilson(k, n),
                   "mean_impact_speed_no_system_kmh": sum(x["impact_speed_no_system_mps"] for x in xs) / n * 3.6 if n else None,
                   "mean_impact_speed_system_kmh": sum(x["impact_speed_system_mps"] for x in xs) / n * 3.6 if n else None,
                   "oracle_avoid_rate": (sum(ko) / len(ko)) if ko else None}
    mism = [x["episode"] for x in per if x.get("pred_err_m") is not None and abs(x["pred_err_m"]) > 0.5]
    out = {"schema": "crash-score-v1", "brake": float(a.brake), "summary": summ, "pred_mismatch_gt_0.5m": mism, "per_episode": per}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for g in sorted(summ):
        s = summ[g]; print(g, s["n"], s["avoided"], None if s["avoid_rate"] is None else round(s["avoid_rate"], 3), [None if c is None else round(c, 2) for c in s["ci95"]],
                         round(s["mean_impact_speed_no_system_kmh"] or 0, 1), round(s["mean_impact_speed_system_kmh"] or 0, 1), s["oracle_avoid_rate"])
    print("pred mismatches", len(mism), "of", sum(1 for x in per if x.get("pred_err_m") is not None))


if __name__ == "__main__":
    main()
