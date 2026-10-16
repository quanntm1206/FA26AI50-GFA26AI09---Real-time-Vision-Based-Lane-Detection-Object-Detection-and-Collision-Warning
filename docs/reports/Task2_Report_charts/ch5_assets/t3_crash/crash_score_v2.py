"""crash_closed_loop_v1 scoring, amendment 2 (examiner review of 4.10): corrected definitions; v1 files are kept.
- crash in pass 1 = collision or GT gap <= 0.5 m (unchanged).
- AVOIDED in pass 2 = the ego actually braked (braked=True) AND no collision. An episode that reached the crash criterion before t_brake
  (pass 2 ended before braking) is a crash, not an avoidance (bug in v1).
- impact speed = RELATIVE speed (ego - hazard) at the first pass-1 row with gap <= 0.5 m (or the last row before the collision);
  with system: pass-2 impact_rel_speed_mps if collided, pass-1 value if not braked, 0 if avoided.
- sensitivity: 'avoided_valid_warning' excludes avoidances whose first warning was itself false by the FA definition
  (GT TTC at t_w >= 4 s or no hazard in path).
- oracle = braking 1.2 s after GT TTC = 2.4 s: a REFERENCE timing, not an upper bound.
"""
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


def base_rel_speed(rows):
    hit = next((r for r in rows if r.get("gt_gap_m") is not None and r["gt_gap_m"] <= 0.5), rows[-1])
    return max(0.0, hit["gt_speed_mps"] - (hit.get("lead_speed_mps") or 0.0))


def outcome(e2):
    if e2 is None or not e2.get("braked"):
        return "crash_before_brake"
    return "collision" if e2["collision"] else "avoided"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--p1", "--p2", "--sched", "--detail", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--oracle"); ap.add_argument("--oracle_sched")
    a = ap.parse_args()
    r1, r2 = rep(a.p1), rep(a.p2); ro = rep(a.oracle) if a.oracle else {}
    rows1 = cp._rows(a.p1); sched = json.load(open(a.sched)); det = json.load(open(a.detail))["episodes"]
    per = []
    for ep, e1 in r1.items():
        if not (bool(e1["collision"]) or (e1["min_gap_m"] is not None and e1["min_gap_m"] <= 0.5)):
            continue
        rows = rows1[ep]; scen = rows[0]["scenario"]; kmh = rows[0]["ego_kmh_target"]; d = det.get(ep, {})
        warned = ep in sched; e2 = r2.get(ep) if warned else None
        oc = outcome(e2) if warned else "no_warning"
        v0 = base_rel_speed(rows)
        vs = 0.0 if oc == "avoided" else (e2["impact_rel_speed_mps"] if oc == "collision" and e2.get("impact_rel_speed_mps") is not None else v0)
        g = d.get("gt_ttc_at_warn_s"); false_warn = warned and (g is None or g >= 4.0 or math.isinf(g))
        eo = ro.get(ep); oo = outcome(eo) if eo else None
        per.append({"episode": ep, "scenario": scen, "ego_kmh": kmh, "warned": warned, "t_warn_s": d.get("t_warn_s"), "gt_ttc_at_warn_s": g,
                    "outcome": oc, "avoided": oc == "avoided", "first_warning_false": false_warn, "avoided_valid_warning": oc == "avoided" and not false_warn,
                    "impact_rel_no_system_kmh": v0 * 3.6, "impact_rel_system_kmh": max(0.0, vs) * 3.6,
                    "oracle_outcome": oo, "oracle_avoided": (oo == "avoided") if oo else None})
    groups = defaultdict(list)
    for x in per:
        groups[x["scenario"]].append(x); groups["ALL"].append(x)
        if x["scenario"] in REAR:
            groups["REAR_le50" if x["ego_kmh"] <= 50 else "REAR_gt50"].append(x)
    summ = {}
    for gname, xs in groups.items():
        n = len(xs); k = sum(x["avoided"] for x in xs); kv = sum(x["avoided_valid_warning"] for x in xs)
        ko = [x["oracle_avoided"] for x in xs if x["oracle_avoided"] is not None]
        summ[gname] = {"n": n, "warned": sum(x["warned"] for x in xs), "crash_before_brake": sum(x["outcome"] == "crash_before_brake" for x in xs),
                       "avoided": k, "avoid_rate": k / n if n else None, "ci95": wilson(k, n),
                       "avoided_valid_warning": kv, "avoid_rate_valid_warning": kv / n if n else None, "ci95_valid_warning": wilson(kv, n),
                       "mean_rel_impact_no_system_kmh": sum(x["impact_rel_no_system_kmh"] for x in xs) / n if n else None,
                       "mean_rel_impact_system_kmh": sum(x["impact_rel_system_kmh"] for x in xs) / n if n else None,
                       "oracle_avoid_rate": sum(ko) / len(ko) if ko else None}
    out = {"schema": "crash-score-v2", "amendment": 2, "summary": summ, "per_episode": per}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for gname in sorted(summ):
        s = summ[gname]
        print(gname, s["n"], "avoid", s["avoided"], round(s["avoid_rate"] or 0, 3), [round(c, 2) for c in s["ci95"]], "valid", s["avoided_valid_warning"],
              "cbb", s["crash_before_brake"], "rel", round(s["mean_rel_impact_no_system_kmh"], 1), "->", round(s["mean_rel_impact_system_kmh"], 1), "oracle", s["oracle_avoid_rate"])


if __name__ == "__main__":
    main()
