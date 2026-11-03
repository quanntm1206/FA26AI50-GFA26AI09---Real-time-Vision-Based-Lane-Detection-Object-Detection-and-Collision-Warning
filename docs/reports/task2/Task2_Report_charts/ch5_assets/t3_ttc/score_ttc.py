"""Score runtime TTC + warnings against CARLA ground truth (protocol_v1.json). Read-only on predictions.

  python score_ttc.py --gt frames.jsonl --runs <dir with run folders> --name v6 --out ttc_fcw_v6.json [--glob '*'] [--exclude _fps0]
"""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

WARM_S, CLOSE_MIN, TTC_MAX, BANDS = 2.0, 0.3, 10.0, ((0, 10), (10, 20), (20, 30), (30, 50))


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(run, stem):
    for suf in (".jsonl.gz", ".jsonl"):
        for p in (run / f"{stem}{suf}", run / "runtime" / "parallel" / f"{stem}{suf}"):
            if p.exists():
                return p
    return None


def gt_ttc(r):
    v = r["gt_speed_mps"] - r["lead_speed_mps"]
    return r["gt_gap_m"] / v if v > CLOSE_MIN else math.inf


def lead(rows):
    c = [r for r in rows if ((r.get("lane_relation") or {}).get("relation") == "SAME_LANE" or (r.get("risk") or {}).get("in_ego_path"))
         and (r.get("fused") or {}).get("range_longitudinal_m") is not None]
    return min(c, key=lambda r: r["fused"]["range_longitudinal_m"]) if c else None


def per_episode(gt_rows, pred_rows):
    by = defaultdict(list)
    for r in pred_rows:
        by[r["frame_id"]].append(r)
    out = []
    for g in gt_rows:
        if g["t_s"] < WARM_S:
            continue
        rows = by.get(g["frame_id"], [])
        ld = lead(rows)
        pt = (ld or {}).get("ttc", {}).get("ttc_seconds") if ld else None
        out.append({"t": g["t_s"], "gap": g["gt_gap_m"], "gt_ttc": gt_ttc(g), "closing": g["gt_speed_mps"] - g["lead_speed_mps"] > CLOSE_MIN,
                    "pred_ttc": pt if (pt is not None and math.isfinite(pt)) else None,
                    "warn": any((r.get("risk") or {}).get("level") == "warning" for r in rows), "has_pred": bool(rows)})
    return out


def summarise(eps, thr):
    f = [x for e in eps for x in e]
    s = {}
    tt = [x for x in f if x["gt_ttc"] <= TTC_MAX]
    cov = [x for x in tt if x["pred_ttc"] is not None]
    err = [abs(x["pred_ttc"] - x["gt_ttc"]) for x in cov]
    s["ttc"] = {"n_gt_le_10s": len(tt), "coverage": len(cov) / len(tt) if tt else None,
                "mae_s": float(np.mean(err)) if err else None, "median_abs_s": float(np.median(err)) if err else None,
                "bands": {f"{lo}-{hi}m": (lambda e: {"n": len(e), "mae_s": float(np.mean(e)) if e else None})(
                    [abs(x["pred_ttc"] - x["gt_ttc"]) for x in cov if lo <= x["gap"] < hi]) for lo, hi in BANDS}}
    for t in thr:
        pos = [x["gt_ttc"] < t for x in f]; w = [x["warn"] for x in f]
        tp = sum(p and q for p, q in zip(pos, w)); fp = sum((not p) and q for p, q in zip(pos, w)); fn = sum(p and not q for p, q in zip(pos, w))
        ev_n = ev_hit = 0; leads = []
        for e in eps:
            i = 0
            while i < len(e):
                if e[i]["gt_ttc"] < t:
                    j = i
                    while j + 1 < len(e) and e[j + 1]["gt_ttc"] < t:
                        j += 1
                    ev_n += 1
                    ws = [x["t"] for x in e if x["warn"] and e[i]["t"] - 1.0 <= x["t"] <= e[j]["t"]]
                    if ws:
                        ev_hit += 1; leads.append(e[i]["t"] - ws[0])
                    i = j + 1
                else:
                    i += 1
        s[f"warn_ttc_lt_{t}s"] = {"frames_gt_pos": sum(pos), "tp": tp, "fp": fp, "fn": fn,
                                  "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
                                  "events": ev_n, "events_detected": ev_hit, "event_recall": ev_hit / ev_n if ev_n else None,
                                  "lead_time_s_median": float(np.median(leads)) if leads else None}
    minutes = len(f) * 0.1 / 60
    fa = sum(1 for x in f if x["warn"] and (x["gt_ttc"] > 5 or not x["closing"]))
    s["false_alarm_frames_per_min"] = fa / minutes if minutes else None
    s["frames"] = len(f); s["frames_with_any_prediction"] = sum(x["has_pred"] for x in f)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--glob", default="*")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt = defaultdict(list)
    for r in jl(a.gt):
        gt[r["episode"]].append(r)
    runs = {}
    for d in sorted(a.runs.glob(a.glob)):
        if not d.is_dir() or (a.exclude and a.exclude in d.name):
            continue
        p = find(d, "track_range_risk")
        if p is None:
            continue
        rows = jl(p)
        if not rows:
            continue
        ep = rows[0]["frame_id"].rsplit("_", 1)[0]
        if ep in gt:
            runs[ep] = (d.name, rows)  # sorted by name = by timestamp prefix -> latest run per episode wins
    eps = {ep: per_episode(sorted(gt[ep], key=lambda r: r["t_s"]), rows) for ep, (_, rows) in runs.items()}
    thr = (3.0, 2.0)
    res = summarise(list(eps.values()), thr)
    rng = np.random.default_rng(17); keys = sorted(eps); boots = defaultdict(list)
    for _ in range(2000):
        s = summarise([eps[keys[i]] for i in rng.integers(0, len(keys), len(keys))], thr)
        boots["ttc_mae_s"].append(s["ttc"]["mae_s"]); boots["recall_3s"].append(s["warn_ttc_lt_3.0s"]["recall"])
        boots["precision_3s"].append(s["warn_ttc_lt_3.0s"]["precision"])
    ci = {k: [float(np.nanpercentile(np.array(v, float), 2.5)), float(np.nanpercentile(np.array(v, float), 97.5))] for k, v in boots.items()}
    doc = {"schema": "ttc-fcw-carla-eval-v1", "dataset": a.name, "episodes": len(eps), "runs": {k: v[0] for k, v in runs.items()},
           "results": res, "ci95_by_episode": ci}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"episodes": len(eps), **{k: res[k] for k in ("ttc", "warn_ttc_lt_3.0s", "false_alarm_frames_per_min")}, "ci": ci}, indent=1))


if __name__ == "__main__":
    main()
