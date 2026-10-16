"""Scale-expansion TTC on existing predicted tracks (scale_ttc_protocol_v1.json).

  python scale_ttc.py --gt frames.jsonl --runs <dir> --name v6 --windows 0.5 1.0 1.5 --out scale_ttc_v6.json [--glob '*'] [--exclude _fps0]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from score_ttc import CLOSE_MIN, WARM_S, find, gt_ttc, jl, lead, summarise

HZ, THR, DEBOUNCE = 10.0, 3.0, 3


def episode_records(gt_rows, risk_rows, track_rows, W):
    risk = defaultdict(list)
    for r in risk_rows:
        risk[r["frame_id"]].append(r)
    boxes = {}
    for t in track_rows:
        boxes[t["frame_id"]] = {str(d.get("track_id")): d["bbox_xyxy_px"] for d in t.get("detections", []) if d.get("track_id") is not None}
    hist = defaultdict(list)  # track id -> [(t, ln h)]
    out, streak = [], 0
    need = max(4, int(math.ceil(0.6 * W * HZ)))
    for g in gt_rows:
        fid = g["frame_id"]; t = int(fid.rsplit("_", 1)[1]) / HZ
        for tid, b in boxes.get(fid, {}).items():
            h = b[3] - b[1]
            if h > 2:
                hist[tid].append((t, math.log(h)))
        ld = lead(risk.get(fid, []))
        ttc = None
        if ld is not None:
            pts = [p for p in hist.get(str(ld["track_id"]), []) if t - W - 1e-6 <= p[0] <= t]
            if len(pts) >= need:
                x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
                b = np.polyfit(x, y, 1)[0]
                ttc = 1.0 / b if b > 1e-6 else math.inf
        streak = streak + 1 if (ttc is not None and ttc < THR) else 0
        if g["t_s"] < WARM_S:
            continue
        out.append({"t": g["t_s"], "gap": g["gt_gap_m"], "gt_ttc": gt_ttc(g), "closing": g["gt_speed_mps"] - g["lead_speed_mps"] > CLOSE_MIN,
                    "pred_ttc": ttc if (ttc is not None and math.isfinite(ttc)) else None, "warn": streak >= DEBOUNCE, "has_pred": ld is not None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--windows", type=float, nargs="+", required=True)
    ap.add_argument("--glob", default="*")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("exists")
    gt = defaultdict(list)
    for r in jl(a.gt):
        gt[r["episode"]].append(r)
    runs = {}
    for d in sorted(a.runs.glob(a.glob)):
        if not d.is_dir() or (a.exclude and a.exclude in d.name):
            continue
        pr, pt = find(d, "track_range_risk"), find(d, "track_frames")
        if pr is None or pt is None:
            continue
        rr = jl(pr)
        if not rr:
            continue
        ep = rr[0]["frame_id"].rsplit("_", 1)[0]
        if ep in gt:
            runs[ep] = (d.name, rr, jl(pt))
    res = {}
    for W in a.windows:
        eps = {ep: episode_records(sorted(gt[ep], key=lambda r: r["t_s"]), rr, tr, W) for ep, (_, rr, tr) in runs.items()}
        s = summarise(list(eps.values()), (3.0, 2.0))
        rng = np.random.default_rng(17); keys = sorted(eps); bt = defaultdict(list)
        for _ in range(2000):
            b = summarise([eps[keys[i]] for i in rng.integers(0, len(keys), len(keys))], (3.0,))
            bt["ttc_mae_s"].append(b["ttc"]["mae_s"]); bt["event_recall_3s"].append(b["warn_ttc_lt_3.0s"]["event_recall"])
            bt["recall_3s"].append(b["warn_ttc_lt_3.0s"]["recall"]); bt["precision_3s"].append(b["warn_ttc_lt_3.0s"]["precision"])
        s["ci95_by_episode"] = {k: [float(np.nanpercentile(np.array(v, float), 2.5)), float(np.nanpercentile(np.array(v, float), 97.5))] for k, v in bt.items()}
        res[str(W)] = s
        print(W, json.dumps({k: s[k] for k in ("ttc", "warn_ttc_lt_3.0s", "false_alarm_frames_per_min")})[:900], flush=True)
    doc = {"schema": "ttc-scale-expansion-eval-v1", "dataset": a.name, "episodes": len(runs), "runs": {k: v[0] for k, v in runs.items()},
           "results_by_window_s": res}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
