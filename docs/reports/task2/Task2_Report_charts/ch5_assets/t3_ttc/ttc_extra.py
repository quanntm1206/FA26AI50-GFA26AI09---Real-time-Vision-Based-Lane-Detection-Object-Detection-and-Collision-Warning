"""Review R3 additions to the TTC/FCW evaluation (same data, same GT and association as score_ttc.py / scale_ttc.py; nothing re-tuned):
warnings issued, MAE on the INTERSECTION of frames where both runtime TTC and scale-TTC (W 0.5 s) are finite, event lead times,
episodes without any lead-vehicle risk row.

  python ttc_extra.py --gt frames.jsonl --runs <dir> --name v6 --out ttc_extra_v6.json [--glob '*'] [--exclude _fps0]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from scale_ttc import episode_records
from score_ttc import find, jl, per_episode


def events(e, thr=3.0):
    ev, i = [], 0
    while i < len(e):
        if e[i]["gt_ttc"] < thr:
            j = i
            while j + 1 < len(e) and e[j + 1]["gt_ttc"] < thr:
                j += 1
            ws = [x["t"] for x in e if x["warn"] and e[i]["t"] - 1.0 <= x["t"] <= e[j]["t"]]
            ev.append({"start": e[i]["t"], "end": e[j]["t"], "first_warn": ws[0] if ws else None,
                       "lead_s": (e[i]["t"] - ws[0]) if ws else None})
            i = j + 1
        else:
            i += 1
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True); ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--glob", default="*"); ap.add_argument("--exclude", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt = defaultdict(list)
    for r in jl(a.gt):
        gt[r["episode"]].append(r)
    runs, empty = {}, []
    for d in sorted(a.runs.glob(a.glob)):
        if not d.is_dir() or (a.exclude and a.exclude in d.name):
            continue
        pr, pt = find(d, "track_range_risk"), find(d, "track_frames")
        if pr is None or pt is None:
            continue
        rr = jl(pr)
        if not rr:
            empty.append(d.name)
            continue
        ep = rr[0]["frame_id"].rsplit("_", 1)[0]
        if ep in gt:
            runs[ep] = (rr, jl(pt))
    out = {"dataset": a.name, "episodes_scored": len(runs), "runs_without_any_risk_row": empty, "per_method": {}}
    inter_err = {"runtime": [], "scale_0.5s": []}
    for name in ("runtime", "scale_0.5s"):
        warns, evs, n_frames = 0, [], 0
        for ep, (rr, tr) in runs.items():
            g = sorted(gt[ep], key=lambda r: r["t_s"])
            e = per_episode(g, rr) if name == "runtime" else episode_records(g, rr, tr, 0.5)
            warns += sum(x["warn"] for x in e); n_frames += len(e); evs += events(e)
        leads = [v["lead_s"] for v in evs if v["lead_s"] is not None]
        out["per_method"][name] = {"frames": n_frames, "warning_frames_issued": warns, "events": len(evs),
                                   "events_with_warning": len(leads), "lead_times_s": leads,
                                   "events_warned_before_start": sum(1 for x in leads if x > 0)}
    for ep, (rr, tr) in runs.items():
        g = sorted(gt[ep], key=lambda r: r["t_s"])
        e1, e2 = per_episode(g, rr), episode_records(g, rr, tr, 0.5)
        for x, y in zip(e1, e2):
            assert x["t"] == y["t"]
            if x["gt_ttc"] <= 10 and x["pred_ttc"] is not None and y["pred_ttc"] is not None:
                inter_err["runtime"].append(abs(x["pred_ttc"] - x["gt_ttc"])); inter_err["scale_0.5s"].append(abs(y["pred_ttc"] - y["gt_ttc"]))
    out["mae_on_common_frames"] = {k: {"n": len(v), "mae_s": float(np.mean(v)) if v else None, "median_abs_s": float(np.median(v)) if v else None}
                                   for k, v in inter_err.items()}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_method"}, indent=1))
    print({k: {kk: vv for kk, vv in v.items() if kk != "lead_times_s"} for k, v in out["per_method"].items()})


if __name__ == "__main__":
    main()
