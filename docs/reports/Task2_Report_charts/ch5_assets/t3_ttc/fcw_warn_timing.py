"""FCW timing on capture_fcw_v1: exact GT TTC at the first warning of each event (no constant-closing-speed approximation), per estimator,
using ttc_v2.episode() (same association / estimators / warning rule). Read-only; no selection here (E2 was fixed on v6)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_ttc import find, jl  # noqa: E402
from ttc_v2 import EST, THR, episode  # noqa: E402

gt_path, runs_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
gt = defaultdict(list)
for r in jl(gt_path):
    gt[r["episode"]].append(r)
scen = {r["episode"]: r.get("scenario") for v in gt.values() for r in v[:1]}
runs = {}
for d in sorted(runs_dir.glob("*")):
    pr, pt = find(d, "track_range_risk"), find(d, "track_frames")
    if pr is None or pt is None:
        continue
    rr = jl(pr)
    if rr:
        runs[rr[0]["frame_id"].rsplit("_", 1)[0]] = (rr, pt)
res = {k: {"per_event": []} for k in EST}
for ep, (rr, pt) in runs.items():
    e = episode(sorted(gt[ep], key=lambda r: r["t_s"]), rr, jl(pt))
    i = next((j for j, x in enumerate(e) if x["gt_ttc"] < THR), None)
    if i is None:
        continue
    for k in EST:
        w = next((x for x in e[max(0, i - 10):] if x["warn"][k]), None)  # first warning from 1 s before the event start
        res[k]["per_event"].append({"episode": ep, "scenario": scen.get(ep), "gt_ttc_at_first_warning": None if w is None else w["gt_ttc"]})
for k in EST:
    v = np.array([x["gt_ttc_at_first_warning"] if x["gt_ttc_at_first_warning"] is not None else -1.0 for x in res[k]["per_event"]])
    res[k]["summary"] = {"events": len(v), "warned": int((v >= 0).sum()), "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None,
                         **{f"warned_at_gt_ttc_ge_{t}s": int((v >= t).sum()) for t in (2.5, 2.0, 1.5, 1.0)},
                         "by_scenario_median": {s: float(np.median([x["gt_ttc_at_first_warning"] for x in res[k]["per_event"] if x["scenario"] == s and x["gt_ttc_at_first_warning"] is not None] or [np.nan]))
                                                for s in sorted({x["scenario"] for x in res[k]["per_event"]})}}
    print(k, res[k]["summary"])
out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
