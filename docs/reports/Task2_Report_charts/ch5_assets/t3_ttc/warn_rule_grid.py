"""warn_rule_protocol_v1.json: grid of warning rules (estimator x TTC threshold x debounce) re-applied to per-frame TTC from ttc_v2.episode().

  python warn_rule_grid.py --fcw-gt frames.jsonl --fcw-runs <dir> --fa v6_gt v6_runs --fa sg_gt sg_runs --out grid.json [--select]
  (--fa may repeat; safegap runs are filtered with --fa-glob '*_carla' and --fa-exclude _fps0 applied to every --fa dir)
"""
import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_ttc import find, jl  # noqa: E402
from ttc_v2 import episode  # noqa: E402

ESTS = ["E2_scale_theilsen_1s", "E4_kalman_logh_cv"]
THRS = [3.0, 3.5, 4.0]
DEBS = [2, 3]


def load_eps(gt_path, runs_dir, glob="*", exclude=None):
    gt = defaultdict(list)
    for r in jl(gt_path):
        gt[r["episode"]].append(r)
    runs = {}
    for d in sorted(Path(runs_dir).glob(glob)):
        if not d.is_dir() or (exclude and exclude in d.name):
            continue
        pr, pt = find(d, "track_range_risk"), find(d, "track_frames")
        if pr is None or pt is None:
            continue
        rr = jl(pr)
        if rr:
            ep = rr[0]["frame_id"].rsplit("_", 1)[0]
            if ep in gt:
                runs[ep] = (rr, pt)
    return [episode(sorted(gt[ep], key=lambda r: r["t_s"]), rr, jl(pt)) for ep, (rr, pt) in runs.items()]


def warns(e, est, thr, deb):
    s, out = 0, []
    for x in e:
        t = x["ttc"][est]
        s = s + 1 if (t is not None and t < thr) else 0
        out.append(s >= deb)
    return out


def score(fcw, fa, est, thr, deb):
    ttc_at = []
    for e in fcw:
        w = warns(e, est, thr, deb)
        i = next((j for j, x in enumerate(e) if x["gt_ttc"] < 3.0), None)
        if i is None:
            continue
        j = next((k for k in range(max(0, i - 30), len(e)) if w[k]), None)   # first warning from 3 s before the TTC<3 start
        ttc_at.append(e[j]["gt_ttc"] if j is not None else None)
    v = np.array([x if x is not None else -1.0 for x in ttc_at])
    fa_frames = 0; frames = 0
    for e in fa:
        w = warns(e, est, thr, deb)
        frames += len(e)
        fa_frames += sum(1 for x, ww in zip(e, w) if ww and (x["gt_ttc"] > 5 or not x["closing"]))
    return {"estimator": est, "threshold_s": thr, "debounce": deb, "events": len(v), "warned": int((v >= 0).sum()),
            "warned_ge_2.0s": int((v >= 2.0).sum()), "warned_ge_1.5s": int((v >= 1.5).sum()),
            "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None,
            "fa_frames_per_min": fa_frames / (frames * 0.1 / 60) if frames else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcw-gt", required=True); ap.add_argument("--fcw-runs", required=True)
    ap.add_argument("--fa", nargs=2, action="append", default=[]); ap.add_argument("--fa-glob", default="*"); ap.add_argument("--fa-exclude", default=None)
    ap.add_argument("--rule", default=None, help="score only this rule 'EST,THR,DEB' (test mode)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("exists")
    fcw = load_eps(a.fcw_gt, a.fcw_runs)
    fa = [e for g, r in a.fa for e in load_eps(g, r, a.fa_glob if "safegap" in r else "*", a.fa_exclude if "safegap" in r else None)]
    grid = [score(fcw, fa, e, t, d) for e, t, d in itertools.product(ESTS, THRS, DEBS)]
    ok = [g for g in grid if g["fa_frames_per_min"] is not None and g["fa_frames_per_min"] <= 0.2]
    best = max(ok, key=lambda g: (g["warned_ge_2.0s"], -g["fa_frames_per_min"], g["debounce"])) if ok else None
    doc = {"schema": "fcw-warning-rule-grid-v1", "fcw_events": len(fcw), "fa_episodes": len(fa), "grid": grid, "selected": best}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for g in grid:
        print(g)
    print("SELECTED", best)


if __name__ == "__main__":
    main()
