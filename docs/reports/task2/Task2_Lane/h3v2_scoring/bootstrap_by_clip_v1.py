"""Re-analysis of the H3 v2 confidence interval (professor review M2): the stage-2 bootstrap resampled FRAMES, but frames from the
same drive block / session are correlated. This resamples whole clusters (temporal block_id, and session) of the frozen
predictions_v1.jsonl — no model is run and nothing is re-scored; the point estimate must equal decision_h3v2_v1.json.
Also reports coverage over ALL 597 sampled frames (frames without ego geometry count as uncovered).

  python bootstrap_by_clip_v1.py   -> bootstrap_by_clip_v1.json (refuses to overwrite)
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
out = D / "bootstrap_by_clip_v1.json"
if out.exists():
    raise SystemExit("exists")
geo = {g["uid"]: g for g in map(json.loads, (D / "geometry_v1.jsonl").read_text(encoding="utf-8").splitlines())}
recs = [json.loads(l) for l in (D / "predictions_v1.jsonl").read_text(encoding="utf-8").splitlines()]
dec = json.loads((D / "decision_h3v2_v1.json").read_text(encoding="utf-8"))
M = "C16b"


def acc(rs):
    rs = [r for r in rs if r["gt"]]
    cov = [r for r in rs if r["pred"][M] is not None]
    return sum(r["pred"][M] == r["gt"] for r in cov) / len(cov) if cov else np.nan


point = acc(recs)
assert abs(point - dec["results"][M]["all"]["type_accuracy"]) < 1e-12, "point estimate differs from the frozen decision"


def session(uid):
    return geo[uid]["frame_file"].split("/")[0]


res = {}
for name, key in (("frame (stage-2 original)", lambda u: u), ("temporal block", lambda u: geo[u]["block_id"]), ("session/clip", session)):
    cl = defaultdict(list)
    for r in recs:
        if r["gt"]:
            cl[key(r["uid"])].append(r)
    ids = sorted(cl)
    rng = np.random.default_rng(17)
    bs = np.array([acc([r for i in rng.choice(len(ids), len(ids)) for r in cl[ids[i]]]) for _ in range(10000)])
    res[name] = {"n_clusters": len(ids), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                 "p_acc_ge_0.95": float(np.nanmean(bs >= 0.95))}
n_all = len(geo)
n_ego = sum(1 for g in geo.values() if g["ego"])
units_all = 2 * n_all
covered = sum(1 for r in recs if r["gt"] and r["pred"][M] is not None)
doc = {"schema": "h3v2-bootstrap-by-cluster-v1", "metric": "C16b type_accuracy on human-labelled ego boundaries", "point": point,
       "bootstrap_10000_seed17": res,
       "coverage": {"frames_sampled": n_all, "frames_with_ego_geometry": n_ego, "frame_coverage": n_ego / n_all,
                    "boundaries_with_typed_prediction_over_all_sampled": covered / units_all,
                    "note": "2 ego boundaries per sampled frame as denominator; frames without CLRNet ego geometry count as not covered"},
       "inputs_sha256": {f: hashlib.sha256((D / f).read_bytes()).hexdigest() for f in ("predictions_v1.jsonl", "geometry_v1.jsonl", "decision_h3v2_v1.json")}}
out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
print(json.dumps(doc, indent=1))
