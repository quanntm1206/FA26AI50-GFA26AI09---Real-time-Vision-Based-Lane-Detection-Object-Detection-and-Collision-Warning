"""Review round 3 A9: fusion variants re-scored on the frame INTERSECTION (rows where every variant has a value), same rows as fusion_ablation.py.
  python fusion_intersection.py <kitti21_outputs dir> <out.json>  (env as run.sh)
"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import fusion_ablation as fa  # noqa: E402
from geodepth.data.kitti_tracking import match_frame, read_tracking_labels  # noqa: E402
from geodepth.eval.metrics import distance_metrics  # noqa: E402
from geodepth.eval.temporal import frame_index  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    raise SystemExit("exists")
labels = Path(os.environ["KITTI_TRACKING_ROOT"]) / "training" / "label_02"
rows = []
for d in sorted(root.glob("*_par_00??_kitti21")):
    tracks = {r["frame_id"]: r for r in fa.jl(fa.find(d, "track_frames"))}
    risk = defaultdict(dict)
    for r in fa.jl(fa.find(d, "track_range_risk")):
        risk[r["frame_id"]][r["track_id"]] = r
    seq = next(iter(tracks)).split("_")[0]
    gt = read_tracking_labels(labels / f"{seq}.txt")
    for fid, tr in tracks.items():
        idx = frame_index(fid)
        dets = [x for x in tr["detections"] if str(x["track_id"]) in risk.get(fid, {})]
        g = [o for o in gt.get(idx, []) if o["kitti_class"] in fa.KITTI_TO_BROAD and o["truncated"] <= 0 and o["occluded"] <= 2]
        for i, j in match_frame(dets, g, min_iou=0.5):
            r, o = risk[fid][str(dets[i]["track_id"])], g[j]
            if o["gt_nearest_m"] > 0:
                rows.append({"seq": int(seq), "gt": o["gt_nearest_m"], **fa.variants(r)})
names = ["runtime", "size_only", "ground_only", "size_ground_s2", "size_ground_s4", "size_gated"]
res = {"n_matched": len(rows), "variants": names, "splits": {}}
for sp, seqs in fa.SPLITS.items():
    rr = [r for r in rows if r["seq"] in seqs and all(r[k] is not None for k in names)]
    gt = np.array([r["gt"] for r in rr], float)
    res["splits"][sp] = {"n_intersection": len(rr), **{k: distance_metrics(np.array([r[k] for r in rr], float), gt)["abs_rel"] for k in names}}
out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
print(json.dumps(res["splits"], indent=1, default=float))
