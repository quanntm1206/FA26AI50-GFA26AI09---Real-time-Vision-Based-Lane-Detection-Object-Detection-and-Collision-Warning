"""protocol_v1.json: per-cue range accuracy and fusion variants on KITTI tracking, from existing runtime outputs (read-only).

  python fusion_ablation.py <kitti21_outputs dir> <out.json>   (needs PYTHONPATH with Khang geodepth/src and repo src; KITTI_TRACKING_ROOT set)
"""
import gzip
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from geodepth.data.kitti_tracking import match_frame, read_tracking_labels
from geodepth.eval.metrics import distance_metrics
from geodepth.eval.temporal import frame_index

KITTI_TO_BROAD = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "person", "Cyclist": "bicycle", "Tram": "bus"}
CUE = {"size": "size", "ground_contact": "ground_contact", "box_core_median": "box_core_median"}
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 1e9)]
SPLITS = {"select": range(0, 11), "confirm": range(11, 18), "report": range(18, 21)}


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(d, stem):
    for s in (".jsonl.gz", ".jsonl"):
        p = d / "runtime" / "parallel" / (stem + s)
        if p.exists():
            return p
    raise FileNotFoundError(d / stem)


def cue(r, k):
    c = r["cues"].get(k) or {}
    v, s = c.get("value_m"), c.get("sigma_m")
    return (v, s) if (v is not None and s is not None and v > 0 and s > 0) else (None, None)


def iv(cues, k3=3.0):
    cues = [(v, s) for v, s in cues if v is not None]
    if not cues:
        return None
    for i, (a, sa) in enumerate(cues):
        for b, sb in cues[i + 1:]:
            if abs(a - b) > k3 * math.hypot(sa, sb):
                return None
    w = sum(1 / s ** 2 for _, s in cues)
    return sum(v / s ** 2 for v, s in cues) / w


def variants(r):
    size, ground = cue(r, "size"), cue(r, "ground_contact")
    used = [cue(r, CUE[c]) for c in (r["fused"].get("valid_cues") or []) if c in CUE]
    g2 = (ground[0], ground[1] * 2) if ground[0] is not None else ground
    g4 = (ground[0], ground[1] * 4) if ground[0] is not None else ground
    gated = size[0]
    if size[0] is not None and ground[0] is not None and abs(ground[0] - size[0]) <= 0.2 * size[0]:
        gated = iv([size, ground]) or size[0]
    return {"runtime": r["fused"]["range_longitudinal_m"], "refit_runtime": iv(used) if used else None,
            "size_only": size[0], "ground_only": ground[0], "size_ground_s2": iv([size, g2]), "size_ground_s4": iv([size, g4]),
            "size_gated": gated}


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    labels = Path(os.environ["KITTI_TRACKING_ROOT"]) / "training" / "label_02"
    rows = []
    for d in sorted(root.glob("*_par_00??_kitti21")):
        tracks = {r["frame_id"]: r for r in jl(find(d, "track_frames"))}
        risk = defaultdict(dict)
        for r in jl(find(d, "track_range_risk")):
            risk[r["frame_id"]][r["track_id"]] = r
        seq = next(iter(tracks)).split("_")[0]
        gt = read_tracking_labels(labels / f"{seq}.txt")
        for fid, tr in tracks.items():
            idx = frame_index(fid)
            dets = [x for x in tr["detections"] if str(x["track_id"]) in risk.get(fid, {})]
            g = [o for o in gt.get(idx, []) if o["kitti_class"] in KITTI_TO_BROAD and o["truncated"] <= 0 and o["occluded"] <= 2]
            for i, j in match_frame(dets, g, min_iou=0.5):
                r, o = risk[fid][str(dets[i]["track_id"])], g[j]
                if o["gt_nearest_m"] > 0:
                    rows.append({"seq": int(seq), "gt": o["gt_nearest_m"], **variants(r)})
    names = list(variants({"cues": {}, "fused": {"range_longitudinal_m": None}}).keys())
    res = {"n_matched": len(rows), "splits": {}}
    for sp, seqs in SPLITS.items():
        rr = [r for r in rows if r["seq"] in seqs]
        gt = np.array([r["gt"] for r in rr], float)
        res["splits"][sp] = {"n": len(rr)}
        for k in names:
            pr = np.array([np.nan if r[k] is None else r[k] for r in rr], float)
            m = distance_metrics(pr, gt)
            m["bands_abs_rel"] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": distance_metrics(pr[(gt >= lo) & (gt < hi)], gt[(gt >= lo) & (gt < hi)])["abs_rel"]
                                  for lo, hi in BANDS if ((gt >= lo) & (gt < hi)).any()}
            res["splits"][sp][k] = m
    # sanity: refit reproduces runtime
    a = np.array([np.nan if r["runtime"] is None else r["runtime"] for r in rows], float)
    b = np.array([np.nan if r["refit_runtime"] is None else r["refit_runtime"] for r in rows], float)
    both = np.isfinite(a) & np.isfinite(b)
    res["refit_check"] = {"n_both": int(both.sum()), "max_abs_diff_m": float(np.nanmax(np.abs(a[both] - b[both]))) if both.any() else None,
                          "runtime_only": int((np.isfinite(a) & ~np.isfinite(b)).sum()), "refit_only": int((~np.isfinite(a) & np.isfinite(b)).sum())}
    sel = res["splits"]["select"]; cov0 = sel["size_only"]["coverage"]
    cands = [k for k in names if k not in ("runtime", "refit_runtime") and sel[k]["coverage"] >= cov0 - 0.02]
    best = min(cands, key=lambda k: sel[k]["abs_rel"])
    conf = res["splits"]["confirm"]
    res["selection"] = {"best_on_select": best, "confirmed": best == "size_only" or conf[best]["abs_rel"] < conf["size_only"]["abs_rel"]}
    out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    for sp in SPLITS:
        print(sp, res["splits"][sp]["n"], {k: (round(res["splits"][sp][k]["abs_rel"], 4), round(res["splits"][sp][k]["coverage"], 3)) for k in names})
    print("refit", res["refit_check"], "selection", res["selection"])


if __name__ == "__main__":
    main()
