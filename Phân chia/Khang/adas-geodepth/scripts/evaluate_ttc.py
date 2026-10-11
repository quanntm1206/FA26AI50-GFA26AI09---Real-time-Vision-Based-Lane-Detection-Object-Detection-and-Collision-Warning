"""Evaluate runtime outputs (track_range_risk.jsonl) against KITTI Tracking GT: range by class, TTC, warnings.

Usage: python scripts/evaluate_ttc.py --runs outputs/<run1> outputs/<run2> ... --name submission
Range GT = nearest bottom corner of the GT 3D box (same as the object study). Matching: IoU >= 0.5 per frame.
GT subset: not truncated, occluded <= 2 (as the object study). Warning GT proxy (no lane GT in KITTI): in_ego_path = |GT lateral of nearest corner| <= 1.5 m.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from adas_baselines.depth.ttc import classify_warning

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.kitti_tracking import match_frame, read_tracking_labels
from geodepth.eval.metrics import binned_metrics, distance_metrics
from geodepth.eval.temporal import frame_index, gt_ttc
from geodepth.io import new_run_dir, read_jsonl, write_json

KITTI_TO_BROAD = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "person", "Cyclist": "bicycle", "Tram": "bus"}
EGO_HALF_WIDTH_M = 1.5
MAX_TTC_S = 10.0
MAX_TRUNCATION_FLAG = 0  # label_02 truncation is an integer flag (0 = not truncated); same spirit as the object subset
MAX_OCCLUSION = 2
BINS = [0, 10, 20, 30, 50, float("inf")]


def evaluate_run(run: Path, labels_dir: Path) -> list[dict]:
    rt = run / "runtime" / "parallel"
    tracks = {r["frame_id"]: r for r in read_jsonl(rt / "track_frames.jsonl")}
    risk = defaultdict(dict)
    for r in read_jsonl(rt / "track_range_risk.jsonl"):
        risk[r["frame_id"]][r["track_id"]] = r
    seq = next(iter(tracks)).split("_")[0]
    gt = read_tracking_labels(labels_dir / f"{seq}.txt")
    gt_ranges = defaultdict(dict)
    for i, objs in gt.items():
        for o in objs:
            gt_ranges[o["track_id"]][i] = o["gt_nearest_m"]
    out = []
    for fid, tr in tracks.items():
        idx = frame_index(fid)
        dets = [d for d in tr["detections"] if str(d["track_id"]) in risk.get(fid, {})]
        g = [o for o in gt.get(idx, []) if o["kitti_class"] in KITTI_TO_BROAD
             and o["truncated"] <= MAX_TRUNCATION_FLAG and o["occluded"] <= MAX_OCCLUSION]
        for i, j in match_frame(dets, g, min_iou=0.5):
            r, o = risk[fid][str(dets[i]["track_id"])], g[j]
            gtt = gt_ttc(gt_ranges[o["track_id"]], idx)
            in_path = abs(o["gt_lateral_m"]) <= EGO_HALF_WIDTH_M
            gt_level = classify_warning(distance_m=o["gt_nearest_m"], ttc_seconds=gtt, in_ego_path=in_path) if o["gt_nearest_m"] > 0 else "safe"
            out.append({"seq": seq, "frame": idx, "kitti_class": o["kitti_class"], "gt_m": o["gt_nearest_m"],
                        "fused_m": r["fused"]["range_longitudinal_m"], "temporal_m": r["temporal"]["range_m"],
                        "size_m": r["cues"]["size"]["value_m"], "ground_m": r["cues"]["ground_contact"]["value_m"],
                        "core_m": r["cues"]["box_core_median"]["value_m"], "gt_ttc": gtt, "ttc": r["ttc"]["ttc_seconds"],
                        "gt_level": gt_level, "level": r["risk"]["level"], "relation": r["lane_relation"]["relation"]})
    return out


def summarise(rows: list[dict]) -> dict:
    nan = float("nan")
    arr = lambda k, rr: np.array([nan if r[k] is None else r[k] for r in rr], float)  # noqa: E731
    res = {"n_matched": len(rows), "range": {}, "range_by_class": {}, "range_bins_temporal": {}}
    gt = arr("gt_m", rows)
    ok = gt > 0
    for k in ("size_m", "ground_m", "core_m", "fused_m", "temporal_m"):
        res["range"][k] = distance_metrics(arr(k, rows)[ok], gt[ok])
    res["range_bins_temporal"] = binned_metrics(arr("temporal_m", rows)[ok], gt[ok], BINS)
    for c in sorted({r["kitti_class"] for r in rows}):
        rr = [r for r in rows if r["kitti_class"] == c and r["gt_m"] > 0]
        res["range_by_class"][c] = {k: distance_metrics(arr(k, rr), arr("gt_m", rr)) for k in ("fused_m", "temporal_m")}
    pairs = [(r["ttc"], r["gt_ttc"]) for r in rows if r["ttc"] is not None and r["gt_ttc"] is not None and r["gt_ttc"] <= MAX_TTC_S]
    res["ttc"] = {"n_pairs": len(pairs), "mae_s": float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None,
                  "max_gt_ttc_s": MAX_TTC_S}
    tp = sum(r["level"] == "warning" and r["gt_level"] == "warning" for r in rows)
    fp = sum(r["level"] == "warning" and r["gt_level"] != "warning" for r in rows)
    fn = sum(r["level"] != "warning" and r["gt_level"] == "warning" for r in rows)
    res["warning"] = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
                      "recall": tp / (tp + fn) if tp + fn else None, "gt_proxy": f"|lateral| <= {EGO_HALF_WIDTH_M} m"}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", default="tracking")
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_tracking.yaml")
    labels = Path(cfg["root"]) / "training" / "label_02"
    rows = [r for run in args.runs for r in evaluate_run(Path(run), labels)]
    res = {"runs": [Path(r).name for r in args.runs], **summarise(rows)}
    out = new_run_dir(paths()["outputs"], f"ttc_eval_{args.name}")
    write_json(out / "ttc_eval.json", res)
    print(out)
    print(json.dumps({k: res[k] for k in ("n_matched", "ttc", "warning")}, indent=1))
    for k, v in res["range"].items():
        print(f"{k:11s} n={v['n']:5d} cov={v['coverage']:.2f} AbsRel={v['abs_rel']:.4f} MAE={v['mae']:.3f}")
    for c, v in res["range_by_class"].items():
        print(f"{c:11s} temporal MAE={v['temporal_m']['mae']:.3f} AbsRel={v['temporal_m']['abs_rel']:.4f} n={v['temporal_m']['n']}")


if __name__ == "__main__":
    main()
