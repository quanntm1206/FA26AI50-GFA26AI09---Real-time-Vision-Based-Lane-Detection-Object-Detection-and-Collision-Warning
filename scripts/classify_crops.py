"""Run the vehicle-type heads on every KITTI object crop (GT boxes) and store full probability vectors.

Usage: python scripts/classify_crops.py --config configs/data/kitti_object.yaml
"""
from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.io import new_run_dir, read_jsonl, run_path, update_runs, write_json, write_jsonl
from geodepth.perception.vehicle_type import VehicleTypeClassifier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/kitti_object.yaml")
    ap.add_argument("--min-box-height", type=float, default=48.0)
    ap.add_argument("--device", default=os.environ.get("GEODEPTH_DEVICE", "cuda:0"))
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    models = paths()["handoff_models"]
    clf = VehicleTypeClassifier({"car": models / "yolo11s-cls-car_best.pt", "truck": models / "yolo11s-cls-truck_best.pt"},
                                device=args.device, min_box_height_px=args.min_box_height)
    rows = read_jsonl(run_path("objects_run") / "objects.jsonl")
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["sample_id"]].append(r)
    image_dir = Path(cfg["root"]) / "training" / "image_2"
    out = []
    for k, (sid, objs) in enumerate(sorted(by_frame.items())):
        heads = [cfg["head_for_class"].get(o["kitti_class"]) for o in objs]
        if not any(heads):
            out += [{"object_id": o["object_id"], "head": None, "probs": None} for o in objs]
            continue
        img = cv2.imread(str(image_dir / f"{sid}.png"), cv2.IMREAD_COLOR)
        probs = clf.classify(img, [o["bbox_xyxy"] for o in objs], heads)
        out += [{"object_id": o["object_id"], "head": h, "probs": p} for o, h, p in zip(objs, heads, probs)]
        if k % 1000 == 0:
            print(k, len(by_frame), flush=True)
    run = new_run_dir(paths()["outputs"], f"type_probs_min{int(args.min_box_height)}")
    write_jsonl(run / "type_probs.jsonl", out)
    obj = {r["object_id"]: r for r in rows}
    summ = Counter()
    for t in out:
        o = obj[t["object_id"]]
        if t["head"]:
            lab = max(t["probs"], key=t["probs"].get) if t["probs"] else "null"
            summ[f"{o['split_day']}|{o['kitti_class']}|{lab}"] += 1
    write_json(run / "summary.json", dict(sorted(summ.items())))
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", f"type_probs_min{int(args.min_box_height)}_run", run)
    print(run)


if __name__ == "__main__":
    main()
