"""Cache Depth Anything V2 metric depth maps (model resolution, float16 .npy) for KITTI Object frames.

Mirrors the handoff runtime depth backend: RGB, resize to input_wh, ImageNet normalisation, fp16 on CUDA.
Usage: HF_HOME=<big disk> python scripts/cache_dense_depth.py [--splits holdout val test]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.perception.dense_depth import DepthAnythingV2
from geodepth.io import new_run_dir, read_jsonl, run_path, update_runs, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/method/dav2.yaml")
    ap.add_argument("--splits", nargs="*")
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    splits = set(args.splits or cfg["splits"])
    model = DepthAnythingV2(cfg["model_id"], cfg["input_wh"])
    w, h = cfg["input_wh"]
    rows = read_jsonl(run_path("objects_run") / "objects.jsonl")
    ids = sorted({r["sample_id"] for r in rows if r["split_day"] in splits and r["eval_vehicle"]})
    image_dir = Path(load_yaml(PROJECT_ROOT / "configs/data/kitti_object.yaml")["root"]) / "training" / "image_2"
    run = new_run_dir(paths()["outputs"], "dense_dav2")
    for k, sid in enumerate(ids):
        d = model(cv2.imread(str(image_dir / f"{sid}.png"), cv2.IMREAD_COLOR))
        np.save(run / f"{sid}.npy", d.astype(np.float16))
        if k % 500 == 0:
            print(k, len(ids), flush=True)
    write_json(run / "meta.json", {"model_id": cfg["model_id"], "input_wh": [w, h], "splits": sorted(splits), "n_frames": len(ids)})
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "dense_cache", run)
    print(run)


if __name__ == "__main__":
    main()
