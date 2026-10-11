"""Cache dense metric depth maps (float16 .npy) for KITTI Object frames.

Supports Depth Anything V2 (--method dav2, default; byte-identical to the previous script) and
Metric3D v2 (--method metric3d). Metric3D maps are resized to cache_wh with nearest-neighbour.

Usage: HF_HOME=<big disk> python scripts/cache_dense_depth.py [--method dav2|metric3d] [--splits holdout val test]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.io import new_run_dir, read_jsonl, run_path, update_runs, write_json


def _dav2(cfg, ids, image_dir, splits) -> Path:
    from geodepth.perception.dense_depth import DepthAnythingV2

    model = DepthAnythingV2(cfg["model_id"], cfg["input_wh"])
    w, h = cfg["input_wh"]
    run = new_run_dir(paths()["outputs"], "dense_dav2")
    for k, sid in enumerate(ids):
        d = model(cv2.imread(str(image_dir / f"{sid}.png"), cv2.IMREAD_COLOR))
        np.save(run / f"{sid}.npy", d.astype(np.float16))
        if k % 500 == 0:
            print(k, len(ids), flush=True)
    write_json(run / "meta.json", {"model_id": cfg["model_id"], "input_wh": [w, h], "splits": sorted(splits), "n_frames": len(ids)})
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "dense_cache", run)
    return run


def _metric3d(cfg, ids, image_dir, splits, rows) -> Path:
    from geodepth.perception.metric3d import Metric3D

    model = Metric3D(variant=cfg["variant"], input_hw=tuple(cfg["input_hw"]))
    cache_w, cache_h = cfg["cache_wh"]
    # first object row per sample_id supplies intrinsics
    wanted = set(ids)
    intr: dict[str, tuple[float, float, float, float]] = {}
    for r in rows:
        sid = r["sample_id"]
        if sid in wanted and sid not in intr:
            intr[sid] = (float(r["fx"]), float(r["fy"]), float(r["cx"]), float(r["cy"]))
    run = new_run_dir(paths()["outputs"], "dense_metric3d")
    for k, sid in enumerate(ids):
        fx, fy, cx, cy = intr[sid]
        d = model(cv2.imread(str(image_dir / f"{sid}.png"), cv2.IMREAD_COLOR), fx, fy, cx, cy)
        d = cv2.resize(d, (int(cache_w), int(cache_h)), interpolation=cv2.INTER_NEAREST)
        np.save(run / f"{sid}.npy", d.astype(np.float16))
        if k % 500 == 0:
            print(k, len(ids), flush=True)
    meta = {**cfg, **model.weights_info(), "n_frames": len(ids), "splits": sorted(splits)}
    write_json(run / "meta.json", meta)
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "dense_cache_metric3d", run)
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dav2", "metric3d"], default="dav2")
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--limit", type=int, default=None, help="first N sample ids (smoke runs)")
    args = ap.parse_args()
    if args.config is None:
        args.config = "configs/method/metric3d.yaml" if args.method == "metric3d" else "configs/method/dav2.yaml"
    cfg = load_yaml(PROJECT_ROOT / args.config)
    splits = set(args.splits or cfg["splits"])
    rows = read_jsonl(run_path("objects_run") / "objects.jsonl")
    ids = sorted({r["sample_id"] for r in rows if r["split_day"] in splits and r["eval_vehicle"]})
    if args.limit is not None:
        ids = ids[: args.limit]
    image_dir = Path(load_yaml(PROJECT_ROOT / "configs/data/kitti_object.yaml")["root"]) / "training" / "image_2"
    if args.method == "dav2":
        run = _dav2(cfg, ids, image_dir, splits)
    else:
        run = _metric3d(cfg, ids, image_dir, splits, rows)
    print(run)


if __name__ == "__main__":
    main()
