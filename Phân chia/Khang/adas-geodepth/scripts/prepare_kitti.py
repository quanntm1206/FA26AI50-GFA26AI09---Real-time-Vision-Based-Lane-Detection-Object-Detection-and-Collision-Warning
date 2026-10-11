"""Build the KITTI Object table: one row per labelled object + GT nearest range + day/paper splits.

Usage: python scripts/prepare_kitti.py --config configs/data/kitti_object.yaml
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.kitti_object import build_object_table
from geodepth.data.splits import day_split, paper_split_with_holdout, read_id_list
from geodepth.eval.bins import bin_of
from geodepth.io import new_run_dir, update_runs, write_json, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/kitti_object.yaml")
    ap.add_argument("--image-size-mode", default="read", choices=["read", "calib_group"])
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    rows = build_object_table(Path(cfg["root"]), cfg, image_size_mode=args.image_size_mode)

    sp = day_split(rows, **cfg["split_day"])
    pcfg = cfg["split_paper"]
    train_list, val_list = Path(pcfg["train_list"]), Path(pcfg["val_list"])
    pm = (paper_split_with_holdout(read_id_list(train_list), read_id_list(val_list),
                                   seed=pcfg["seed"], holdout_fraction=pcfg["holdout_fraction"])
          if train_list.exists() and val_list.exists() else None)
    for r in rows:
        r["split_day"], r["day_group"] = sp[r["sample_id"]]
        r["split_paper"] = pm.get(r["sample_id"], "unused") if pm is not None else "unavailable"
        r["broad_class"] = cfg["broad_class"].get(r["kitti_class"])

    # leak check: a calibration (recording day) never spans train/holdout and val/test
    side: dict[str, set[str]] = {}
    for r in rows:
        side.setdefault(r["calib_key"], set()).add("fit" if r["split_day"] in ("train", "holdout") else r["split_day"])
    leaks = [k for k, v in side.items() if len(v) > 1]
    if leaks:
        raise RuntimeError(f"day split leaks {len(leaks)} calibration groups")

    run = new_run_dir(paths()["outputs"], "objects")
    write_jsonl(run / "objects.jsonl", rows)
    ev = [r for r in rows if r["eval_vehicle"]]
    summary = {
        "n_objects": len(rows), "n_frames": len({r["sample_id"] for r in rows}),
        "groups": dict(Counter(f"{r['day_group']}:{r['split_day']}" for r in {r["sample_id"]: r for r in rows}.values())),
        "eval_vehicle_by_split": dict(Counter(r["split_day"] for r in ev)),
        "eval_vehicle_by_split_bin": dict(Counter(f"{r['split_day']}|{bin_of(r['gt_nearest_m'], cfg['bins_m'])}" for r in ev)),
        "eval_vehicle_by_class": dict(Counter(r["kitti_class"] for r in ev)),
        "paper_split": dict(Counter(r["split_paper"] for r in {r["sample_id"]: r for r in rows}.values())),
        "paper_car_eval_by_split": dict(Counter(r["split_paper"] for r in ev if r["kitti_class"] == "Car")),
    }
    write_json(run / "summary.json", summary)
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "objects_run", run)
    print(run)


if __name__ == "__main__":
    main()
