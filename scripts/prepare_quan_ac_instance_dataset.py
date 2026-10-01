"""Build bounded train-only CARLA ego-side labels; never feed evaluator maps at inference."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def prepare(z_dataset_path: Path, quality_path: Path, y_lock_path: Path,
            aa_quality_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("AC dataset output exists")
    dataset = json.loads(z_dataset_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    aa = json.loads(aa_quality_path.read_text(encoding="utf-8"))
    if (dataset.get("status") != "FROZEN_FOR_TRAINING"
            or dataset.get("counts") != {"train": 240, "validation": 120}
            or dataset.get("quality_sha256") != sha(quality_path)
            or dataset.get("y_evaluator_lock_sha256") != sha(y_lock_path)
            or quality.get("status") != "READY_BINARY_ROADLINE_TRAINING"
            or aa.get("status") != "READY_FOR_DECODER_SCORING"):
        raise RuntimeError("AC source status mismatch")
    component_item = lock["files"]["q0_components"]
    if sha(Path(component_item["path"])) != component_item["sha256"]:
        raise RuntimeError("AC component source drift")
    component = json.loads(Path(component_item["path"]).read_text(
        encoding="utf-8"))["parameters"]
    train = [r for r in dataset["records"] if r["split"] == "train"]
    train_routes = {(r["map"], r["road_id"]) for r in train}
    val_routes = {(r["map"], r["road_id"]) for r in dataset["records"]
                  if r["split"] == "validation"}
    aa_routes = {(Path(r["capture_report_path"]).parent.name.split("_")[1] + "_Opt",
                  json.loads(Path(r["capture_report_path"]).read_text(
                      encoding="utf-8"))["route"]["road_id"])
                 for r in aa["rows"] if r["route"] in aa["selected_validation_routes"]}
    if len(train) != 240 or train_routes & val_routes or train_routes & aa_routes:
        raise RuntimeError("AC train/validation/AA route leakage")
    if any(not row["pass"] for row in quality["rows"] if row["key"][0] == "train"):
        raise RuntimeError("AC source label quality failed")
    maps = {}
    for map_name in {r["map"] for r in train}:
        xodr = lock["files"][map_name.split("_")[0] + "_OpenDRIVE"]
        if sha(Path(xodr["path"])) != xodr["sha256"]:
            raise RuntimeError("AC OpenDRIVE drift")
        maps[map_name] = carla.Map(map_name, Path(xodr["path"]).read_text(
            encoding="utf-8"))
    captures = {}
    output_dir.mkdir(parents=True)
    records = []
    for row in train:
        rgb = Path(row["rgb_path"])
        mask_path = Path(row["mask_path"])
        if sha(rgb) != row["rgb_sha256"] or sha(mask_path) != row["mask_sha256"]:
            raise RuntimeError("AC train image/mask drift")
        capture_path = rgb.parent / "capture_report.json"
        if sha(capture_path) != row["capture_report_sha256"]:
            raise RuntimeError("AC capture report drift")
        if capture_path not in captures:
            report = json.loads(capture_path.read_text(encoding="utf-8"))
            captures[capture_path] = (report, {r["sample_id"]: r for r in report["rows"]})
        capture, frame_map = captures[capture_path]
        sample = rgb.name.removesuffix("_rgb.png")
        frame = frame_map[sample]
        binary = np.asarray(Image.open(mask_path).convert("L")) == 255
        assigned = _masks(carla, maps[row["map"]], capture, frame,
                          binary, component=component)
        left = assigned["left_mask"]
        right = assigned["right_mask"]
        if np.any(left & right):
            raise RuntimeError("AC left/right supervision overlap")
        label = np.zeros(binary.shape, dtype=np.uint8)
        label[binary] = 255  # unknown RoadLine ignored, not false background
        label[left] = 1
        label[right] = 2
        label_path = output_dir / "labels" / f"{row['id']}.png"
        label_path.parent.mkdir(exist_ok=True)
        Image.fromarray(label).save(label_path)
        records.append({"id": row["id"], "map": row["map"],
                        "road_id": row["road_id"], "frame_index": row["frame_index"],
                        "rgb_path": row["rgb_path"], "rgb_sha256": row["rgb_sha256"],
                        "label_path": str(label_path), "label_sha256": sha(label_path),
                        "left_pixels": int(left.sum()), "right_pixels": int(right.sum()),
                        "unknown_pixels": int(np.sum(label == 255))})
    if len(records) != 240 or len(captures) != 8:
        raise RuntimeError("AC train coverage mismatch")
    result = {"schema": "quan-ac0-ego-side-training-dataset-v1",
              "status": "TRAIN_LABELS_READY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "z_dataset_sha256": sha(z_dataset_path),
              "quality_sha256": sha(quality_path),
              "y_lock_sha256": sha(y_lock_path),
              "aa_quality_sha256": sha(aa_quality_path),
              "script_sha256": sha(Path(__file__)),
              "train_frames": len(records), "train_episodes": len(captures),
              "train_routes": sorted([list(route) for route in train_routes]),
              "validation_routes": sorted([list(route) for route in val_routes]),
              "aa_development_routes": sorted([list(route) for route in aa_routes]),
              "label_values": {"background": 0, "left": 1, "right": 2,
                               "unknown_ignore": 255},
              "records": records,
              "predictor_inputs": ["RGB"], "map_pose_used_for_training_labels_only": True,
              "warning_enabled": False}
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("z-dataset", "quality", "y-lock", "aa-quality", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.z_dataset, args.quality, args.y_lock,
                     args.aa_quality, args.output_dir)
    print(json.dumps({"status": result["status"], "train_frames": result["train_frames"],
                      "train_episodes": result["train_episodes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
