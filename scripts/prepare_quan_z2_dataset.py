"""Hash-locked Z2 binary RoadLine dataset and evaluator-only side masks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def prepare(protocol_path: Path, quality_path: Path, y_lock_path: Path,
            output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("Z2 dataset output exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-z1b-rgb-roadline-pilot-protocol-v1"
            or quality.get("status") != "READY_BINARY_ROADLINE_TRAINING"
            or quality.get("training_allowed") is not True
            or quality.get("protocol_sha256") != sha(protocol_path)
            or quality.get("episode_count") != 12 or quality.get("frame_count") != 360):
        raise RuntimeError("Z2 dataset quality gate mismatch")
    y_decision = json.loads(Path(protocol["sources"]["y_decision"]["path"]).read_text(
        encoding="utf-8"))
    y_score_item = y_decision["sources"]["score"]
    if sha(Path(y_score_item["path"])) != y_score_item["sha256"]:
        raise RuntimeError("Z2 Y score hash mismatch")
    y_score = json.loads(Path(y_score_item["path"]).read_text(encoding="utf-8"))
    if sha(y_lock_path) != y_score["source_lock_sha256"]:
        raise RuntimeError("Z2 evaluator lock drift")
    y_lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    component_item = y_lock["files"]["q0_components"]
    if sha(Path(component_item["path"])) != component_item["sha256"]:
        raise RuntimeError("Z2 component parameters drift")
    component = json.loads(Path(component_item["path"]).read_text(
        encoding="utf-8"))["parameters"]
    inventory_item = protocol["sources"]["route_inventory"]
    inventory_path = Path(inventory_item["path"])
    if sha(inventory_path) != inventory_item["sha256"]:
        raise RuntimeError("Z2 OpenDRIVE inventory drift")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    maps = {}
    for name, item in inventory["maps"].items():
        xodr = Path(item["xodr_path"])
        if sha(xodr) != item["xodr_sha256"]:
            raise RuntimeError("Z2 OpenDRIVE hash mismatch")
        maps[name] = carla.Map(name, xodr.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True)
    records = []
    counts = {"train": 0, "validation": 0}
    for episode in quality["rows"]:
        if episode["pass"] is not True:
            raise RuntimeError("Z2 failed episode in quality report")
        split, map_name, road_id, side = episode["key"]
        capture_path = Path(episode["capture_report_path"])
        if sha(capture_path) != episode["capture_report_sha256"]:
            raise RuntimeError("Z2 capture hash mismatch")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        episode_id = f"{split}_{map_name}_road{road_id}_{side}"
        mask_dir = output_dir / "validation_side_masks" / episode_id
        if split == "validation":
            mask_dir.mkdir(parents=True)
        for frame in capture["rows"]:
            sample = frame["sample_id"]
            rgb = capture_path.parent / (sample + "_rgb.png")
            mask_path = capture_path.parent / (sample + "_roadline_mask.png")
            if (sha(rgb) != frame["files"][rgb.name]
                    or sha(mask_path) != frame["files"][mask_path.name]):
                raise RuntimeError("Z2 frame hash mismatch")
            record = {"id": episode_id + "__" + sample, "split": split,
                      "map": map_name, "road_id": road_id, "side": side,
                      "frame_index": frame["frame_index"],
                      "timestamp_ns": frame["timestamp_ns"],
                      "rgb_path": str(rgb), "rgb_sha256": sha(rgb),
                      "mask_path": str(mask_path), "mask_sha256": sha(mask_path),
                      "capture_report_sha256": sha(capture_path)}
            if split == "validation":
                mask = np.asarray(Image.open(mask_path).convert("L")) == 255
                assigned = _masks(carla, maps[map_name], capture, frame, mask,
                                  component=component)
                if not (assigned["left_pixels"] and assigned["right_pixels"]):
                    raise RuntimeError("Z2 validation reference side missing")
                record["evaluator_only_side_masks"] = {}
                for label in ("left", "right"):
                    side_path = mask_dir / f"{sample}_{label}.png"
                    Image.fromarray(assigned[label + "_mask"].astype(np.uint8)*255).save(
                        side_path)
                    record["evaluator_only_side_masks"][label] = {
                        "path": str(side_path), "sha256": sha(side_path)}
            records.append(record)
            counts[split] += 1
    if counts != {"train": 240, "validation": 120}:
        raise RuntimeError("Z2 dataset split frame count mismatch")
    report = {"schema": "quan-z2-binary-roadline-dataset-v1",
              "status": "FROZEN_FOR_TRAINING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "quality_sha256": sha(quality_path),
              "y_evaluator_lock_sha256": sha(y_lock_path),
              "script_sha256": sha(Path(__file__)),
              "counts": counts, "records": records,
              "label_scope": "CARLA binary RoadLine only; side masks evaluator-only",
              "predictor_inputs": ["RGB"], "warning_enabled": False}
    with (output_dir / "dataset_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "quality", "y-lock", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.protocol, args.quality, args.y_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "counts": result["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
