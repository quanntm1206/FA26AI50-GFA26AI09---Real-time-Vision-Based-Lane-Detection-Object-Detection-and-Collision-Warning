"""Materialize evaluator-only Y development side masks for frozen Z2 model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def prepare(y_lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("Z3 development reference output exists")
    lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-y2-evaluator-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True):
        raise RuntimeError("Z3 evaluator source lock mismatch")
    for item in lock["files"].values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Z3 evaluator source hash drift")
    component_item = lock["files"]["q0_components"]
    component = json.loads(Path(component_item["path"]).read_text(
        encoding="utf-8"))["parameters"]
    output_dir.mkdir(parents=True)
    records = []
    for source in ("Town04_road5", "Town05_road19"):
        entry = lock["development"][source]
        capture_path = Path(entry["capture"]["path"])
        semantic_path = Path(entry["semantic"]["path"])
        if (sha(capture_path) != entry["capture"]["sha256"]
                or sha(semantic_path) != entry["semantic"]["sha256"]):
            raise RuntimeError("Z3 capture/semantic hash drift")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
        map_name = capture["map"].split("/")[-1]
        xodr_item = lock["files"][map_name.split("_")[0] + "_OpenDRIVE"]
        road_map = carla.Map(map_name, Path(xodr_item["path"]).read_text(
            encoding="utf-8"))
        source_dir = output_dir / "side_masks" / source
        source_dir.mkdir(parents=True)
        for frame, sem in zip(capture["rows"], semantic["rows"]):
            sample = frame["sample_id"]
            if sample != sem["sample_id"]:
                raise RuntimeError("Z3 semantic frame registration mismatch")
            rgb = capture_path.parent / (sample + "_rgb.png")
            mask_path = capture_path.parent / (sample + "_roadline_mask.png")
            sem_mask = semantic_path.parent / (sample + "_roadline_mask.png")
            tags = semantic_path.parent / (sample + "_semantic_tags.png")
            if (sha(rgb) != frame["files"][rgb.name]
                    or sha(mask_path) != frame["files"][mask_path.name]
                    or sha(mask_path) != sha(sem_mask)
                    or sha(tags) != sem["files"][tags.name]):
                raise RuntimeError("Z3 RGB/mask/tag hash mismatch")
            binary = np.asarray(Image.open(mask_path).convert("L")) == 255
            assigned = _masks(carla, road_map, capture, frame, binary,
                              component=component)
            if not (assigned["left_pixels"] and assigned["right_pixels"]):
                raise RuntimeError("Z3 reference side missing")
            side_paths = {}
            for side in ("left", "right"):
                side_path = source_dir / f"{sample}_{side}.png"
                Image.fromarray(assigned[side + "_mask"].astype(np.uint8)*255).save(
                    side_path)
                side_paths[side] = {"path": str(side_path), "sha256": sha(side_path)}
            records.append({"source": source, "sample_id": sample,
                            "frame_index": frame["frame_index"],
                            "timestamp_ns": frame["timestamp_ns"],
                            "rgb_path": str(rgb), "rgb_sha256": sha(rgb),
                            "side_masks": side_paths})
    if len(records) != 60:
        raise RuntimeError("Z3 reference coverage mismatch")
    report = {"schema": "quan-z3-development-evaluator-references-v1",
              "status": "EVALUATOR_ONLY_REFERENCE_READY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "y_lock_sha256": sha(y_lock_path),
              "script_sha256": sha(Path(__file__)),
              "record_count": len(records), "records": records,
              "predictor_access_allowed": False,
              "claim_scope": "CARLA evaluator-only visible-paint side masks",
              "warning_enabled": False}
    with (output_dir / "reference_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--y-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.y_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "records": result["record_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
