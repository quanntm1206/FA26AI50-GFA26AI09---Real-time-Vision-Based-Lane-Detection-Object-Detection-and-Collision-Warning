"""Materialize AA evaluator-only left/right visible paint masks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def prepare(quality_path: Path, y_lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("AA reference output exists")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    if (quality.get("status") != "READY_FOR_DECODER_SCORING"
            or quality.get("y_lock_sha256") != sha(y_lock_path)
            or lock.get("evaluator_only") is not True):
        raise RuntimeError("AA evaluator source mismatch")
    component_item = lock["files"]["q0_components"]
    if sha(Path(component_item["path"])) != component_item["sha256"]:
        raise RuntimeError("AA component source drift")
    component = json.loads(Path(component_item["path"]).read_text(
        encoding="utf-8"))["parameters"]
    output_dir.mkdir(parents=True)
    records = []
    for row in quality["rows"]:
        if row["route"] not in quality["selected_validation_routes"]:
            continue
        capture_path = Path(row["capture_report_path"])
        if sha(capture_path) != row["capture_report_sha256"]:
            raise RuntimeError("AA capture drift")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        map_name = capture["map"].split("/")[-1]
        xodr_item = lock["files"][map_name.split("_")[0] + "_OpenDRIVE"]
        if sha(Path(xodr_item["path"])) != xodr_item["sha256"]:
            raise RuntimeError("AA OpenDRIVE drift")
        road_map = carla.Map(map_name, Path(xodr_item["path"]).read_text(encoding="utf-8"))
        route_dir = output_dir / row["route"]
        route_dir.mkdir()
        for frame in capture["rows"]:
            sample = frame["sample_id"]
            rgb = capture_path.parent / f"{sample}_rgb.png"
            binary_path = capture_path.parent / f"{sample}_roadline_mask.png"
            tags = capture_path.parent / f"{sample}_semantic_tags.png"
            for file in (rgb, binary_path, tags):
                if sha(file) != frame["files"][file.name]:
                    raise RuntimeError("AA frame source drift")
            binary = np.asarray(Image.open(binary_path).convert("L")) == 255
            if not np.array_equal(binary, np.asarray(Image.open(tags)) == 24):
                raise RuntimeError("AA mask-tag registration mismatch")
            assigned = _masks(carla, road_map, capture, frame, binary, component=component)
            sides = {}
            for side in ("left", "right"):
                path = route_dir / f"{sample}_{side}.png"
                Image.fromarray(assigned[side + "_mask"].astype(np.uint8) * 255).save(path)
                sides[side] = {"path": str(path), "sha256": sha(path)}
            records.append({"route": row["route"], "sample_id": sample,
                            "frame_index": frame["frame_index"],
                            "timestamp_ns": frame["timestamp_ns"],
                            "rgb_path": str(rgb), "rgb_sha256": sha(rgb),
                            "side_masks": sides})
    if len(records) != 60:
        raise RuntimeError("AA evaluator reference coverage mismatch")
    report = {"schema": "quan-aa1-evaluator-references-v1",
              "status": "EVALUATOR_ONLY_REFERENCE_READY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "quality_sha256": sha(quality_path), "y_lock_sha256": sha(y_lock_path),
              "script_sha256": sha(Path(__file__)), "record_count": len(records),
              "records": records, "predictor_access_allowed": False,
              "claim_scope": "CARLA visible paint; not independent road ground truth",
              "warning_enabled": False}
    with (output_dir / "reference_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--y-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.quality, args.y_lock, args.output_dir)
    print(json.dumps({"status": report["status"], "record_count": report["record_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
