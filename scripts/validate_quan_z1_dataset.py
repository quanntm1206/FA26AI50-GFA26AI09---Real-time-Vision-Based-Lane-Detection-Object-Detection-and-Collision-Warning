"""Fail-closed CARLA RoadLine training-source quality and route-split audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def validate(protocol_path: Path, capture_index_path: Path,
             y_lock_path: Path, output_path: Path) -> dict:
    import carla

    if output_path.exists():
        raise RuntimeError("Z1 validation artifact exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    index = json.loads(capture_index_path.read_text(encoding="utf-8"))
    inventory_item = protocol["sources"]["route_inventory"]
    inventory_path = Path(inventory_item["path"])
    amended = (protocol.get("schema") == "quan-z1b-rgb-roadline-pilot-protocol-v1"
               and protocol.get("status") == "AMENDED_AFTER_LABEL_QUALITY_ONLY_BEFORE_TRAINING")
    original = (protocol.get("schema") == "quan-z1-rgb-roadline-pilot-protocol-v1"
                and protocol.get("status") == "PRE_REGISTERED_BEFORE_NEW_CAPTURE_OR_TRAINING")
    if (not (original or amended)
            or index.get("status") != "CAPTURE_COMPLETE"
            or index.get("protocol_sha256") != sha(protocol_path)
            or sha(inventory_path) != inventory_item["sha256"]
            or index.get("capture_count") != (4 if amended else 12)
            or index.get("image_bytes_total") > protocol["budget"]["max_all_new_capture_bytes"]):
        raise RuntimeError("Z1 protocol/capture budget mismatch")
    capture_rows = index["rows"]
    source_indexes = [{"path": str(capture_index_path), "sha256": sha(capture_index_path)}]
    if amended:
        prior_item = protocol["amendment_sources"]["prior_capture_index"]
        prior_path = Path(prior_item["path"])
        if sha(prior_path) != prior_item["sha256"]:
            raise RuntimeError("Z1 prior capture index drift")
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if (prior.get("status") != "CAPTURE_COMPLETE"
                or prior.get("capture_count") != 12
                or index.get("prior_capture_bytes") != prior["image_bytes_total"]
                or sum(row["image_bytes"] for row in index["rows"])
                   + prior["image_bytes_total"] != index["image_bytes_total"]):
            raise RuntimeError("Z1 cumulative capture budget mismatch")
        excluded = {("train", "Town05_Opt", 5),
                    ("validation", "Town05_Opt", 24)}
        capture_rows = [row for row in prior["rows"]
                        if (row["split"], row["map"], row["route_id"]) not in excluded]
        capture_rows += index["rows"]
        source_indexes.append({"path": str(prior_path), "sha256": sha(prior_path)})
    if len(capture_rows) != 12:
        raise RuntimeError("Z1 effective capture count mismatch")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    road_maps = {}
    for name, item in inventory["maps"].items():
        xodr = Path(item["xodr_path"])
        if sha(xodr) != item["xodr_sha256"]:
            raise RuntimeError("Z1 OpenDRIVE hash mismatch")
        road_maps[name] = carla.Map(name, xodr.read_text(encoding="utf-8"))
    y_decision = json.loads(Path(protocol["sources"]["y_decision"]["path"]).read_text(
        encoding="utf-8"))
    y_score_item = y_decision["sources"]["score"]
    if sha(Path(y_score_item["path"])) != y_score_item["sha256"]:
        raise RuntimeError("Z1 Y2 score hash mismatch")
    y_score = json.loads(Path(y_score_item["path"]).read_text(encoding="utf-8"))
    if sha(y_lock_path) != y_score["source_lock_sha256"]:
        raise RuntimeError("Z1 Y2 evaluator lock drift")
    y_lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    for key in ("q0", "q0_components"):
        item = y_lock["files"][key]
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"Z1 {key} hash mismatch")
    component = json.loads(Path(y_lock["files"]["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    required = {(split, route["map"], route["road_id"], side)
                for split in ("train", "validation")
                for route in protocol["routes"][split] for side in route["sides"]}
    observed = set()
    rows = []
    split_routes = defaultdict(set)
    for item in capture_rows:
        key = (item["split"], item["map"], item["route_id"], item["side"])
        if key not in required or key in observed:
            raise RuntimeError("Z1 missing/duplicate/unplanned route")
        observed.add(key)
        split_routes[item["split"]].add((item["map"], item["route_id"]))
        path = Path(item["report_path"])
        if sha(path) != item["report_sha256"]:
            raise RuntimeError("Z1 capture report hash mismatch")
        capture = json.loads(path.read_text(encoding="utf-8"))
        if (capture.get("status") != "CAPTURE_COMPLETE"
                or capture.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
                or capture.get("frame_count") != 30
                or capture.get("route", {}).get("road_id") != item["route_id"]
                or capture.get("map") != "Carla/Maps/" + item["map"]
                or capture.get("semantic_tag", {}).get("value") != 24
                or capture.get("warning_enabled") is not False):
            raise RuntimeError("Z1 capture metadata mismatch")
        road_map = road_maps[item["map"]]
        pixels = {side: 0 for side in ("left", "right", "unknown")}
        both = 0
        file_bytes = 0
        for frame_index, frame in enumerate(capture["rows"]):
            sample = frame["sample_id"]
            if frame["frame_index"] != frame_index:
                raise RuntimeError("Z1 frame order mismatch")
            for name, expected in frame["files"].items():
                file = path.parent / name
                if sha(file) != expected:
                    raise RuntimeError(f"Z1 frame file hash mismatch: {file}")
                file_bytes += file.stat().st_size
            rgb = np.asarray(Image.open(path.parent / (sample + "_rgb.png")).convert("RGB"))
            mask = np.asarray(Image.open(path.parent / (sample + "_roadline_mask.png")))
            tags = np.asarray(Image.open(path.parent / (sample + "_semantic_tags.png")))
            if (rgb.shape != (590, 1640, 3) or mask.shape != (590, 1640)
                    or tags.shape != mask.shape or not np.isin(mask, (0, 255)).all()
                    or not np.array_equal(mask == 255, tags == 24)):
                raise RuntimeError("Z1 RGB/mask/tag registration mismatch")
            assigned = _masks(carla, road_map, capture, frame, mask == 255,
                              component=component)
            both += int(assigned["left_pixels"] > 0 and assigned["right_pixels"] > 0)
            for side in pixels:
                pixels[side] += assigned[side + "_pixels"]
        if file_bytes != capture["image_bytes"] or file_bytes != item["image_bytes"]:
            raise RuntimeError("Z1 byte accounting mismatch")
        fraction = (pixels["left"] + pixels["right"]) / sum(pixels.values())
        gate = protocol["quality_gate_before_training"]
        passed = (both >= gate["min_frames_with_both_reference_paint_per_episode"]
                  and fraction >= gate["min_assigned_pixel_fraction_per_episode"])
        rows.append({"key": key, "capture_report_path": str(path),
                     "capture_report_sha256": sha(path),
                     "both_visible_frames": both, "assigned_pixel_fraction": fraction,
                     "paint_pixels": pixels, "pass": passed})
    if observed != required or split_routes["train"] & split_routes["validation"]:
        raise RuntimeError("Z1 route-level train/validation split violated")
    all_pass = all(row["pass"] for row in rows)
    output = {"schema": "quan-z1-dataset-quality-v1",
              "status": "READY_BINARY_ROADLINE_TRAINING" if all_pass else
                        "INCOMPLETE_LABEL_QUALITY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "capture_index_sha256": sha(capture_index_path),
              "source_capture_indexes": source_indexes,
              "script_sha256": sha(Path(__file__)),
              "episode_count": len(rows), "frame_count": len(rows)*30,
              "image_bytes": index["image_bytes_total"],
              "training_allowed": all_pass, "rows": rows,
              "label_scope": "binary visible RoadLine only, not ego-side or legal style",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--capture-index", type=Path, required=True)
    parser.add_argument("--y-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.protocol, args.capture_index, args.y_lock, args.output)
    print(json.dumps({"status": result["status"], "episodes": result["episode_count"],
                      "failed": [r["key"] for r in result["rows"] if not r["pass"]]}))
    return 0 if result["training_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
