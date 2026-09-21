"""Convert generic lane predictions into pending-only CVAT XML annotations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence
import xml.etree.ElementTree as ET

from scripts.prepare_cvat_lane_legal import CVAT_LABELS


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path} line {line_number} must contain an object")
        rows.append(value)
    return rows


def _unique_by_image_id(rows: list[dict[str, Any]], source: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError(f"{source} contains a missing image_id")
        if image_id in indexed:
            raise ValueError(f"{source} contains duplicate image_id: {image_id}")
        indexed[image_id] = row
    return indexed


def _validated_points(raw: Any, *, width: int, height: int, image_id: str) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError(f"prediction for {image_id} requires at least two points")
    points: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"prediction for {image_id} contains an invalid point")
        x, y = point
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (x, y)):
            raise ValueError(f"prediction for {image_id} contains a non-finite point")
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError(f"prediction for {image_id} contains a point outside image bounds")
        points.append((float(x), float(y)))
    return points


def _attribute(parent: ET.Element, name: str, value: str) -> None:
    node = ET.SubElement(parent, "attribute", {"name": name})
    node.text = value


def _append_meta(root: ET.Element, *, image_count: int, model_id: str) -> None:
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    values = {
        "id": "0",
        "name": f"Lane Legal pre-annotation - {model_id}",
        "size": str(image_count),
        "mode": "annotation",
        "overlap": "0",
        "bugtracker": "",
        "flipped": "False",
        "created": "1970-01-01T00:00:00Z",
        "updated": "1970-01-01T00:00:00Z",
    }
    for name, value in values.items():
        ET.SubElement(task, name).text = value
    labels_node = ET.SubElement(task, "labels")
    for label in CVAT_LABELS:
        label_node = ET.SubElement(labels_node, "label")
        ET.SubElement(label_node, "name").text = label["name"]
        ET.SubElement(label_node, "type").text = label["type"]
        attributes_node = ET.SubElement(label_node, "attributes")
        for attribute in label.get("attributes", []):
            attribute_node = ET.SubElement(attributes_node, "attribute")
            ET.SubElement(attribute_node, "name").text = attribute["name"]
            ET.SubElement(attribute_node, "mutable").text = str(attribute.get("mutable", True))
            ET.SubElement(attribute_node, "input_type").text = attribute["input_type"]
            ET.SubElement(attribute_node, "default_value").text = attribute.get("default_value", "")
            ET.SubElement(attribute_node, "values").text = "\n".join(attribute.get("values", []))
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(image_count - 1)
    ET.SubElement(segment, "url").text = ""
    owner = ET.SubElement(task, "owner")
    ET.SubElement(owner, "username").text = "model-preannotation"
    ET.SubElement(owner, "email").text = ""
    ET.SubElement(meta, "dumped").text = "1970-01-01T00:00:00Z"


def build_cvat_preannotations(
    predictions_path: str | Path,
    candidate_manifest_path: str | Path,
    output_path: str | Path,
    *,
    model_id: str,
) -> dict[str, Any]:
    predictions_file = Path(predictions_path)
    manifest_file = Path(candidate_manifest_path)
    predictions = _unique_by_image_id(_read_jsonl(predictions_file), predictions_file)
    candidates = _unique_by_image_id(_read_jsonl(manifest_file), manifest_file)
    if not predictions:
        raise ValueError("predictions file is empty")

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    _append_meta(root, image_count=len(predictions), model_id=model_id)
    image_count = 0
    lane_count = 0

    for frame_index, (image_id, prediction) in enumerate(sorted(predictions.items())):
        candidate = candidates.get(image_id)
        if candidate is None:
            raise ValueError(f"prediction image_id is not in the candidate manifest: {image_id}")
        if candidate.get("screening_status") != "approved":
            raise ValueError(f"prediction image_id is not human-approved: {image_id}")
        width = candidate.get("width")
        height = candidate.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError(f"candidate {image_id} has invalid image dimensions")
        image_path = candidate.get("image_path")
        if not isinstance(image_path, str) or not image_path.strip():
            raise ValueError(f"candidate {image_id} has an invalid image_path")
        suffix = Path(image_path).suffix.lower() or ".jpg"
        lanes = prediction.get("lanes")
        if not isinstance(lanes, list):
            raise ValueError(f"prediction for {image_id} must contain a lanes list")

        image_node = ET.SubElement(
            root,
            "image",
            {"id": str(frame_index), "name": f"{image_id}{suffix}", "width": str(width), "height": str(height)},
        )
        for lane_index, lane in enumerate(lanes, 1):
            if not isinstance(lane, dict):
                raise ValueError(f"prediction for {image_id} contains a non-object lane")
            points = _validated_points(lane.get("points_px"), width=width, height=height, image_id=image_id)
            marking_id = f"pre-{lane_index:03d}"
            polyline = ET.SubElement(
                image_node,
                "polyline",
                {
                    "label": "lane_marking",
                    "source": "auto",
                    "occluded": "0",
                    "points": ";".join(f"{x:g},{y:g}" for x, y in points),
                    "z_order": "0",
                    "group_id": "0",
                },
            )
            _attribute(polyline, "marking_id", marking_id)
            _attribute(polyline, "boundary_group_id", marking_id)
            _attribute(polyline, "color", "unknown")
            _attribute(polyline, "style", "unknown")
            _attribute(polyline, "multiplicity", "unknown")
            _attribute(polyline, "ego_relation", "other")
            _attribute(polyline, "ego_side", "false")
            _attribute(polyline, "direction_role", "unknown")
            _attribute(polyline, "review_status", "pending")
            lane_count += 1
        image_count += 1

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return {"images": image_count, "lanes": lane_count, "model_id": model_id, "review_status": "pending"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = build_cvat_preannotations(
        args.predictions,
        args.candidate_manifest,
        args.output,
        model_id=args.model_id,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
