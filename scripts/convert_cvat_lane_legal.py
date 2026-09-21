"""Convert CVAT image-annotation XML into canonical Lane Legal JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

from adas_baselines.lane.legal import BoundaryGroup, LaneLegalFrame, LaneMarking


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _attributes(shape: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for node in shape.findall("attribute"):
        name = node.get("name")
        if name:
            values[name] = (node.text or "").strip()
    return values


def _boolean(value: str | None, field: str, *, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    lowered = value.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise ValueError(f"{field} must be true or false")


def _points(raw: str | None) -> tuple[tuple[float, float], ...]:
    if not raw:
        raise ValueError("CVAT shape is missing points")
    points = []
    for token in raw.split(";"):
        fields = token.split(",")
        if len(fields) != 2:
            raise ValueError(f"invalid CVAT point: {token}")
        points.append((float(fields[0]), float(fields[1])))
    return tuple(points)


def _candidate_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        names = {Path(row["image_path"]).name, Path(row["image_path"]).stem, row["image_id"]}
        for name in names:
            if name in index and index[name]["image_id"] != row["image_id"]:
                raise ValueError(f"ambiguous candidate image name: {name}")
            index[name] = row
    return index


def _group_value(group_rows: list[dict[str, Any]], field: str) -> str:
    values = {str(row[field]) for row in group_rows}
    if len(values) != 1:
        raise ValueError(f"inconsistent group attribute {field}: {sorted(values)}")
    return next(iter(values))


def convert_cvat_lane_legal(
    xml_path: str | Path,
    candidate_manifest: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    xml_path = Path(xml_path)
    candidate_manifest = Path(candidate_manifest)
    output_path = Path(output_path)
    candidates = _candidate_index(_read_jsonl(candidate_manifest))
    root = ET.parse(xml_path).getroot()
    converted: list[dict[str, Any]] = []
    total_markings = 0

    for image_node in root.findall("image"):
        name = image_node.get("name", "")
        candidate = candidates.get(name) or candidates.get(Path(name).name) or candidates.get(Path(name).stem)
        if candidate is None:
            raise ValueError(f"CVAT image is not present in candidate manifest: {name}")
        width, height = int(candidate["width"]), int(candidate["height"])
        raw_markings: list[dict[str, Any]] = []
        auxiliary: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {}
        for shape in list(image_node.findall("polyline")) + list(image_node.findall("polygon")):
            label = shape.get("label")
            attrs = _attributes(shape)
            marking_id = attrs.get("marking_id")
            if label == "lane_marking":
                if not marking_id:
                    raise ValueError(f"lane_marking in {name} is missing marking_id")
                cvat_group = shape.get("group_id", "0")
                group_id = attrs.get("boundary_group_id") or (f"cvat-group-{cvat_group}" if cvat_group != "0" else f"single-{marking_id}")
                raw_markings.append(
                    {
                        "marking_id": marking_id,
                        "boundary_group_id": group_id,
                        "polyline_px": _points(shape.get("points")),
                        "color": attrs.get("color", "unknown"),
                        "style": attrs.get("style", "unknown"),
                        "occluded": _boolean(shape.get("occluded"), "occluded"),
                        "truncated": _boolean(attrs.get("truncated"), "truncated"),
                        "review_status": attrs.get("review_status", "pending"),
                        "multiplicity": attrs.get("multiplicity", "unknown"),
                        "ego_relation": attrs.get("ego_relation", "other"),
                        "ego_side": _boolean(attrs.get("ego_side"), "ego_side"),
                        "direction_role": attrs.get("direction_role", "unknown"),
                    }
                )
            elif label in {"lane_marking_polygon", "lane_near_edge", "lane_far_edge"}:
                if not marking_id:
                    raise ValueError(f"{label} in {name} is missing marking_id")
                auxiliary[(marking_id, label)] = _points(shape.get("points"))

        markings: list[LaneMarking] = []
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in raw_markings:
            grouped.setdefault(item["boundary_group_id"], []).append(item)
            markings.append(
                LaneMarking(
                    marking_id=item["marking_id"],
                    boundary_group_id=item["boundary_group_id"],
                    polyline_px=item["polyline_px"],
                    color=item["color"],
                    style=item["style"],
                    occluded=item["occluded"],
                    truncated=item["truncated"],
                    review_status=item["review_status"],
                    visible_marking_polygon_px=auxiliary.get((item["marking_id"], "lane_marking_polygon")),
                    near_edge_polyline_px=auxiliary.get((item["marking_id"], "lane_near_edge")),
                    far_edge_polyline_px=auxiliary.get((item["marking_id"], "lane_far_edge")),
                    image_size=(width, height),
                )
            )
        boundary_groups: list[BoundaryGroup] = []
        for group_id, rows in sorted(grouped.items()):
            ego_ids = [row["marking_id"] for row in rows if row["ego_side"]]
            if len(ego_ids) > 1:
                raise ValueError(f"boundary group {group_id} has multiple ego-side markings")
            boundary_groups.append(
                BoundaryGroup(
                    boundary_group_id=group_id,
                    marking_ids=tuple(row["marking_id"] for row in rows),
                    multiplicity=_group_value(rows, "multiplicity"),
                    ego_relation=_group_value(rows, "ego_relation"),
                    ego_side_marking_id=ego_ids[0] if ego_ids else None,
                    direction_role=_group_value(rows, "direction_role"),
                )
            )
        frame = LaneLegalFrame(candidate["image_id"], width, height, tuple(markings), tuple(boundary_groups))
        row = {key: value for key, value in candidate.items() if key not in {"lane_annotations", "markings", "boundary_groups"}}
        row.update(
            {
                "annotation_status": "approved" if markings and all(item.review_status == "approved" for item in markings) else "pending",
                "markings": [item.to_dict() for item in frame.markings],
                "boundary_groups": [item.to_dict() for item in frame.boundary_groups],
            }
        )
        converted.append(row)
        total_markings += len(markings)

    converted.sort(key=lambda row: row["image_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in converted), encoding="utf-8")
    return {
        "source_xml": str(xml_path.resolve()),
        "candidate_manifest": str(candidate_manifest.resolve()),
        "output": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "images": len(converted),
        "markings": total_markings,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = convert_cvat_lane_legal(args.xml, args.candidate_manifest, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
