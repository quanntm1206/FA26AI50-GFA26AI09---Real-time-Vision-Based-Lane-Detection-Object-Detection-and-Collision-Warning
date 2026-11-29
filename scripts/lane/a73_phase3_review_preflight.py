"""Check a signed human CVAT export before the A73 v1 evaluator may run.

The manifest is a human attestation, not proof that annotation quality is good.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from a73_eval import BDD_CLASSES, evaluate, read_csv


LANE_VALUES = {
    "side": {"left", "right", "unknown"},
    "type": {"solid", "broken", "mixed", "unknown"},
    "multiplicity": {"single", "double", "unknown"},
    "color": {"white", "yellow", "unknown"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _images(path: Path) -> dict[str, ET.Element]:
    root = ET.parse(path).getroot()
    if root.tag != "annotations" or root.findtext("version") != "1.1":
        raise ValueError("Expected CVAT for images XML version 1.1")
    images = root.findall("image")
    names = [image.get("name") for image in images]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate CVAT image name")
    if any(not name for name in names):
        raise ValueError("CVAT image missing name")
    return dict(zip(names, images))


def _attributes(shape: ET.Element) -> dict[str, str]:
    pairs = [(item.get("name"), (item.text or "").strip().lower())
             for item in shape.findall("attribute")]
    if len(pairs) != len({name for name, _ in pairs}):
        raise ValueError("Duplicate shape attribute")
    return dict(pairs)


def _coords(shape: ET.Element, width: int, height: int) -> None:
    try:
        if shape.tag == "box":
            x1, y1, x2, y2 = (float(shape.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
            points = ((x1, y1), (x2, y2))
            if not (x1 < x2 and y1 < y2):
                raise ValueError("box has non-positive area")
        else:
            points = [tuple(map(float, pair.split(",")))
                      for pair in shape.attrib["points"].split(";")]
            if len(points) < 2 or any(len(point) != 2 for point in points):
                raise ValueError("polyline needs at least 2 XY points")
        if any(not (math.isfinite(x) and math.isfinite(y) and
                    0 <= x <= width and 0 <= y <= height) for x, y in points):
            raise ValueError("shape coordinates out of image bounds")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid shape coordinates/bounds: {exc}") from exc


def validate_export(artifacts: Path, xml: Path, manifest_path: Path,
                    expected_count: int = 597) -> dict:
    """Reject wrong split/task, unchanged pseudo, unreviewed or malformed shapes."""
    split = [row for row in read_csv(artifacts / "eval_split.csv") if row["split"] == "eval"]
    if len(split) != expected_count or len({row["frame_file"] for row in split}) != expected_count:
        raise ValueError("Frozen eval split count/uniqueness mismatch")
    split_manifest = artifacts / "eval_manifest.json"
    if split_manifest.exists():
        expected_hash = json.loads(split_manifest.read_text(encoding="utf-8"))["eval_split_sha256"]
        if sha256(artifacts / "eval_split.csv") != expected_hash:
            raise ValueError("Frozen eval split SHA-256 mismatch")

    folder = artifacts / "cvat_v1"
    imported = json.loads((folder / "import_report.json").read_text(encoding="utf-8"))
    state = imported["eval"]
    if not state.get("roundtrip_pass") or imported.get("project_id") != 1 or state.get("task_id") != 2:
        raise ValueError("CVAT project/task/round-trip baseline mismatch")
    baseline_xml = folder / "eval_roundtrip.xml"
    baseline_hash = sha256(baseline_xml)
    if baseline_hash != state.get("export_xml_sha256"):
        raise ValueError("CVAT baseline XML SHA-256 mismatch")

    review = json.loads(manifest_path.read_text(encoding="utf-8"))
    if review.get("schema") != "a73-human-review-v1" or review.get("task_id") != state["task_id"]:
        raise ValueError("Review manifest schema/task_id mismatch")
    if review.get("status") != "human_reviewed":
        raise ValueError("Review manifest must be human_reviewed")
    if not str(review.get("reviewed_by", "")).strip():
        raise ValueError("Review manifest needs reviewed_by")
    if review.get("reviewed_frames") != expected_count:
        raise ValueError("Review manifest reviewed_frames mismatch")
    export_hash = sha256(xml)
    if review.get("annotation_sha256") != export_hash:
        raise ValueError("Review manifest SHA-256 does not match export XML")
    if export_hash == baseline_hash:
        raise ValueError("Export is unchanged pseudo baseline, not human ground truth")

    map_rows = read_csv(folder / "cvat_frame_map.csv")
    eval_paths = {item["frame_file"] for item in split}
    names = [row["cvat_name"] for row in map_rows if row["frame_file"] in eval_paths]
    if len(names) != expected_count or len(set(names)) != expected_count:
        raise ValueError("CVAT frame map count/uniqueness mismatch")
    expected_names = set(names)
    baseline = _images(baseline_xml)
    actual = _images(xml)
    if set(baseline) != expected_names or set(actual) != expected_names:
        raise ValueError("CVAT export image names do not match frozen eval split")

    counts: Counter[str] = Counter()
    for name, image in actual.items():
        width, height = int(image.attrib["width"]), int(image.attrib["height"])
        if width <= 0 or height <= 0 or (width, height) != (
            int(baseline[name].attrib["width"]), int(baseline[name].attrib["height"])
        ):
            raise ValueError(f"CVAT image dimensions changed: {name}")
        for shape in image:
            if shape.tag not in ("box", "polyline"):
                raise ValueError(f"Unsupported CVAT shape {shape.tag}: {name}")
            label = shape.get("label")
            if (shape.tag == "box" and label not in BDD_CLASSES) or (
                shape.tag == "polyline" and label != "lane_marking"
            ):
                raise ValueError(f"Unknown label/shape combination: {label} {shape.tag}")
            attrs = _attributes(shape)
            if attrs.get("reviewed") != "true":
                raise ValueError(f"Shape not reviewed: {name} {label}")
            if shape.tag == "polyline":
                for key, allowed in LANE_VALUES.items():
                    if attrs.get(key) not in allowed:
                        raise ValueError(f"Invalid lane attribute {key}={attrs.get(key)!r}: {name}")
            _coords(shape, width, height)
            counts[shape.tag] += 1
    return {"status": "ready_for_eval", "task_id": state["task_id"],
            "images": len(actual), "boxes": counts["box"], "polylines": counts["polyline"],
            "annotation_sha256": export_hash, "reviewed_by": review["reviewed_by"],
            "note": "Human attestation; machine preflight cannot establish annotation quality"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--gt-xml", required=True, type=Path)
    parser.add_argument("--review-manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval-out", type=Path, help="Run lane/marking evaluation only after preflight PASS")
    args = parser.parse_args()
    report = validate_export(args.artifacts, args.gt_xml, args.review_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.eval_out:
        result = evaluate(args.artifacts, args.gt_xml, args.review_manifest)
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        args.eval_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "images": report["images"],
                      "eval_out": str(args.eval_out) if args.eval_out else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
