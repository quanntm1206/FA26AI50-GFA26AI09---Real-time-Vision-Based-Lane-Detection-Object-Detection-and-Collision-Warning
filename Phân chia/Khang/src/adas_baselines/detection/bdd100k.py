"""Deterministic BDD100K detection JSON to YOLO label conversion.

LOCKED FOR FAIR COMPARISON: do not change class order, split-safety checks, or
coordinate conversion locally. Propose such changes to the whole team first.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping


BDD100K_CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
)
BDD100K_CLASS_TO_ID = {name: index for index, name in enumerate(BDD100K_CLASSES)}


@dataclass(frozen=True, slots=True)
class ConversionResult:
    labels_dir: Path
    manifest_path: Path
    report_path: Path


def validate_disjoint_manifests(manifests: Mapping[str, str | Path]) -> None:
    """Reject image membership overlap between generated dataset splits."""
    if not isinstance(manifests, Mapping) or len(manifests) < 2:
        raise ValueError("at least two named split manifests are required")
    owners: dict[str, tuple[str, str]] = {}
    for split, manifest_path in sorted(manifests.items()):
        if not isinstance(split, str) or not split.strip():
            raise ValueError("split names must be non-empty strings")
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        images = payload.get("images") if isinstance(payload, Mapping) else None
        if not isinstance(images, list):
            raise ValueError(f"manifest for split {split!r} must contain an images array")
        for entry in images:
            if not isinstance(entry, Mapping):
                raise ValueError(f"manifest for split {split!r} contains an invalid image entry")
            relative = _safe_relative_name(entry.get("image")).as_posix()
            key = relative.casefold()
            if key in owners and owners[key][0] != split:
                previous_split, previous_name = owners[key]
                raise ValueError(
                    f"data leakage: image {previous_name} occurs in both {previous_split} and {split}"
                )
            owners[key] = (split, relative)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _safe_relative_name(value: Any) -> PurePosixPath:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("BDD100K record name must be a non-empty string")
    name = PurePosixPath(value.replace("\\", "/"))
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"BDD100K image name must be relative: {value!r}")
    return name


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _convert_box(
    box: Any,
    *,
    width: int,
    height: int,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    if not isinstance(box, Mapping):
        return None, False
    values = [_finite_number(box.get(key)) for key in ("x1", "y1", "x2", "y2")]
    if any(value is None for value in values):
        return None, False
    x1, y1, x2, y2 = (float(value) for value in values)
    clipped = (
        min(max(x1, 0.0), float(width)),
        min(max(y1, 0.0), float(height)),
        min(max(x2, 0.0), float(width)),
        min(max(y2, 0.0), float(height)),
    )
    was_clipped = clipped != (x1, y1, x2, y2)
    x1, y1, x2, y2 = clipped
    if x2 <= x1 or y2 <= y1:
        return None, was_clipped
    return (
        ((x1 + x2) / 2.0) / width,
        ((y1 + y2) / 2.0) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ), was_clipped


def _load_records(path: Path) -> list[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(not isinstance(record, Mapping) for record in payload):
        raise ValueError("BDD100K annotations must be a JSON array of objects")
    return payload


def convert_bdd100k_json(
    annotations_path: str | Path,
    image_root: str | Path,
    output_root: str | Path,
    *,
    image_size: tuple[int, int] = (1280, 720),
) -> ConversionResult:
    """Write YOLO labels plus deterministic metadata without copying source images."""
    annotations_path = Path(annotations_path)
    image_root = Path(image_root)
    output_root = Path(output_root)
    width, height = image_size
    if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
        raise ValueError("image_size must contain positive width and height")

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"use a fresh output directory to avoid stale label leakage: {output_root}")

    records_by_name: dict[str, Mapping[str, Any]] = {}
    labels_by_path: dict[str, str] = {}
    for record in _load_records(annotations_path):
        name = _safe_relative_name(record.get("name")).as_posix()
        if name in records_by_name:
            raise ValueError(f"duplicate BDD100K image record: {name}")
        label_name = PurePosixPath(name).with_suffix(".txt").as_posix()
        if label_name in labels_by_path:
            raise ValueError(
                f"images {labels_by_path[label_name]!r} and {name!r} map to the same YOLO label: {label_name}"
            )
        records_by_name[name] = record
        labels_by_path[label_name] = name

    labels_dir = output_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    missing_images: list[str] = []
    images: list[dict[str, Any]] = []
    clipped_boxes = rejected_boxes = ignored_labels = 0

    for name in sorted(records_by_name):
        record = records_by_name[name]
        relative_image = Path(*PurePosixPath(name).parts)
        if not (image_root / relative_image).is_file():
            missing_images.append(name)
            continue
        labels = record.get("labels", [])
        if not isinstance(labels, list):
            raise ValueError(f"labels must be an array for image {name}")
        converted: list[tuple[int, float, float, float, float]] = []
        for label in labels:
            if not isinstance(label, Mapping):
                rejected_boxes += 1
                continue
            category = label.get("category")
            if category not in BDD100K_CLASS_TO_ID:
                ignored_labels += 1
                continue
            normalized, was_clipped = _convert_box(label.get("box2d"), width=width, height=height)
            if normalized is None:
                rejected_boxes += 1
                continue
            clipped_boxes += int(was_clipped)
            converted.append((BDD100K_CLASS_TO_ID[category], *normalized))
        converted.sort()
        label_relative = relative_image.with_suffix(".txt")
        label_path = labels_dir / label_relative
        label_path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(
            f"{class_id} {cx:.6f} {cy:.6f} {box_width:.6f} {box_height:.6f}\n"
            for class_id, cx, cy, box_width, box_height in converted
        )
        label_path.write_text(content, encoding="utf-8", newline="\n")
        images.append(
            {
                "box_count": len(converted),
                "image": name,
                "label": (PurePosixPath("labels") / PurePosixPath(label_relative.as_posix())).as_posix(),
            }
        )

    manifest_path = output_root / "manifest.json"
    report_path = output_root / "report.json"
    _write_json(
        manifest_path,
        {
            "classes": list(BDD100K_CLASSES),
            "image_size": {"height": height, "width": width},
            "images": images,
            "schema_version": 1,
        },
    )
    _write_json(
        report_path,
        {
            "clipped_boxes": clipped_boxes,
            "converted_images": len(images),
            "ignored_labels": ignored_labels,
            "missing_images": missing_images,
            "rejected_boxes": rejected_boxes,
        },
    )
    return ConversionResult(labels_dir, manifest_path, report_path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = convert_bdd100k_json(
        args.annotations,
        args.image_root,
        args.output_root,
        image_size=(args.width, args.height),
    )
    print(result.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
