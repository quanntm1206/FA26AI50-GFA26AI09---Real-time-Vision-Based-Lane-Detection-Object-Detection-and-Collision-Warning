"""Audit downloaded MTSD and BDD100K lane annotations without changing them."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any, Iterator, Mapping, Sequence
from zipfile import ZipFile


DEFAULT_MTSD_TARGET = "regulatory--minimum-safe-distance--g1"
MTSD_SPLITS = ("train", "val", "test")
BDD_LANE_CATEGORIES = {
    "crosswalk",
    "double other",
    "double white",
    "double yellow",
    "road curb",
    "single other",
    "single white",
    "single yellow",
}


class _DatasetReader:
    def names(self) -> list[str]:
        raise NotImplementedError

    def read_text(self, name: str) -> str:
        raise NotImplementedError


class _DirectoryReader(_DatasetReader):
    def __init__(self, root: Path) -> None:
        self.root = root

    def names(self) -> list[str]:
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        )

    def read_text(self, name: str) -> str:
        return (self.root / PurePosixPath(name)).read_text(encoding="utf-8-sig")


class _ZipReader(_DatasetReader):
    def __init__(self, archive: Path) -> None:
        self.archive = ZipFile(archive)

    def names(self) -> list[str]:
        return sorted(
            info.filename
            for info in self.archive.infolist()
            if not info.is_dir()
        )

    def read_text(self, name: str) -> str:
        return self.archive.read(name).decode("utf-8-sig")

    def close(self) -> None:
        self.archive.close()


@contextmanager
def _open_reader(source: Path) -> Iterator[_DatasetReader]:
    source = source.resolve()
    if source.is_dir():
        yield _DirectoryReader(source)
        return
    if source.is_file() and source.suffix.lower() == ".zip":
        reader = _ZipReader(source)
        try:
            yield reader
        finally:
            reader.close()
        return
    if source.is_file() and source.suffix.lower() == ".json":
        yield _DirectoryReader(source.parent)
        return
    raise FileNotFoundError(f"expected a directory, JSON file, or ZIP archive: {source}")


def _unique_suffix(names: Sequence[str], suffix: str) -> str:
    matches = [name for name in names if name.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one *{suffix}, found {len(matches)}")
    return matches[0]


def _split_members(reader: _DatasetReader, names: Sequence[str]) -> dict[str, str]:
    image_to_split: dict[str, str] = {}
    for split in MTSD_SPLITS:
        split_file = _unique_suffix(names, f"splits/{split}.txt")
        for raw_line in reader.read_text(split_file).splitlines():
            value = raw_line.strip()
            if not value:
                continue
            image_id = PurePosixPath(value.replace("\\", "/")).stem
            previous = image_to_split.get(image_id)
            if previous is not None and previous != split:
                raise ValueError(
                    f"split overlap for {image_id!r}: present in {previous} and {split}"
                )
            image_to_split[image_id] = split
    return image_to_split


def _valid_bbox(bbox: Mapping[str, Any], width: int, height: int) -> bool:
    try:
        xmin = float(bbox["xmin"])
        ymin = float(bbox["ymin"])
        xmax = float(bbox["xmax"])
        ymax = float(bbox["ymax"])
    except (KeyError, TypeError, ValueError):
        return False
    return 0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height


def audit_mtsd(
    source: Path,
    *,
    target_label: str = DEFAULT_MTSD_TARGET,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Count a target MTSD class using the official annotation/split shape."""

    source = Path(source)
    with _open_reader(source) as reader:
        names = reader.names()
        split_by_image = _split_members(reader, names)
        annotation_names = [
            name
            for name in names
            if "/annotations/" in f"/{name.replace('\\', '/')}" and name.lower().endswith(".json")
        ]
        if not annotation_names:
            raise ValueError("no JSON files found under an annotations directory")

        target_images_by_split: Counter[str] = Counter()
        target_instances_by_split: Counter[str] = Counter()
        invalid_target_boxes = 0
        unknown_split_images = 0
        candidates: list[dict[str, Any]] = []

        for annotation_name in annotation_names:
            document = json.loads(reader.read_text(annotation_name))
            image_id = PurePosixPath(annotation_name).stem
            width = int(document["width"])
            height = int(document["height"])
            objects = document.get("objects", [])
            target_boxes: list[dict[str, Any]] = []
            for obj in objects:
                if obj.get("label") != target_label:
                    continue
                bbox = obj.get("bbox", {})
                if not _valid_bbox(bbox, width, height):
                    invalid_target_boxes += 1
                target_boxes.append(dict(bbox))
            if not target_boxes:
                continue
            split = split_by_image.get(image_id, "unknown")
            if split == "unknown":
                unknown_split_images += 1
            target_images_by_split[split] += 1
            target_instances_by_split[split] += len(target_boxes)
            candidates.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "instance_count": len(target_boxes),
                    "width": width,
                    "height": height,
                    "bboxes_xyxy": target_boxes,
                    "annotation_path": annotation_name,
                }
            )

    summary = {
        "source": str(source.resolve()),
        "target_label": target_label,
        "annotation_files": len(annotation_names),
        "split_members": dict(sorted(Counter(split_by_image.values()).items())),
        "target_images": len(candidates),
        "target_instances": sum(row["instance_count"] for row in candidates),
        "target_images_by_split": dict(sorted(target_images_by_split.items())),
        "target_instances_by_split": dict(sorted(target_instances_by_split.items())),
        "invalid_target_boxes": invalid_target_boxes,
        "target_images_without_split": unknown_split_images,
        "numeric_value_legibility": "manual_review_required",
    }
    return summary, sorted(candidates, key=lambda row: (row["split"], row["image_id"]))


def _json_documents(
    reader: _DatasetReader, names: Sequence[str], source: Path
) -> Iterator[tuple[str, Any]]:
    if source.is_file() and source.suffix.lower() == ".json":
        selected = [source.name]
    else:
        selected = [name for name in names if name.lower().endswith(".json")]
    if not selected:
        raise ValueError("no JSON label files found")
    for name in selected:
        yield name, json.loads(reader.read_text(name))


def _split_from_path(name: str) -> str:
    parts = PurePosixPath(name.replace("\\", "/")).parts
    for split in MTSD_SPLITS:
        if split in parts:
            return split
    return "unknown"


def _iter_frames(document: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(document, list):
        for item in document:
            if isinstance(item, Mapping):
                yield item
        return
    if not isinstance(document, Mapping):
        return
    frames = document.get("frames")
    if isinstance(frames, list):
        for item in frames:
            if isinstance(item, Mapping):
                yield item
    elif "labels" in document:
        yield document


def audit_bdd_lane(source: Path) -> dict[str, Any]:
    """Audit BDD100K lane attributes without inferring legal semantics."""

    source = Path(source)
    category_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    direction_counts: Counter[str] = Counter()
    frames = 0
    frames_with_lane_labels = 0
    lane_labels = 0
    missing_style = 0
    missing_direction = 0
    explicit_ego_side_labels = 0
    explicit_crossing_allowed_labels = 0
    frames_by_split: Counter[str] = Counter()
    frames_with_lane_labels_by_split: Counter[str] = Counter()
    lane_labels_by_split: Counter[str] = Counter()

    with _open_reader(source) as reader:
        names = reader.names()
        for document_name, document in _json_documents(reader, names, source):
            split = _split_from_path(document_name)
            for frame in _iter_frames(document):
                frames += 1
                frames_by_split[split] += 1
                frame_lane_count = 0
                labels = frame.get("labels")
                if labels is None:
                    labels = frame.get("objects", [])
                for label in labels:
                    if not isinstance(label, Mapping):
                        continue
                    raw_category = str(label.get("category", "")).strip().lower()
                    category = raw_category.removeprefix("lane/")
                    attributes = label.get("attributes") or {}
                    if not isinstance(attributes, Mapping):
                        attributes = {}
                    is_lane = raw_category.startswith("lane/") or category in BDD_LANE_CATEGORIES or any(
                        key in attributes
                        for key in ("laneStyle", "laneDirection", "laneTypes")
                    )
                    if not is_lane:
                        continue
                    frame_lane_count += 1
                    lane_labels += 1
                    lane_labels_by_split[split] += 1
                    category_counts[category or "missing"] += 1
                    style = attributes.get("laneStyle", attributes.get("style"))
                    direction = attributes.get("laneDirection", attributes.get("direction"))
                    if style:
                        style_counts[str(style)] += 1
                    else:
                        missing_style += 1
                    if direction:
                        direction_counts[str(direction)] += 1
                    else:
                        missing_direction += 1
                    if "ego_side" in attributes:
                        explicit_ego_side_labels += 1
                    if "crossing_allowed" in attributes:
                        explicit_crossing_allowed_labels += 1
                if frame_lane_count:
                    frames_with_lane_labels += 1
                    frames_with_lane_labels_by_split[split] += 1

    return {
        "source": str(source.resolve()),
        "frames": frames,
        "frames_by_split": dict(sorted(frames_by_split.items())),
        "frames_with_lane_labels": frames_with_lane_labels,
        "frames_with_lane_labels_by_split": dict(
            sorted(frames_with_lane_labels_by_split.items())
        ),
        "lane_labels": lane_labels,
        "lane_labels_by_split": dict(sorted(lane_labels_by_split.items())),
        "categories": dict(sorted(category_counts.items())),
        "styles": dict(sorted(style_counts.items())),
        "directions": dict(sorted(direction_counts.items())),
        "missing_style": missing_style,
        "missing_direction": missing_direction,
        "explicit_ego_side_labels": explicit_ego_side_labels,
        "explicit_crossing_allowed_labels": explicit_crossing_allowed_labels,
        "asymmetric_solid_dashed_pair": "not_explicit_in_official_schema",
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtsd", type=Path, help="MTSD extracted root or ZIP archive")
    parser.add_argument("--bdd-lane", type=Path, help="BDD100K lane JSON, directory, or ZIP")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mtsd-target", default=DEFAULT_MTSD_TARGET)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    if args.mtsd is None and args.bdd_lane is None:
        raise SystemExit("provide --mtsd and/or --bdd-lane")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    if args.mtsd is not None:
        summary, candidates = audit_mtsd(args.mtsd, target_label=args.mtsd_target)
        _write_json(args.output_dir / "mtsd_audit.json", summary)
        with (args.output_dir / "mtsd_p121_candidates.jsonl").open("w", encoding="utf-8") as handle:
            for row in candidates:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        result["mtsd"] = summary
    if args.bdd_lane is not None:
        summary = audit_bdd_lane(args.bdd_lane)
        _write_json(args.output_dir / "bdd_lane_audit.json", summary)
        result["bdd_lane"] = summary
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
