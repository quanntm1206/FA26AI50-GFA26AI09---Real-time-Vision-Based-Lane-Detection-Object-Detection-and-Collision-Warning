"""Validate Vietnam P.121 JSONL manifests before training or evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SPLITS = ("train", "val", "test")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error(errors: list[dict[str, Any]], code: str, message: str, **context: Any) -> None:
    errors.append({"code": code, "message": message, **context})


def _load_jsonl(path: Path, split: str, errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        _error(errors, "manifest_missing", "manifest file does not exist", split=split, path=str(path))
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            _error(
                errors,
                "invalid_json",
                f"invalid JSONL record: {exc.msg}",
                split=split,
                line=line_number,
            )
            continue
        if not isinstance(value, dict):
            _error(errors, "invalid_record", "record must be a JSON object", split=split, line=line_number)
            continue
        value["_line"] = line_number
        rows.append(value)
    return rows


def _safe_image_path(data_root: Path, raw_path: Any) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    root = data_root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_instance(
    instance: Any,
    *,
    width: int,
    height: int,
    split: str,
    image_id: str,
    index: int,
    errors: list[dict[str, Any]],
) -> bool:
    context = {"split": split, "image_id": image_id, "instance": index}
    if not isinstance(instance, dict):
        _error(errors, "invalid_instance", "instance must be an object", **context)
        return False
    bbox = instance.get("bbox_xyxy")
    valid_bbox = (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(_valid_number(value) for value in bbox)
        and 0 <= bbox[0] < bbox[2] <= width
        and 0 <= bbox[1] < bbox[3] <= height
    )
    if not valid_bbox:
        _error(errors, "invalid_bbox", "bbox_xyxy must be within the declared image size", **context)
    if instance.get("sign_type") != "P.121":
        _error(errors, "invalid_sign_type", "sign_type must be P.121", **context)

    legible = instance.get("value_legible")
    distance = instance.get("distance_value_m")
    if not isinstance(legible, bool):
        _error(errors, "invalid_value_legible", "value_legible must be boolean", **context)
    elif legible and not (isinstance(distance, int) and not isinstance(distance, bool) and distance > 0):
        _error(errors, "legible_without_value", "legible sign requires a positive integer distance", **context)
    elif not legible and distance is not None:
        _error(errors, "illegible_with_value", "illegible sign must use distance_value_m=null", **context)

    for field in ("occluded", "truncated"):
        if not isinstance(instance.get(field), bool):
            _error(errors, "invalid_boolean", f"{field} must be boolean", field=field, **context)
    if not isinstance(instance.get("annotator_id"), str) or not instance["annotator_id"].strip():
        _error(errors, "missing_annotator", "annotator_id is required", **context)
    if split in {"val", "test"} and instance.get("review_status") != "approved":
        _error(errors, "evaluation_not_approved", "validation/test instances require approved review", **context)
    return bool(legible and isinstance(distance, int) and not isinstance(distance, bool) and distance > 0)


def validate_p121_manifests(
    manifests: Mapping[str, Path],
    *,
    data_root: Path,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Return a deterministic validation report for one or more split manifests."""

    errors: list[dict[str, Any]] = []
    images_by_split: Counter[str] = Counter()
    qualified_by_split: Counter[str] = Counter()
    hashes: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    groups: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    image_ids: set[str] = set()

    for split in sorted(manifests):
        if split not in SPLITS:
            _error(errors, "invalid_split", "unsupported split", split=split)
            continue
        for row in _load_jsonl(Path(manifests[split]), split, errors):
            line = row.pop("_line")
            image_id = row.get("image_id")
            context = {"split": split, "line": line, "image_id": image_id}
            if not isinstance(image_id, str) or not image_id.strip():
                _error(errors, "missing_image_id", "image_id is required", **context)
                image_id = f"{split}:line-{line}"
            elif image_id in image_ids:
                _error(errors, "duplicate_image_id", "image_id must be globally unique", **context)
            image_ids.add(image_id)

            if row.get("split") != split:
                _error(errors, "split_mismatch", "record split does not match manifest", **context)

            width = row.get("width")
            height = row.get("height")
            if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
                _error(errors, "invalid_dimensions", "width must be a positive integer", **context)
                width = 0
            if not isinstance(height, int) or isinstance(height, bool) or height <= 0:
                _error(errors, "invalid_dimensions", "height must be a positive integer", **context)
                height = 0

            image_path = _safe_image_path(data_root, row.get("image_path"))
            if image_path is None:
                _error(errors, "unsafe_image_path", "image_path must be relative and stay inside data_root", **context)
            elif not image_path.is_file():
                _error(errors, "image_missing", "image file does not exist", path=str(image_path), **context)

            expected_hash = row.get("image_sha256")
            if not isinstance(expected_hash, str) or not SHA256_PATTERN.fullmatch(expected_hash):
                _error(errors, "invalid_sha256", "image_sha256 must contain 64 hexadecimal characters", **context)
            else:
                normalized_hash = expected_hash.lower()
                hashes[normalized_hash].append((split, image_id))
                if image_path is not None and image_path.is_file() and _sha256_file(image_path) != normalized_hash:
                    _error(errors, "hash_mismatch", "image content does not match image_sha256", **context)

            provenance = row.get("provenance")
            if not isinstance(provenance, dict):
                _error(errors, "missing_provenance", "provenance object is required", **context)
                provenance = {}
            source_type = provenance.get("source_type")
            if source_type not in {"real", "synthetic"}:
                _error(errors, "invalid_source_type", "source_type must be real or synthetic", **context)
            if source_type == "synthetic" and split != "train":
                _error(errors, "synthetic_outside_train", "synthetic images are allowed only in train", **context)
            if split in {"val", "test"} and source_type != "real":
                _error(errors, "evaluation_not_real", "validation/test images must be real", **context)
            if provenance.get("license_or_consent") != "approved":
                _error(errors, "provenance_not_approved", "license_or_consent must be approved", **context)
            source_id = provenance.get("source_id")
            location_group = provenance.get("location_group")
            if not isinstance(source_id, str) or not source_id.strip():
                _error(errors, "missing_source_id", "source_id is required", **context)
            if not isinstance(location_group, str) or not location_group.strip():
                _error(errors, "missing_location_group", "location_group is required", **context)
            if isinstance(source_id, str) and source_id.strip() and isinstance(location_group, str) and location_group.strip():
                groups[(source_id, location_group)].add(split)

            instances = row.get("instances")
            numeric_instances = 0
            if not isinstance(instances, list) or not instances:
                _error(errors, "missing_instances", "instances must be a non-empty list", **context)
                instances = []
            for index, instance in enumerate(instances):
                if _validate_instance(
                    instance,
                    width=width,
                    height=height,
                    split=split,
                    image_id=image_id,
                    index=index,
                    errors=errors,
                ):
                    numeric_instances += 1
            if split in {"val", "test"} and numeric_instances != len(instances):
                _error(
                    errors,
                    "non_numeric_evaluation_image",
                    "every validation/test P.121 instance must have a readable numeric value",
                    **context,
                )
            images_by_split[split] += 1
            if instances and numeric_instances == len(instances):
                qualified_by_split[split] += 1

    for digest, occurrences in sorted(hashes.items()):
        if len(occurrences) > 1:
            _error(
                errors,
                "duplicate_image_content",
                "the same image content appears more than once",
                image_sha256=digest,
                occurrences=[{"split": split, "image_id": image_id} for split, image_id in occurrences],
            )
    for (source_id, location_group), splits in sorted(groups.items()):
        if len(splits) > 1:
            _error(
                errors,
                "group_split_leakage",
                "source/location group appears in multiple splits",
                source_id=source_id,
                location_group=location_group,
                splits=sorted(splits),
            )

    for split, expected in sorted((expected_counts or {}).items()):
        if split not in SPLITS or not isinstance(expected, int) or isinstance(expected, bool) or expected < 0:
            _error(errors, "invalid_expected_count", "expected count must be a non-negative integer", split=split)
        elif images_by_split[split] != expected:
            _error(
                errors,
                "count_mismatch",
                "manifest image count does not match the required target",
                split=split,
                expected=expected,
                actual=images_by_split[split],
            )

    errors.sort(key=lambda item: (item["code"], str(item.get("split", "")), str(item.get("image_id", ""))))
    return {
        "valid": not errors,
        "summary": {
            "images_by_split": dict(sorted(images_by_split.items())),
            "qualified_numeric_images_by_split": dict(sorted(qualified_by_split.items())),
            "error_count": len(errors),
        },
        "errors": errors,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=Path, help=f"{split} JSONL manifest")
        parser.add_argument(f"--expected-{split}", type=int, help=f"required {split} image count")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    manifests = {split: getattr(args, split) for split in SPLITS if getattr(args, split) is not None}
    if not manifests:
        raise SystemExit("provide at least one of --train, --val, or --test")
    expected_counts = {
        split: getattr(args, f"expected_{split}")
        for split in SPLITS
        if getattr(args, f"expected_{split}") is not None
    }
    report = validate_p121_manifests(
        manifests,
        data_root=args.data_root,
        expected_counts=expected_counts,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
