"""Validate canonical Vietnam Lane Legal JSONL without changing source data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from adas_baselines.lane.legal import LaneLegalFrame, LaneLegalValidationError, derive_legal_decision


SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
SPLITS = {"train", "val", "test"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error(errors: list[dict[str, Any]], code: str, message: str, **context: Any) -> None:
    errors.append({"code": code, "message": message, **context})


def _safe_image_path(data_root: Path, raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    resolved = (data_root / relative).resolve()
    try:
        resolved.relative_to(data_root.resolve())
    except ValueError:
        return None
    return resolved


def validate_lane_legal_dataset(
    manifest_path: str | Path,
    *,
    data_root: str | Path,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    manifest = Path(manifest_path)
    root = Path(data_root)
    if not manifest.is_file():
        return {"valid": False, "summary": {}, "errors": [{"code": "manifest_missing", "message": str(manifest)}]}

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            _error(errors, "invalid_json", error.msg, line=line_number)
            continue
        if not isinstance(value, dict):
            _error(errors, "invalid_record", "record must be an object", line=line_number)
            continue
        value["_line"] = line_number
        records.append(value)

    ids: set[str] = set()
    hashes: dict[str, str] = {}
    cluster_splits: defaultdict[str, set[str]] = defaultdict(set)
    source_splits: defaultdict[str, set[str]] = defaultdict(set)
    approved = Counter()
    warning_types = Counter()

    for row in records:
        line = row["_line"]
        image_id = row.get("image_id")
        split = row.get("split")
        context = {"line": line, "image_id": image_id, "split": split}
        if not isinstance(image_id, str) or not image_id.strip():
            _error(errors, "invalid_image_id", "image_id must be a non-empty string", **context)
            continue
        if image_id in ids:
            _error(errors, "duplicate_image_id", "image_id appears more than once", **context)
        ids.add(image_id)
        if split not in SPLITS:
            _error(errors, "invalid_split", "split must be train, val or test", **context)
            continue
        image = _safe_image_path(root, row.get("image_path"))
        if image is None or not image.is_file():
            _error(errors, "image_missing", "image_path is unsafe or missing", **context)
        digest = row.get("image_sha256")
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            _error(errors, "invalid_sha256", "image_sha256 must contain 64 hexadecimal characters", **context)
        elif image is not None and image.is_file():
            actual = _sha256(image)
            if actual.lower() != digest.lower():
                _error(errors, "hash_mismatch", "image content does not match image_sha256", **context)
            if actual in hashes and hashes[actual] != split:
                _error(errors, "exact_duplicate_leakage", "identical image content appears across splits", **context)
            hashes[actual] = split

        provenance = row.get("provenance")
        if not isinstance(provenance, dict) or provenance.get("license_or_consent") != "approved":
            _error(errors, "provenance_unapproved", "license_or_consent must be approved", **context)
        else:
            source_id = provenance.get("source_id")
            if isinstance(source_id, str):
                source_splits[source_id].add(split)
        cluster = row.get("scene_cluster")
        if not isinstance(cluster, str) or not cluster.strip():
            _error(errors, "scene_cluster_missing", "scene_cluster is required", **context)
        else:
            cluster_splits[cluster].add(split)

        status = row.get("annotation_status")
        if status not in {"pending", "approved", "rejected"}:
            _error(errors, "invalid_annotation_status", "annotation_status is invalid", **context)
            continue
        if status != "approved":
            continue
        approved[split] += 1
        frame_payload = {
            "frame_id": image_id,
            "width": row.get("width"),
            "height": row.get("height"),
            "markings": row.get("markings", []),
            "boundary_groups": row.get("boundary_groups", []),
        }
        try:
            frame = LaneLegalFrame.from_dict(frame_payload)
            marking_by_id = {item.marking_id: item for item in frame.markings}
            for group in frame.boundary_groups:
                warning_types[derive_legal_decision(frame.frame_id, group, marking_by_id).warning_type] += 1
            if any(marking.review_status != "approved" for marking in frame.markings):
                _error(errors, "unapproved_marking", "approved frame contains non-approved marking", **context)
        except LaneLegalValidationError as error:
            _error(errors, "annotation_schema", str(error), **context)

    for cluster, splits in cluster_splits.items():
        if len(splits) > 1:
            _error(errors, "scene_cluster_leakage", "scene cluster appears across splits", scene_cluster=cluster, splits=sorted(splits))
    for source_id, splits in source_splits.items():
        if len(splits) > 1:
            _error(errors, "source_leakage", "source_id appears across splits", source_id=source_id, splits=sorted(splits))
    for split, expected in (expected_counts or {}).items():
        if approved[split] != expected:
            _error(errors, "count_mismatch", "approved split count does not match expectation", split=split, expected=expected, actual=approved[split])

    errors.sort(key=lambda item: (item["code"], str(item.get("image_id", "")), int(item.get("line", 0))))
    return {
        "valid": not errors,
        "summary": {
            "records": len(records),
            "approved_by_split": dict(sorted(approved.items())),
            "warning_types": dict(sorted(warning_types.items())),
            "scene_clusters": len(cluster_splits),
            "error_count": len(errors),
        },
        "errors": errors,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--expected-val", type=int)
    parser.add_argument("--expected-test", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    expected = {
        split: getattr(args, f"expected_{split}")
        for split in ("train", "val", "test")
        if getattr(args, f"expected_{split}") is not None
    }
    report = validate_lane_legal_dataset(args.manifest, data_root=args.data_root, expected_counts=expected)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

