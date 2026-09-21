"""Validate and receipt a machine-reviewed provisional Lane Legal release."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from adas_baselines.lane.legal import LaneLegalFrame, LaneLegalValidationError


SPLITS = ("train", "val", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_valid(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("model_id"), str)
        and bool(value["model_id"])
        and isinstance(value.get("repository_revision"), str)
        and bool(value["repository_revision"])
        and isinstance(value.get("checkpoint_sha256"), str)
        and len(value["checkpoint_sha256"]) == 64
    )


def validate_machine_provisional_release(
    manifest_path: str | Path,
    *,
    data_root: str | Path,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    manifest, root = Path(manifest_path), Path(data_root)
    targets = {split: int((expected_counts or {"train": 700, "val": 150, "test": 150})[split]) for split in SPLITS}
    errors: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    geometry_sources: Counter[str] = Counter()
    quality_tiers: Counter[str] = Counter()
    cluster_splits: defaultdict[str, set[str]] = defaultdict(set)
    seen: set[str] = set()
    marking_count = 0
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for line_number, row in enumerate(rows, start=1):
        image_id = row.get("image_id")
        context = {"line": line_number, "image_id": image_id}
        if not isinstance(image_id, str) or not image_id or image_id in seen:
            errors.append({"code": "image_id", "message": "image_id must be non-empty and unique", **context})
            continue
        seen.add(image_id)
        split = row.get("proposed_split")
        if split not in SPLITS:
            errors.append({"code": "split", "message": "proposed_split is invalid", **context})
            continue
        counts[split] += 1
        cluster = row.get("scene_cluster")
        if isinstance(cluster, str) and cluster:
            cluster_splits[cluster].add(split)
        else:
            errors.append({"code": "scene_cluster", "message": "scene_cluster is required", **context})
        if row.get("screening_status") != "machine_approved" or row.get("annotation_status") != "machine_provisional":
            errors.append({"code": "status", "message": "machine provisional statuses are required", **context})
        screening = row.get("machine_screening")
        if not isinstance(screening, dict) or screening.get("human_verified") is not False:
            errors.append({"code": "screening_provenance", "message": "machine screening provenance is required", **context})
        if "human_decision" in row or "reviewer_id" in row or row.get("screening_reviewer_id"):
            errors.append({"code": "false_human_evidence", "message": "machine release cannot contain human approval evidence", **context})
        annotation = row.get("machine_annotation")
        if not isinstance(annotation, dict) or annotation.get("human_verified") is not False:
            errors.append({"code": "annotation_provenance", "message": "machine annotation provenance is required", **context})
            continue
        primary, review = annotation.get("primary_model"), annotation.get("review_model")
        if not _model_valid(primary) or not _model_valid(review) or primary["model_id"] == review["model_id"]:
            errors.append({"code": "model_provenance", "message": "two distinct pinned model provenances are required", **context})
        sources = annotation.get("geometry_sources")
        if not isinstance(sources, list):
            errors.append({"code": "geometry_sources", "message": "geometry_sources must be an array", **context})
        else:
            geometry_sources.update(str(value) for value in sources)
        quality_tier = annotation.get("quality_tier")
        training_eligible = annotation.get("training_eligible")
        if quality_tier not in {"high", "medium", "low", "unresolved"} or type(training_eligible) is not bool:
            errors.append({"code": "quality_tier", "message": "machine quality tier and eligibility are required", **context})
        else:
            quality_tiers[quality_tier] += 1
            if training_eligible != (quality_tier in {"high", "medium"}):
                errors.append({"code": "training_eligibility", "message": "training eligibility conflicts with quality tier", **context})
        relative = row.get("image_path")
        if not isinstance(relative, str):
            errors.append({"code": "image_path", "message": "image_path is required", **context})
        else:
            path = (root / relative).resolve()
            try:
                path.relative_to(root.resolve())
            except ValueError:
                errors.append({"code": "unsafe_path", "message": "image_path escapes data root", **context})
            else:
                if not path.is_file():
                    errors.append({"code": "missing_image", "message": "image file is missing", **context})
        try:
            frame = LaneLegalFrame.from_dict(
                {
                    "frame_id": image_id,
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "markings": row.get("markings"),
                    "boundary_groups": row.get("boundary_groups"),
                }
            )
            marking_count += len(frame.markings)
            if any(marking.review_status != "pending" for marking in frame.markings):
                errors.append({"code": "machine_review_status", "message": "machine markings must remain pending", **context})
        except LaneLegalValidationError as error:
            errors.append({"code": "annotation_schema", "message": str(error), **context})

    actual = {split: counts[split] for split in sorted(SPLITS)}
    expected = {split: targets[split] for split in sorted(SPLITS)}
    if actual != expected:
        errors.append({"code": "counts", "message": f"counts {actual} do not match targets {expected}"})
    overlaps = {cluster: sorted(splits) for cluster, splits in cluster_splits.items() if len(splits) > 1}
    if overlaps:
        errors.append({"code": "scene_leakage", "message": "scene clusters cross splits", "clusters": overlaps})
    return {
        "pass": not errors,
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": _sha256(manifest),
        "counts": actual,
        "images": len(rows),
        "markings": marking_count,
        "geometry_sources": dict(sorted(geometry_sources.items())),
        "quality_tiers": dict(sorted(quality_tiers.items())),
        "training_eligible_images": quality_tiers["high"] + quality_tiers["medium"],
        "errors": errors,
        "warning": "This receipt is not evidence of human screening or human annotation review.",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--train", type=int, default=700)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--test", type=int, default=150)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = validate_machine_provisional_release(
        args.manifest,
        data_root=args.data_root,
        expected_counts={"train": args.train, "val": args.val, "test": args.test},
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
