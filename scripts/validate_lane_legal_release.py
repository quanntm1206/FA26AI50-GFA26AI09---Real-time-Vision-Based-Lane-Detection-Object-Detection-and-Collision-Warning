"""Fail-closed release gate for canonical Lane Legal data and human QA evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

if __package__:
    from scripts.validate_lane_legal_dataset import validate_lane_legal_dataset
else:
    from validate_lane_legal_dataset import validate_lane_legal_dataset


SPLITS = ("train", "val", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_splits(path: Path) -> dict[str, str]:
    indexed: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        image_id = row.get("image_id")
        split = row.get("split")
        if not isinstance(image_id, str) or split not in SPLITS:
            raise ValueError(f"manifest line {line_number} has invalid image_id or split")
        if image_id in indexed:
            raise ValueError(f"manifest contains duplicate image_id: {image_id}")
        indexed[image_id] = split
    return indexed


def validate_lane_legal_release(
    manifest_path: str | Path,
    *,
    data_root: str | Path,
    agreement_reports: Sequence[str | Path],
    expected_counts: Mapping[str, int],
    required_review_counts: Mapping[str, int],
) -> dict[str, Any]:
    manifest = Path(manifest_path)
    canonical = validate_lane_legal_dataset(manifest, data_root=data_root, expected_counts=expected_counts)
    manifest_splits = _manifest_splits(manifest) if manifest.is_file() else {}
    errors: list[dict[str, Any]] = []
    coverage = {split: set() for split in SPLITS}
    agreement_evidence: list[dict[str, Any]] = []

    if not agreement_reports:
        errors.append({"code": "agreement_missing", "message": "at least one agreement report is required"})

    for raw_path in agreement_reports:
        path = Path(raw_path)
        if not path.is_file():
            errors.append({"code": "agreement_report_missing", "path": str(path)})
            continue
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        annotators = report.get("annotators") if isinstance(report, dict) else None
        primary = annotators.get("primary") if isinstance(annotators, dict) else None
        reviewer = annotators.get("reviewer") if isinstance(annotators, dict) else None
        queue = report.get("adjudication_queue") if isinstance(report, dict) else None
        passed = report.get("pass") is True if isinstance(report, dict) else False
        if not primary or not reviewer or primary == reviewer:
            errors.append({"code": "annotator_independence", "path": str(path)})
        if not isinstance(queue, list) or queue:
            errors.append({"code": "adjudication_unresolved", "path": str(path)})
        if not passed:
            errors.append({"code": "agreement_failed", "path": str(path)})

        reviewed = report.get("reviewed_image_ids_by_split") if isinstance(report, dict) else None
        if not isinstance(reviewed, dict):
            errors.append({"code": "agreement_coverage_missing", "path": str(path)})
        else:
            for split, image_ids in reviewed.items():
                if split not in SPLITS or not isinstance(image_ids, list):
                    errors.append({"code": "agreement_coverage_invalid", "path": str(path), "split": split})
                    continue
                for image_id in image_ids:
                    if not isinstance(image_id, str) or manifest_splits.get(image_id) != split:
                        errors.append(
                            {
                                "code": "agreement_image_invalid",
                                "path": str(path),
                                "split": split,
                                "image_id": image_id,
                            }
                        )
                        continue
                    coverage[split].add(image_id)
        agreement_evidence.append(
            {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
                "pass": passed,
                "primary": primary,
                "reviewer": reviewer,
            }
        )

    review_coverage = {split: len(coverage[split]) for split in SPLITS}
    for split in SPLITS:
        required = int(required_review_counts.get(split, 0))
        if review_coverage[split] < required:
            errors.append(
                {
                    "code": "review_coverage",
                    "split": split,
                    "required": required,
                    "actual": review_coverage[split],
                }
            )

    errors.sort(key=lambda item: (item["code"], str(item.get("path", "")), str(item.get("split", ""))))
    return {
        "pass": canonical.get("valid") is True and not errors,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": _sha256(manifest) if manifest.is_file() else None,
        "expected_counts": {split: int(expected_counts.get(split, 0)) for split in SPLITS},
        "required_review_counts": {split: int(required_review_counts.get(split, 0)) for split in SPLITS},
        "review_coverage": dict(sorted(review_coverage.items())),
        "canonical_validation": canonical,
        "agreement_evidence": agreement_evidence,
        "errors": errors,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--agreement-report", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-train", type=int, default=700)
    parser.add_argument("--expected-val", type=int, default=150)
    parser.add_argument("--expected-test", type=int, default=150)
    parser.add_argument("--reviewed-train", type=int, default=140)
    parser.add_argument("--reviewed-val", type=int, default=150)
    parser.add_argument("--reviewed-test", type=int, default=150)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    expected = {split: getattr(args, f"expected_{split}") for split in SPLITS}
    required = {split: getattr(args, f"reviewed_{split}") for split in SPLITS}
    report = validate_lane_legal_release(
        args.manifest,
        data_root=args.data_root,
        agreement_reports=args.agreement_report,
        expected_counts=expected,
        required_review_counts=required,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pass": report["pass"], "review_coverage": report["review_coverage"], "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
