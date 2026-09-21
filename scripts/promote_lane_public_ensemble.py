"""Promote only consensus-backed public-ensemble rows into a new manifest version."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


QUALITY_RANK = {"unresolved": 0, "low": 1, "medium": 2, "high": 3}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def _index(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {row["image_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate image_id")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tier(row: Mapping[str, Any]) -> str:
    value = row.get("machine_annotation", {}).get("quality_tier")
    if value not in QUALITY_RANK:
        raise ValueError(f"invalid quality tier for {row.get('image_id')}: {value}")
    return str(value)


def _has_human_verified_true(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            (key == "human_verified" and item is True) or _has_human_verified_true(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_has_human_verified_true(item) for item in value)
    return False


def promote_public_ensemble(
    source_manifest_path: str | Path,
    candidate_manifest_path: str | Path,
    *,
    output_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    source_file, candidate_file = Path(source_manifest_path), Path(candidate_manifest_path)
    output_file, report_file = Path(output_path), Path(report_path)
    source_rows = _read_jsonl(source_file)
    candidates = _index(_read_jsonl(candidate_file))
    source_ids = {row["image_id"] for row in source_rows}
    if not set(candidates) <= source_ids:
        raise ValueError("candidate manifest contains image IDs outside the source manifest")
    if any(row.get("proposed_split") == "test" or row.get("split") == "test" for row in candidates.values()):
        raise ValueError("candidate manifest must not contain sealed test rows")
    output_rows = []
    promoted_ids = []
    before_tiers: Counter[str] = Counter()
    after_tiers: Counter[str] = Counter()
    for source in source_rows:
        image_id = source["image_id"]
        old_tier = _tier(source)
        before_tiers[old_tier] += 1
        selected = source
        candidate = candidates.get(image_id)
        if candidate is not None:
            new_tier = _tier(candidate)
            if new_tier in {"high", "medium"} and QUALITY_RANK[new_tier] > QUALITY_RANK[old_tier]:
                machine_annotation = dict(candidate["machine_annotation"])
                machine_annotation.update(
                    {
                        "human_verified": False,
                        "previous_quality_tier": old_tier,
                        "promotion_policy": "public-ensemble-consensus-improvement-v1",
                    }
                )
                selected = {**candidate, "machine_annotation": machine_annotation}
                promoted_ids.append(image_id)
        after_tiers[_tier(selected)] += 1
        output_rows.append(selected)
    human_verified_true = sum(_has_human_verified_true(row) for row in output_rows)
    if human_verified_true:
        raise ValueError("output contains fabricated human_verified=true fields")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    result = {
        "status": "PASS",
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "source_manifest": str(source_file.resolve()),
        "source_manifest_sha256": _sha256(source_file),
        "candidate_manifest": str(candidate_file.resolve()),
        "candidate_manifest_sha256": _sha256(candidate_file),
        "output": str(output_file.resolve()),
        "output_sha256": _sha256(output_file),
        "rows": len(output_rows),
        "promoted": len(promoted_ids),
        "promoted_image_ids": promoted_ids,
        "quality_tiers_before": dict(sorted(before_tiers.items())),
        "quality_tiers_after": dict(sorted(after_tiers.items())),
        "sealed_test_rows_changed": 0,
        "human_verified_true": human_verified_true,
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = promote_public_ensemble(
        args.source_manifest,
        args.candidate_manifest,
        output_path=args.output,
        report_path=args.report,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
