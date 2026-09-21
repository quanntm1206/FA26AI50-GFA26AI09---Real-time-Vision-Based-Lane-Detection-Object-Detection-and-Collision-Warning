"""Select a deterministic non-test pilot from low/unresolved lane annotations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tier(row: dict[str, Any]) -> str:
    return str(row.get("machine_annotation", {}).get("quality_tier", ""))


def _round_robin(rows: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("split", row.get("proposed_split", "unspecified"))), str(row.get("scene_cluster", "unknown")))
        groups[key].append(row)
    for values in groups.values():
        values.sort(key=lambda row: str(row["image_id"]))
    keys = sorted(groups, key=lambda key: ({"train": 0, "val": 1}.get(key[0], 9), key[1]))
    selected: list[dict[str, Any]] = []
    while len(selected) < limit and any(groups.values()):
        for key in keys:
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop(0))
    return selected


def select_failure_pilot(rows: Sequence[dict[str, Any]], limit: int = 50) -> list[dict[str, Any]]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    candidates = [
        row
        for row in rows
        if str(row.get("split", row.get("proposed_split", ""))).lower() not in {"test", "sealed_test"}
        and _tier(row) in {"low", "unresolved"}
    ]
    unresolved = [row for row in candidates if _tier(row) == "unresolved"]
    low = [row for row in candidates if _tier(row) == "low"]
    if len(candidates) < limit:
        raise ValueError(f"only {len(candidates)} eligible failure rows for requested limit {limit}")

    unresolved_target = min(len(unresolved), round(limit * 0.4)) if low else min(len(unresolved), limit)
    low_target = min(len(low), limit - unresolved_target)
    unresolved_target = min(len(unresolved), limit - low_target)
    selected = _round_robin(unresolved, unresolved_target)
    selected.extend(_round_robin(low, low_target))
    if len(selected) < limit:
        selected_ids = {row["image_id"] for row in selected}
        remaining = [row for row in candidates if row["image_id"] not in selected_ids]
        selected.extend(_round_robin(remaining, limit - len(selected)))
    return selected


def write_failure_pilot(
    source_manifest: str | Path,
    *,
    output_path: str | Path,
    report_path: str | Path,
    limit: int = 50,
) -> dict[str, Any]:
    source = Path(source_manifest)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    selected = select_failure_pilot(rows, limit=limit)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
    result = {
        "status": "PASS",
        "selected": len(selected),
        "source_manifest": str(source.resolve()),
        "source_manifest_sha256": _sha256(source),
        "output": str(output.resolve()),
        "output_sha256": _sha256(output),
        "counts_by_tier": dict(sorted(Counter(_tier(row) for row in selected).items())),
        "counts_by_split": dict(sorted(Counter(str(row.get("split", row.get("proposed_split"))) for row in selected).items())),
        "scene_clusters": len({str(row.get("scene_cluster")) for row in selected}),
        "sealed_test_images": sum(str(row.get("split", row.get("proposed_split", ""))).lower() in {"test", "sealed_test"} for row in selected),
        "human_verified": False,
        "release_class": "public-model-pilot/machine-provisional",
    }
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = write_failure_pilot(args.source_manifest, output_path=args.output, report_path=args.report, limit=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
