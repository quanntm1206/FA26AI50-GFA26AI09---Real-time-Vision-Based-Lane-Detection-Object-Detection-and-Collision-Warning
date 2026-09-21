"""Select a deterministic machine-only provisional Lane Legal manifest."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


SPLITS = ("train", "val", "test")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"manifest line {line_number} must be an object")
            rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
    selection = row.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError(f"candidate {row.get('image_id')} is missing selection evidence")
    reasons = selection.get("quality_reasons", [])
    if not isinstance(reasons, list):
        raise ValueError(f"candidate {row.get('image_id')} has invalid quality_reasons")
    return (
        -int(bool(reasons)),
        float(selection.get("model_mean_confidence", 0.0)),
        float(selection.get("lane_visibility_score", 0.0)),
        float(selection.get("sharpness", 0.0)),
        str(row.get("source_member", "")),
    )


def select_machine_screened_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    targets: Mapping[str, int],
    agent_id: str,
) -> dict[str, Any]:
    source = Path(manifest_path)
    output = Path(output_path)
    if not agent_id.strip():
        raise ValueError("agent_id is required")
    expected = {split: int(targets[split]) for split in SPLITS}
    if any(value <= 0 for value in expected.values()):
        raise ValueError("target counts must be positive")

    rows = _read_jsonl(source)
    ids: set[str] = set()
    cluster_splits: defaultdict[str, set[str]] = defaultdict(set)
    by_split: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        image_id = row.get("image_id")
        split = row.get("proposed_split")
        cluster = row.get("scene_cluster")
        if not isinstance(image_id, str) or not image_id or image_id in ids:
            raise ValueError("candidate image_id values must be non-empty and unique")
        ids.add(image_id)
        if split not in SPLITS:
            raise ValueError(f"candidate {image_id} has invalid proposed_split")
        if not isinstance(cluster, str) or not cluster:
            raise ValueError(f"candidate {image_id} is missing scene_cluster")
        cluster_splits[cluster].add(split)
        by_split[split].append(row)
    overlaps = {key: sorted(value) for key, value in cluster_splits.items() if len(value) > 1}
    if overlaps:
        raise ValueError(f"scene clusters cross proposed splits: {overlaps}")

    selected: list[dict[str, Any]] = []
    for split in SPLITS:
        candidates = sorted(by_split[split], key=_rank, reverse=True)
        if len(candidates) < expected[split]:
            raise ValueError(f"not enough {split} candidates: {len(candidates)} < {expected[split]}")
        for rank, row in enumerate(candidates[: expected[split]], start=1):
            machine_evidence = {
                "agent_id": agent_id,
                "policy": "quality-rank-v1",
                "rank_within_split": rank,
                "source_screening_status": row.get("screening_status"),
                "human_verified": False,
            }
            selected.append(
                {
                    **row,
                    "split": split,
                    "screening_status": "machine_approved",
                    "screening_reason": "selected by deterministic quality rank for provisional release",
                    "annotation_status": "machine_pending",
                    "machine_screening": machine_evidence,
                }
            )

    selected.sort(key=lambda row: (SPLITS.index(row["proposed_split"]), row["source_member"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected),
        encoding="utf-8",
    )
    counts = Counter(row["proposed_split"] for row in selected)
    return {
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "source_manifest": str(source.resolve()),
        "output_manifest": str(output.resolve()),
        "output_sha256": _sha256(output),
        "agent_id": agent_id,
        "selected_counts": {split: counts[split] for split in sorted(SPLITS)},
        "selection_policy": "quality-rank-v1",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--agent-id", default="codex-lane-screen-v1")
    parser.add_argument("--train", type=int, default=700)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--test", type=int, default=150)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = select_machine_screened_manifest(
        args.manifest,
        args.output,
        targets={"train": args.train, "val": args.val, "test": args.test},
        agent_id=args.agent_id,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
