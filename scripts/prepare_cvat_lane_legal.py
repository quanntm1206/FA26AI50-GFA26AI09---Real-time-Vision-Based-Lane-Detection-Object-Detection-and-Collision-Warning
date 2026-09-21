"""Build reproducible CVAT image packages for Lane Legal annotation and review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence
from zipfile import ZIP_DEFLATED, ZipFile


def _attribute(name: str, input_type: str, values: list[str], default: str) -> dict[str, Any]:
    return {
        "name": name,
        "input_type": input_type,
        "values": values,
        "default_value": default,
        "mutable": True,
    }


CVAT_LABELS: list[dict[str, Any]] = [
    {
        "name": "lane_marking",
        "type": "polyline",
        "attributes": [
            _attribute("marking_id", "text", [], ""),
            _attribute("boundary_group_id", "text", [], ""),
            _attribute("color", "select", ["unknown", "white", "yellow", "other"], "unknown"),
            _attribute("style", "select", ["unknown", "solid", "dashed"], "unknown"),
            _attribute("multiplicity", "select", ["unknown", "single", "double"], "unknown"),
            _attribute(
                "ego_relation",
                "select",
                ["other", "left_boundary", "right_boundary"],
                "other",
            ),
            _attribute("ego_side", "checkbox", ["false", "true"], "false"),
            _attribute(
                "direction_role",
                "select",
                ["unknown", "same_direction_separator", "opposite_direction_divider", "road_edge"],
                "unknown",
            ),
            _attribute("truncated", "checkbox", ["false", "true"], "false"),
            _attribute("review_status", "select", ["pending", "approved", "rejected"], "pending"),
        ],
    },
    {
        "name": "lane_marking_polygon",
        "type": "polygon",
        "attributes": [_attribute("marking_id", "text", [], "")],
    },
    {
        "name": "lane_near_edge",
        "type": "polyline",
        "attributes": [_attribute("marking_id", "text", [], "")],
    },
    {
        "name": "lane_far_edge",
        "type": "polyline",
        "attributes": [_attribute("marking_id", "text", [], "")],
    },
]


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _write_task_zip(path: Path, rows: list[dict[str, Any]], data_root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("task_manifest.jsonl", manifest_text)
        for row in rows:
            relative = Path(row["image_path"])
            source = (data_root / relative).resolve()
            source.relative_to(data_root.resolve())
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, f"images/{row['image_id']}{source.suffix.lower()}")


def prepare_cvat_packages(
    manifest_path: Path,
    data_root: Path,
    output_root: Path,
    *,
    seed: int,
    train_review_ratio: float = 0.2,
) -> dict[str, Any]:
    if not 0 <= train_review_ratio <= 1:
        raise ValueError("train_review_ratio must be between 0 and 1")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    rows = _read_manifest(manifest_path)
    by_split = {split: sorted((row for row in rows if row.get("split") == split), key=lambda row: row["image_id"]) for split in ("train", "val", "test")}
    if sum(len(items) for items in by_split.values()) != len(rows):
        raise ValueError("manifest contains unsupported or missing split values")

    rng = random.Random(seed)
    train_review_count = round(len(by_split["train"]) * train_review_ratio)
    train_review = sorted(rng.sample(by_split["train"], train_review_count), key=lambda row: row["image_id"])
    tasks = {
        "train_primary": by_split["train"],
        "train_review": train_review,
        "val_primary": by_split["val"],
        "val_review": by_split["val"],
        "test_primary": by_split["test"],
        "test_review": by_split["test"],
    }
    task_index: dict[str, Any] = {}
    for task_name, task_rows in tasks.items():
        area = "sealed_test" if task_name.startswith("test_") else "public"
        destination = output_root / area / f"{task_name}.zip"
        _write_task_zip(destination, task_rows, data_root)
        task_index[task_name] = {
            "count": len(task_rows),
            "package": destination.relative_to(output_root).as_posix(),
            "role": "independent_review" if task_name.endswith("_review") else "primary_annotation",
        }

    report = {
        "source_manifest": str(manifest_path.resolve()),
        "seed": seed,
        "train_review_ratio": train_review_ratio,
        "task_counts": {name: len(task_rows) for name, task_rows in sorted(tasks.items())},
        "tasks": task_index,
        "label_schema": "cvat_labels.json",
        "sealed_test": True,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "cvat_labels.json").write_text(
        json.dumps(CVAT_LABELS, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "task_index.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "README_START_HERE.md").write_text(
        "# CVAT Lane Legal packages\n\n"
        "Import each ZIP as a separate CVAT task. `*_review` tasks must be assigned to a different human. "
        "Do not place `sealed_test` packages in the shared model-development folder.\n",
        encoding="utf-8",
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--train-review-ratio", type=float, default=0.2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = prepare_cvat_packages(
        args.manifest,
        args.data_root,
        args.output_root,
        seed=args.seed,
        train_review_ratio=args.train_review_ratio,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
