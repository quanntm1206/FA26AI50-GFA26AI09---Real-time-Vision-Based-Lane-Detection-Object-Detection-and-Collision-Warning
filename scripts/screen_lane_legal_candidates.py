"""Export and finalize human screening for Vietnam Lane Legal candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont


SPLITS = ("train", "val", "test")
DECISIONS = {"approved", "rejected", "pending", ""}
CSV_COLUMNS = (
    "image_id",
    "image_path",
    "source_member",
    "proposed_split",
    "scene_cluster",
    "lane_visibility_score",
    "white_ratio",
    "yellow_ratio",
    "human_decision",
    "rejection_reason",
    "reviewer_id",
    "notes",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    identifiers = [row.get("image_id") for row in rows]
    if None in identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("candidate manifest requires unique image_id values")
    return rows


def _safe_image_path(root: Path, relative: str) -> Path:
    resolved_root = root.resolve()
    path = (root / relative).resolve()
    if path != resolved_root and resolved_root not in path.parents:
        raise ValueError(f"image_path escapes candidate root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _write_review_sheets(rows: list[dict[str, Any]], data_root: Path, output_dir: Path, page_size: int) -> int:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = 5
    thumb_width, thumb_height, caption_height = 320, 180, 34
    font = ImageFont.load_default()
    page_count = 0
    for start in range(0, len(rows), page_size):
        page_rows = rows[start : start + page_size]
        grid_rows = (len(page_rows) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb_width, grid_rows * (thumb_height + caption_height)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(page_rows):
            image = Image.open(_safe_image_path(data_root, row["image_path"])).convert("RGB")
            image.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            x = (index % columns) * thumb_width
            y = (index // columns) * (thumb_height + caption_height)
            sheet.paste(image, (x, y))
            draw.text(
                (x + 3, y + thumb_height + 3),
                f"{row['proposed_split']} | {row['image_id']} | {row['scene_cluster']}",
                fill="black",
                font=font,
            )
        page_count += 1
        sheet.save(output_dir / f"screening_page_{page_count:03d}.jpg", quality=90)
    return page_count


def export_screening_csv(
    manifest_path: Path,
    output_csv: Path,
    *,
    contact_sheet_dir: Path | None = None,
    page_size: int = 30,
) -> dict[str, Any]:
    rows = _read_jsonl(manifest_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            selection = row.get("selection", {})
            coverage = selection.get("coverage_estimate", {})
            writer.writerow(
                {
                    "image_id": row["image_id"],
                    "image_path": row["image_path"],
                    "source_member": row.get("source_member", ""),
                    "proposed_split": row["proposed_split"],
                    "scene_cluster": row["scene_cluster"],
                    "lane_visibility_score": selection.get("lane_visibility_score", ""),
                    "white_ratio": coverage.get("white_ratio", ""),
                    "yellow_ratio": coverage.get("yellow_ratio", ""),
                    "human_decision": "",
                    "rejection_reason": "",
                    "reviewer_id": "",
                    "notes": "",
                }
            )
    contact_sheet_pages = (
        _write_review_sheets(rows, manifest_path.parent, contact_sheet_dir, page_size)
        if contact_sheet_dir is not None
        else 0
    )
    return {
        "status": "PENDING_HUMAN_REVIEW",
        "candidate_count": len(rows),
        "screening_csv": str(output_csv.resolve()),
        "contact_sheet_dir": str(contact_sheet_dir.resolve()) if contact_sheet_dir is not None else None,
        "contact_sheet_pages": contact_sheet_pages,
        "warning": "No row is approved automatically. A human must set human_decision and reviewer_id.",
    }


def _read_decisions(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(CSV_COLUMNS).issubset(reader.fieldnames):
            raise ValueError("screening CSV does not match the required template")
        decisions: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            if not image_id or image_id in decisions:
                raise ValueError(f"screening CSV line {line_number} has missing or duplicate image_id")
            decision = row["human_decision"].strip().lower()
            if decision not in DECISIONS:
                raise ValueError(f"screening CSV line {line_number} has invalid human_decision")
            if decision in {"approved", "rejected"} and not row["reviewer_id"].strip():
                raise ValueError(f"screening CSV line {line_number} requires reviewer_id")
            if decision == "rejected" and not row["rejection_reason"].strip():
                raise ValueError(f"screening CSV line {line_number} requires rejection_reason")
            decisions[image_id] = {key: value.strip() for key, value in row.items()}
    return decisions


def finalize_screened_manifest(
    manifest_path: Path,
    screening_csv: Path,
    output_manifest: Path,
    *,
    target_counts: Mapping[str, int],
) -> dict[str, Any]:
    targets = {split: int(target_counts.get(split, 0)) for split in SPLITS}
    if any(value < 0 for value in targets.values()) or sum(targets.values()) > 1000:
        raise ValueError("target counts must be non-negative and total at most 1000")
    rows = _read_jsonl(manifest_path)
    decisions = _read_decisions(screening_csv)
    manifest_ids = {row["image_id"] for row in rows}
    if set(decisions) != manifest_ids:
        raise ValueError("screening CSV image_id set must exactly match the candidate manifest")

    approved_rows = []
    approved_counts: Counter[str] = Counter()
    scene_splits: defaultdict[str, set[str]] = defaultdict(set)
    decision_counts: Counter[str] = Counter()
    for row in rows:
        decision = decisions[row["image_id"]]
        state = decision["human_decision"] or "pending"
        decision_counts[state] += 1
        if state != "approved":
            continue
        split = row["proposed_split"]
        if split not in SPLITS:
            raise ValueError(f"unsupported proposed split: {split}")
        approved_counts[split] += 1
        scene_splits[row["scene_cluster"]].add(split)
        approved_rows.append(
            {
                **row,
                "screening_status": "approved",
                "screening_reason": decision["notes"] or None,
                "screening_reviewer_id": decision["reviewer_id"],
                "annotation_status": "pending",
            }
        )

    overlaps = {cluster: sorted(splits) for cluster, splits in scene_splits.items() if len(splits) > 1}
    if overlaps:
        raise ValueError(f"approved scene clusters overlap splits: {overlaps}")
    normalized_counts = {split: approved_counts[split] for split in sorted(SPLITS)}
    expected_counts = {split: targets[split] for split in sorted(SPLITS)}
    if normalized_counts != expected_counts:
        raise ValueError(f"approved counts {normalized_counts} do not match targets {expected_counts}")

    approved_rows.sort(key=lambda row: (SPLITS.index(row["proposed_split"]), row["source_member"]))
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in approved_rows),
        encoding="utf-8",
    )
    report = {
        "status": "READY_FOR_ANNOTATION",
        "candidate_manifest": str(manifest_path.resolve()),
        "screening_csv": str(screening_csv.resolve()),
        "output_manifest": str(output_manifest.resolve()),
        "approved_counts": normalized_counts,
        "decision_counts": dict(sorted(decision_counts.items())),
        "warning": "READY_FOR_ANNOTATION does not mean lane annotations or QA are complete.",
    }
    output_manifest.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export", help="Create a blank human-screening CSV.")
    export.add_argument("--manifest", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--contact-sheet-dir", type=Path)
    export.add_argument("--page-size", type=int, default=30)
    finalize = subparsers.add_parser("finalize", help="Create the approved annotation manifest.")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--screening-csv", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--train", type=int, default=700)
    finalize.add_argument("--val", type=int, default=150)
    finalize.add_argument("--test", type=int, default=150)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    if args.command == "export":
        report = export_screening_csv(
            args.manifest,
            args.output,
            contact_sheet_dir=args.contact_sheet_dir,
            page_size=args.page_size,
        )
    else:
        report = finalize_screened_manifest(
            args.manifest,
            args.screening_csv,
            args.output,
            target_counts={"train": args.train, "val": args.val, "test": args.test},
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
