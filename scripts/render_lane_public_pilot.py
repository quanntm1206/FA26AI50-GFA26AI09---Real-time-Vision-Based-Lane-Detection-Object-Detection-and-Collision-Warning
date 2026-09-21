"""Render raw/old/new pilot comparisons and evaluate the promotion gate."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from adas_baselines.lane.legal import LaneLegalFrame


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def _index(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {row["image_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate image_id in manifest")
    return result


def _draw_markings(image: np.ndarray, row: Mapping[str, Any], color: tuple[int, int, int]) -> np.ndarray:
    canvas = image.copy()
    for marking in row.get("markings", []):
        points = np.asarray(marking.get("polyline_px", []), dtype=np.int32)
        if points.ndim == 2 and len(points) >= 2:
            cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, color, 3, cv2.LINE_AA)
    return canvas


def _panel(image: np.ndarray, row: Mapping[str, Any], title: str, color: tuple[int, int, int]) -> np.ndarray:
    canvas = _draw_markings(image, row, color)
    tier = row.get("machine_annotation", {}).get("quality_tier", "unknown")
    label = f"{title} | tier={tier} | lanes={len(row.get('markings', []))}"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_comparison_card(
    image: np.ndarray, old_row: Mapping[str, Any], new_row: Mapping[str, Any]
) -> np.ndarray:
    raw = _panel(image, {"markings": [], "machine_annotation": {}}, "RAW", (255, 255, 255))
    old = _panel(image, old_row, "OLD", (0, 165, 255))
    new = _panel(image, new_row, "PUBLIC ENSEMBLE", (0, 255, 0))
    body = np.concatenate((raw, old, new), axis=1)
    footer = np.full((34, body.shape[1], 3), 24, dtype=np.uint8)
    text = (
        f"{old_row['image_id']} | split={old_row.get('proposed_split', old_row.get('split', 'unknown'))} | "
        f"human_verified=false | legal semantics=unknown"
    )
    cv2.putText(footer, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
    return np.concatenate((body, footer), axis=0)


def evaluate_promotion(
    *,
    old_tiers: Mapping[str, int],
    new_tiers: Mapping[str, int],
    processed: int,
    sealed_test_images: int,
    fabricated_human_review_fields: int,
    consensus_ratio: float,
    validator_errors: int,
    expected_images: int = 50,
) -> dict[str, Any]:
    checks = {
        "zero_sealed_test_images": sealed_test_images == 0,
        "zero_fabricated_human_review_fields": fabricated_human_review_fields == 0,
        "all_images_processed": processed == expected_images,
        "fewer_unresolved_frames": new_tiers.get("unresolved", 0) < old_tiers.get("unresolved", 0),
        "two_model_consensus_at_least_60_percent": consensus_ratio >= 0.60,
        "validator_passes": validator_errors == 0,
    }
    return {
        "decision": "PROMOTE_FULL_RUN" if all(checks.values()) else "STOP_PILOT_FAILED",
        "checks": checks,
    }


def _contains_fabricated_review(row: Mapping[str, Any]) -> bool:
    stack: list[Any] = [row]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key == "human_verified" and item is True:
                    return True
                if key == "review_status" and item not in {None, "pending"}:
                    return True
                if key in {"reviewer", "reviewed_by", "approved_by"} and item:
                    return True
                stack.append(item)
        elif isinstance(value, list):
            stack.extend(value)
    return False


def _validate_row(row: Mapping[str, Any]) -> str | None:
    try:
        LaneLegalFrame.from_dict(
            {
                "frame_id": row["image_id"],
                "width": row["width"],
                "height": row["height"],
                "markings": row.get("markings", []),
                "boundary_groups": row.get("boundary_groups", []),
            }
        )
    except (KeyError, TypeError, ValueError) as error:
        return str(error)
    return None


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray, *, quality: int = 88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise ValueError(f"cannot encode image: {path}")
    payload.tofile(path)


def _contact_sheet(cards: Sequence[np.ndarray], columns: int = 2) -> np.ndarray:
    thumbnails = []
    for card in cards:
        width = 900
        height = max(1, round(card.shape[0] * width / card.shape[1]))
        thumbnails.append(cv2.resize(card, (width, height), interpolation=cv2.INTER_AREA))
    tile_height = max(image.shape[0] for image in thumbnails)
    rows = (len(thumbnails) + columns - 1) // columns
    sheet = np.full((rows * tile_height, columns * 900, 3), 245, dtype=np.uint8)
    for index, thumbnail in enumerate(thumbnails):
        y, x = divmod(index, columns)
        sheet[y * tile_height : y * tile_height + thumbnail.shape[0], x * 900 : (x + 1) * 900] = thumbnail
    return sheet


def render_pilot_gallery(
    old_manifest_path: str | Path,
    new_manifest_path: str | Path,
    *,
    data_root: str | Path,
    output_dir: str | Path,
    report_path: str | Path,
    ensemble_report_path: str | Path,
    expected_images: int = 50,
) -> dict[str, Any]:
    old_rows = _read_jsonl(Path(old_manifest_path))
    new_rows = _read_jsonl(Path(new_manifest_path))
    old, new = _index(old_rows), _index(new_rows)
    if set(old) != set(new):
        raise ValueError("old and new manifests must contain identical image IDs")
    ensemble_report = json.loads(Path(ensemble_report_path).read_text(encoding="utf-8"))
    root, gallery, report_file = Path(data_root), Path(output_dir), Path(report_path)
    cards = []
    validator_messages = []
    lane_count_changes = Counter()
    for image_id in old:
        row = old[image_id]
        relative = Path(row["image_path"])
        image_path = (root / relative).resolve()
        image_path.relative_to(root.resolve())
        image = _read_image(image_path)
        card = render_comparison_card(image, row, new[image_id])
        cards.append(card)
        _write_image(gallery / f"{image_id}.jpg", card)
        before, after = len(row.get("markings", [])), len(new[image_id].get("markings", []))
        lane_count_changes["increased" if after > before else "decreased" if after < before else "unchanged"] += 1
        error = _validate_row(new[image_id])
        if error:
            validator_messages.append({"image_id": image_id, "error": error})
    if cards:
        _write_image(gallery / "contact-sheet.jpg", _contact_sheet(cards), quality=84)
    old_tiers = Counter(row.get("machine_annotation", {}).get("quality_tier", "unknown") for row in old_rows)
    new_tiers = Counter(row.get("machine_annotation", {}).get("quality_tier", "unknown") for row in new_rows)
    sealed = sum(row.get("proposed_split") == "test" or row.get("split") == "test" for row in new_rows)
    fabricated = sum(_contains_fabricated_review(row) for row in new_rows)
    consensus_ratio = float(ensemble_report.get("two_model_consensus_ratio", 0.0))
    promotion = evaluate_promotion(
        old_tiers=old_tiers,
        new_tiers=new_tiers,
        processed=len(new_rows),
        sealed_test_images=sealed,
        fabricated_human_review_fields=fabricated,
        consensus_ratio=consensus_ratio,
        validator_errors=len(validator_messages),
        expected_images=expected_images,
    )
    result = {
        "status": "PASS" if not validator_messages else "FAIL",
        "old_quality_tiers": dict(sorted(old_tiers.items())),
        "new_quality_tiers": dict(sorted(new_tiers.items())),
        "images_processed": len(new_rows),
        "gallery_images": len(cards),
        "lane_count_changes": dict(sorted(lane_count_changes.items())),
        "frames_with_geometry": sum(bool(row.get("markings")) for row in new_rows),
        "frames_with_two_model_consensus": ensemble_report.get("frames_with_two_model_consensus", 0),
        "two_model_consensus_ratio": consensus_ratio,
        "sealed_test_images": sealed,
        "fabricated_human_review_fields": fabricated,
        "validator_errors": validator_messages,
        "promotion": promotion,
        "gallery": str(gallery.resolve()),
        "contact_sheet": str((gallery / "contact-sheet.jpg").resolve()),
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ensemble-report", type=Path, required=True)
    parser.add_argument("--expected-images", type=int, default=50)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = render_pilot_gallery(
        args.old_manifest,
        args.new_manifest,
        data_root=args.data_root,
        output_dir=args.output_dir,
        report_path=args.report,
        ensemble_report_path=args.ensemble_report,
        expected_images=args.expected_images,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
