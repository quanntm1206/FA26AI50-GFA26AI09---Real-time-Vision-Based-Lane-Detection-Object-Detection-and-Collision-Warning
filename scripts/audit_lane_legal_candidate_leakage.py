"""Audit proposed Vietnam Lane Legal splits for scene and visual leakage."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SPLITS = {"train", "val", "test"}


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = {"image_id", "image_path", "proposed_split", "scene_cluster"} - set(row)
        if missing:
            raise ValueError(f"manifest line {line_number} missing: {sorted(missing)}")
        if row["proposed_split"] not in SPLITS:
            raise ValueError(f"manifest line {line_number} has invalid proposed_split")
        rows.append(row)
    return rows


def _safe_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    resolved_root = root.resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise ValueError(f"image_path escapes data root: {relative}")
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def _features(path: Path) -> dict[str, Any]:
    # cv2.imread is not Unicode-safe on every Windows/OpenCV build.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, descriptors = cv2.ORB_create(nfeatures=350).detectAndCompute(gray, None)
    pil_image = Image.open(path).convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    pixels = list(pil_image.get_flattened_data()) if hasattr(pil_image, "get_flattened_data") else list(pil_image.getdata())
    dhash = 0
    for y in range(16):
        offset = y * 17
        for x in range(16):
            dhash = (dhash << 1) | (pixels[offset + x] > pixels[offset + x + 1])
    return {"dhash": dhash, "histogram": histogram, "orb": descriptors}


def _orb_good_matches(first: np.ndarray | None, second: np.ndarray | None) -> int:
    if first is None or second is None or len(first) < 2 or len(second) < 2:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(first, second, k=2)
    return sum(1 for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)


def _write_pair_contact_sheet(pairs: list[dict[str, Any]], data_root: Path, output: Path, *, limit: int = 30) -> Path | None:
    chosen = pairs[:limit]
    if not chosen:
        return None
    thumb_width, thumb_height, caption_height = 320, 180, 36
    sheet = Image.new("RGB", (thumb_width * 2, (thumb_height + caption_height) * len(chosen)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for row_index, pair in enumerate(chosen):
        y = row_index * (thumb_height + caption_height)
        for column, key in enumerate(("first_image_path", "second_image_path")):
            image = Image.open(_safe_path(data_root, pair[key])).convert("RGB")
            image.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            x = column * thumb_width
            sheet.paste(image, (x, y))
        caption = (
            f"{pair['first_split']}:{pair['first_image_id']} <> "
            f"{pair['second_split']}:{pair['second_image_id']} | {pair['reason']}"
        )
        draw.text((4, y + thumb_height + 4), caption, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)
    return output


def audit_candidate_leakage(
    manifest_path: Path,
    data_root: Path,
    output_json: Path,
    *,
    max_dhash_distance: int = 48,
    min_histogram_correlation: float = 0.985,
    min_orb_good_matches: int = 25,
    max_report_pairs: int = 5000,
) -> dict[str, Any]:
    if not 0 <= max_dhash_distance <= 256:
        raise ValueError("max_dhash_distance must be between 0 and 256")
    rows = _read_manifest(manifest_path)
    enriched = []
    for row in rows:
        enriched.append({**row, "_features": _features(_safe_path(data_root, row["image_path"]))})

    reason_counts: Counter[str] = Counter()
    reported_pairs: list[dict[str, Any]] = []
    flagged_pair_count = 0
    for first_index, first in enumerate(enriched):
        for second in enriched[first_index + 1 :]:
            if first["proposed_split"] == second["proposed_split"]:
                continue
            reason = None
            dhash_distance = (first["_features"]["dhash"] ^ second["_features"]["dhash"]).bit_count()
            histogram_correlation = float(
                cv2.compareHist(first["_features"]["histogram"], second["_features"]["histogram"], cv2.HISTCMP_CORREL)
            )
            orb_good_matches = 0
            if first["scene_cluster"] == second["scene_cluster"]:
                reason = "SCENE_CLUSTER_OVERLAP"
            elif dhash_distance <= max_dhash_distance:
                reason = "VISUAL_NEAR_DUPLICATE"
            elif histogram_correlation >= min_histogram_correlation:
                orb_good_matches = _orb_good_matches(first["_features"]["orb"], second["_features"]["orb"])
                if orb_good_matches >= min_orb_good_matches:
                    reason = "VISUAL_NEAR_DUPLICATE"
            if reason is None:
                continue
            reason_counts[reason] += 1
            flagged_pair_count += 1
            if len(reported_pairs) < max_report_pairs:
                reported_pairs.append(
                    {
                        "reason": reason,
                        "first_image_id": first["image_id"],
                        "first_image_path": first["image_path"],
                        "first_split": first["proposed_split"],
                        "first_scene_cluster": first["scene_cluster"],
                        "second_image_id": second["image_id"],
                        "second_image_path": second["image_path"],
                        "second_split": second["proposed_split"],
                        "second_scene_cluster": second["scene_cluster"],
                        "dhash_distance": dhash_distance,
                        "histogram_correlation": round(histogram_correlation, 6),
                        "orb_good_matches": orb_good_matches,
                    }
                )

    pair_contact_sheet = _write_pair_contact_sheet(
        reported_pairs,
        data_root,
        output_json.with_name(f"{output_json.stem}_pairs.jpg"),
    )
    report = {
        "status": "PASS" if flagged_pair_count == 0 else "FAIL",
        "manifest": str(manifest_path.resolve()),
        "data_root": str(data_root.resolve()),
        "image_count": len(rows),
        "cross_split_pair_count": flagged_pair_count,
        "reason_counts": dict(sorted(reason_counts.items())),
        "thresholds": {
            "max_dhash_distance": max_dhash_distance,
            "min_histogram_correlation": min_histogram_correlation,
            "min_orb_good_matches": min_orb_good_matches,
        },
        "pairs_truncated": flagged_pair_count > len(reported_pairs),
        "pair_contact_sheet": str(pair_contact_sheet.resolve()) if pair_contact_sheet else None,
        "pairs": reported_pairs,
        "warning": "FAIL means proposed splits require human scene review and reassignment before annotation.",
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_csv = output_json.with_suffix(".csv")
    columns = [
        "reason",
        "first_image_id",
        "first_image_path",
        "first_split",
        "first_scene_cluster",
        "second_image_id",
        "second_image_path",
        "second_split",
        "second_scene_cluster",
        "dhash_distance",
        "histogram_correlation",
        "orb_good_matches",
    ]
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(reported_pairs)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-dhash-distance", type=int, default=48)
    parser.add_argument("--min-histogram-correlation", type=float, default=0.985)
    parser.add_argument("--min-orb-good-matches", type=int, default=25)
    parser.add_argument("--max-report-pairs", type=int, default=5000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = audit_candidate_leakage(
        args.manifest,
        args.data_root,
        args.output,
        max_dhash_distance=args.max_dhash_distance,
        min_histogram_correlation=args.min_histogram_correlation,
        min_orb_good_matches=args.min_orb_good_matches,
        max_report_pairs=args.max_report_pairs,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
