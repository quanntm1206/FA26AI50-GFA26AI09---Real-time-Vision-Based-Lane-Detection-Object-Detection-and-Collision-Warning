"""Build a scene-aware Vietnam Lane Legal screening pool from licensed images."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_lane_legal_candidates import _open_source


SPLITS = ("train", "val", "test")
_NUMBER = re.compile(r"(\d+)$")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    value = 0
    for y in range(16):
        offset = y * 17
        for x in range(16):
            value = (value << 1) | (pixels[offset + x] > pixels[offset + x + 1])
    return value


def _numeric_stem(name: str) -> int | None:
    match = _NUMBER.search(PurePosixPath(name).stem)
    return int(match.group(1)) if match else None


def _quality(raw: bytes) -> dict[str, Any]:
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable image")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    polygon = np.array(
        [[0, height - 1], [round(width * 0.38), round(height * 0.42)], [round(width * 0.62), round(height * 0.42)], [width - 1, height - 1]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    roi = cv2.bitwise_and(gray, gray, mask=mask)
    edges = cv2.Canny(roi, 60, 160)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, width // 45),
        minLineLength=max(20, width // 14),
        maxLineGap=max(8, width // 55),
    )
    lane_lines = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = x2 - x1, y2 - y1
            length = math_hypot(dx, dy)
            slope = abs(dy / (dx + 1e-6))
            midpoint_x = (x1 + x2) / 2
            if length >= width * 0.07 and 0.35 <= slope <= 8.0 and width * 0.08 <= midpoint_x <= width * 0.92:
                lane_lines += 1

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    roi_pixels = mask > 0
    white = (hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 155) & roi_pixels
    yellow = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 90) & roi_pixels
    denominator = max(1, int(roi_pixels.sum()))
    white_ratio = float(white.sum()) / denominator
    yellow_ratio = float(yellow.sum()) / denominator
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    exposure = 1.0 - abs(float(gray.mean()) - 128.0) / 128.0
    score = min(lane_lines, 40) * 20.0 + min(sharpness, 1200.0) * 0.02 + max(0.0, exposure) * 10.0
    score += min(white_ratio * 4000.0, 50.0) + min(yellow_ratio * 6000.0, 60.0)
    reasons = []
    if lane_lines == 0:
        reasons.append("NO_ROAD_ROI_LINES")
    if sharpness < 35:
        reasons.append("LOW_SHARPNESS")
    if white_ratio + yellow_ratio < 0.001:
        reasons.append("LOW_MARKING_COLOR_EVIDENCE")
    if height > width:
        reasons.append("PORTRAIT_ORIENTATION")
        score -= 1000.0
    return {
        "score": score,
        "width": width,
        "height": height,
        "lane_line_count": lane_lines,
        "sharpness": sharpness,
        "coverage_estimate": {"white_ratio": white_ratio, "yellow_ratio": yellow_ratio},
        "quality_reasons": reasons,
    }


def math_hypot(x: float, y: float) -> float:
    return float((x * x + y * y) ** 0.5)


def _load_predictions(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    values: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        source_member = row.get("source_member")
        if not isinstance(source_member, str):
            raise ValueError(f"lane prediction line {line_number} requires source_member")
        values[source_member] = row
    return values


def _scene_features(raw: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable image")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, descriptors = cv2.ORB_create(nfeatures=350).detectAndCompute(gray, None)
    return histogram, descriptors


def _visually_similar(first: dict[str, Any], second: dict[str, Any], max_dhash_distance: int) -> bool:
    if (first["dhash"] ^ second["dhash"]).bit_count() <= max_dhash_distance:
        return True
    first_histogram = first.get("_histogram")
    second_histogram = second.get("_histogram")
    if first_histogram is not None and second_histogram is not None:
        correlation = cv2.compareHist(first_histogram, second_histogram, cv2.HISTCMP_CORREL)
        if correlation >= 0.93:
            return True
    first_descriptors = first.get("_orb")
    second_descriptors = second.get("_orb")
    if first_descriptors is not None and second_descriptors is not None:
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(first_descriptors, second_descriptors, k=2)
        good = sum(1 for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
        if good >= 25:
            return True
    return False


def _global_visual_duplicate(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    max_dhash_distance: int,
    min_histogram_correlation: float,
    min_orb_good_matches: int,
) -> bool:
    if (first["dhash"] ^ second["dhash"]).bit_count() <= max_dhash_distance:
        return True
    first_histogram = first.get("_histogram")
    second_histogram = second.get("_histogram")
    first_descriptors = first.get("_orb")
    second_descriptors = second.get("_orb")
    if first_histogram is None or second_histogram is None or first_descriptors is None or second_descriptors is None:
        return False
    correlation = cv2.compareHist(first_histogram, second_histogram, cv2.HISTCMP_CORREL)
    if correlation < min_histogram_correlation:
        return False
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(first_descriptors, second_descriptors, k=2)
    good = sum(1 for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
    return good >= min_orb_good_matches


def _assign_scene_clusters(
    items: list[dict[str, Any]],
    *,
    max_numeric_gap: int = 10,
    max_dhash_distance: int = 48,
    min_histogram_correlation: float = 0.985,
    min_orb_good_matches: int = 25,
) -> None:
    by_parent: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_parent[PurePosixPath(item["source_member"]).parent.as_posix()].append(item)
    cluster_index = 0
    for parent, rows in sorted(by_parent.items()):
        rows.sort(key=lambda item: (_numeric_stem(item["source_member"]) is None, _numeric_stem(item["source_member"]) or 0, item["source_member"]))
        parents = list(range(len(rows)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first_index: int, second_index: int) -> None:
            first_root, second_root = find(first_index), find(second_index)
            if first_root != second_root:
                parents[second_root] = first_root

        for index, item in enumerate(rows):
            current_number = _numeric_stem(item["source_member"])
            if current_number is None:
                continue
            previous_index = index - 1
            while previous_index >= 0:
                previous_number = _numeric_stem(rows[previous_index]["source_member"])
                if previous_number is None or current_number - previous_number > max_numeric_gap:
                    break
                if current_number > previous_number and _visually_similar(item, rows[previous_index], max_dhash_distance):
                    union(index, previous_index)
                previous_index -= 1

        # Conservative global grouping also catches the same road scene from a
        # slightly shifted viewpoint, which dHash alone can miss.
        for first_index in range(len(rows)):
            for second_index in range(first_index + 1, len(rows)):
                if _global_visual_duplicate(
                    rows[first_index],
                    rows[second_index],
                    max_dhash_distance=max_dhash_distance,
                    min_histogram_correlation=min_histogram_correlation,
                    min_orb_good_matches=min_orb_good_matches,
                ):
                    union(first_index, second_index)

        cluster_ids: dict[int, int] = {}
        for index, item in enumerate(rows):
            root = find(index)
            if root not in cluster_ids:
                cluster_index += 1
                cluster_ids[root] = cluster_index
            item["scene_cluster"] = f"{parent or 'root'}:scene-{cluster_ids[root]:05d}"


def _contact_sheet(rows: list[dict[str, Any]], output: Path, *, columns: int = 5, limit: int = 40) -> None:
    chosen = rows[:limit]
    if not chosen:
        return
    thumb_w, thumb_h, caption_h = 320, 180, 34
    sheet = Image.new("RGB", (columns * thumb_w, ((len(chosen) + columns - 1) // columns) * (thumb_h + caption_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, row in enumerate(chosen):
        image = Image.open(row["destination"]).convert("RGB")
        image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + caption_h)
        sheet.paste(image, (x, y))
        draw.text((x + 3, y + thumb_h + 2), f"{row['proposed_split']} | {row['image_id']} | {row['selection']['lane_visibility_score']:.1f}", fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)


def prepare_lane_legal_candidate_pool(
    source_path: Path,
    output_root: Path,
    *,
    proposed_counts: Mapping[str, int],
    seed: int,
    max_per_scene: int = 30,
    max_dhash_distance: int = 48,
    min_histogram_correlation: float = 0.985,
    min_orb_good_matches: int = 25,
    lane_predictions_path: Path | None = None,
) -> dict[str, Any]:
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    requested = {split: int(proposed_counts.get(split, 0)) for split in SPLITS}
    if any(value < 0 for value in requested.values()) or not sum(requested.values()):
        raise ValueError("proposed split counts must be non-negative and not all zero")
    if max_per_scene <= 0:
        raise ValueError("max_per_scene must be positive")
    if not 0 <= max_dhash_distance <= 256:
        raise ValueError("max_dhash_distance must be between 0 and 256")
    if not -1.0 <= min_histogram_correlation <= 1.0:
        raise ValueError("min_histogram_correlation must be between -1 and 1")
    if min_orb_good_matches < 1:
        raise ValueError("min_orb_good_matches must be positive")
    predictions = _load_predictions(lane_predictions_path)
    items: list[dict[str, Any]] = []
    rejected_source_rows: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    unreadable = 0
    with _open_source(source_path) as source:
        for source_member in source.names():
            raw = source.read(source_member)
            digest = _sha256_bytes(raw)
            if digest in seen_hashes:
                rejected_source_rows.append(
                    {
                        "source_member": source_member,
                        "sha256": digest,
                        "duplicate_of": seen_hashes[digest],
                        "selection_status": "rejected",
                        "rejection_reason": "EXACT_DUPLICATE",
                    }
                )
                continue
            seen_hashes[digest] = source_member
            try:
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                quality = _quality(raw)
                histogram, descriptors = _scene_features(raw)
            except (OSError, ValueError):
                unreadable += 1
                rejected_source_rows.append(
                    {
                        "source_member": source_member,
                        "sha256": digest,
                        "selection_status": "rejected",
                        "rejection_reason": "UNREADABLE_IMAGE",
                    }
                )
                continue
            prediction = predictions.get(source_member, {})
            lane_count = int(prediction.get("lane_count", 0))
            confidence = float(prediction.get("mean_confidence", 0.0))
            quality["score"] += lane_count * 30.0 + max(0.0, min(1.0, confidence)) * 40.0
            quality["model_lane_count"] = lane_count
            quality["model_mean_confidence"] = confidence
            items.append(
                {
                    "source_member": source_member,
                    "raw": raw,
                    "sha256": digest,
                    "dhash": _dhash(image),
                    "_histogram": histogram,
                    "_orb": descriptors,
                    **quality,
                }
            )
    _assign_scene_clusters(
        items,
        max_dhash_distance=max_dhash_distance,
        min_histogram_correlation=min_histogram_correlation,
        min_orb_good_matches=min_orb_good_matches,
    )
    eligible_items = [item for item in items if item["width"] >= item["height"]]
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in eligible_items:
        grouped[item["scene_cluster"]].append(item)
    for rows in grouped.values():
        rows.sort(key=lambda item: (-item["score"], item["source_member"]))

    rng = random.Random(seed)
    cluster_names = sorted(grouped)
    rng.shuffle(cluster_names)
    selected: list[tuple[str, dict[str, Any]]] = []
    assigned_clusters: set[str] = set()
    for split in SPLITS:
        remaining = requested[split]
        for cluster in cluster_names:
            if remaining <= 0:
                break
            if cluster in assigned_clusters:
                continue
            take = min(remaining, max_per_scene, len(grouped[cluster]))
            if take:
                selected.extend((split, item) for item in grouped[cluster][:take])
                assigned_clusters.add(cluster)
                remaining -= take
        if remaining:
            raise ValueError(f"not enough scene-disjoint candidates for {split}: missing {remaining}")

    selected_splits = {item["source_member"]: split for split, item in selected}

    output_root.mkdir(parents=True)
    split_index = {split: 0 for split in SPLITS}
    manifest_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    for split, item in selected:
        index = split_index[split]
        split_index[split] += 1
        suffix = Path(item["source_member"]).suffix.lower() or ".jpg"
        image_id = f"lane-legal-v2-{split}-{index:04d}"
        relative = Path("images") / split / f"{image_id}{suffix}"
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(item["raw"])
        selection = {
            "lane_visibility_score": round(float(item["score"]), 6),
            "lane_line_count": item["lane_line_count"],
            "sharpness": round(float(item["sharpness"]), 6),
            "coverage_estimate": {key: round(float(value), 8) for key, value in item["coverage_estimate"].items()},
            "quality_reasons": list(item["quality_reasons"]),
            "model_lane_count": item["model_lane_count"],
            "model_mean_confidence": round(float(item["model_mean_confidence"]), 6),
        }
        row = {
            "image_id": image_id,
            "image_path": relative.as_posix(),
            "image_sha256": item["sha256"],
            "width": item["width"],
            "height": item["height"],
            "proposed_split": split,
            "scene_cluster": item["scene_cluster"],
            "source_member": item["source_member"],
            "provenance": {
                "source_type": "real",
                "source_id": item["source_member"],
                "license_or_consent": "approved",
            },
            "selection": selection,
            "screening_status": "pending",
            "screening_reason": None,
            "annotation_status": "pending",
            "markings": [],
            "boundary_groups": [],
        }
        manifest_rows.append(row)
        contact_rows.append({**row, "destination": destination})
    manifest_rows.sort(key=lambda row: (SPLITS.index(row["proposed_split"]), row["source_member"]))
    manifest = output_root / "candidate_pool_manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest_rows), encoding="utf-8")
    inventory_rows = []
    for item in items:
        selected_split = selected_splits.get(item["source_member"])
        if item["width"] < item["height"]:
            rejection_reason = "PORTRAIT_OR_NON_LANDSCAPE"
        elif selected_split is None:
            rejection_reason = "NOT_SELECTED_CAPACITY"
        else:
            rejection_reason = None
        inventory_rows.append(
            {
                "source_member": item["source_member"],
                "sha256": item["sha256"],
                "width": item["width"],
                "height": item["height"],
                "scene_cluster": item["scene_cluster"],
                "proposed_split": selected_split,
                "selection_status": "selected" if selected_split is not None else "rejected",
                "rejection_reason": rejection_reason,
                "lane_visibility_score": round(float(item["score"]), 6),
                "coverage_estimate": {
                    key: round(float(value), 8) for key, value in item["coverage_estimate"].items()
                },
            }
        )
    inventory_rows.extend(rejected_source_rows)
    inventory_rows.sort(key=lambda row: row["source_member"])
    inventory = output_root / "candidate_inventory.jsonl"
    inventory.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in inventory_rows),
        encoding="utf-8",
    )
    contact_rows.sort(key=lambda row: -row["selection"]["lane_visibility_score"])
    _contact_sheet(contact_rows, output_root / "contact_sheet_40.jpg")
    coverage_thresholds = {"white_ratio": 0.01, "yellow_ratio": 0.01}
    coverage_estimate = {
        "white_candidates": sum(
            row["selection"]["coverage_estimate"]["white_ratio"] >= coverage_thresholds["white_ratio"]
            for row in manifest_rows
        ),
        "yellow_candidates": sum(
            row["selection"]["coverage_estimate"]["yellow_ratio"] >= coverage_thresholds["yellow_ratio"]
            for row in manifest_rows
        ),
        "thresholds": coverage_thresholds,
    }
    report = {
        "source": str(source_path.resolve()),
        "seed": seed,
        "selected": len(manifest_rows),
        "proposed_counts": {split: sum(row["proposed_split"] == split for row in manifest_rows) for split in sorted(SPLITS)},
        "scene_clusters_selected": len(assigned_clusters),
        "unique_readable_images": len(items),
        "eligible_landscape_images": len(eligible_items),
        "unreadable_images": unreadable,
        "max_per_scene": max_per_scene,
        "max_dhash_distance": max_dhash_distance,
        "min_histogram_correlation": min_histogram_correlation,
        "min_orb_good_matches": min_orb_good_matches,
        "candidate_inventory": str(inventory.resolve()),
        "coverage_estimate": coverage_estimate,
        "lane_predictions": str(lane_predictions_path.resolve()) if lane_predictions_path else None,
        "manifest": str(manifest.resolve()),
        "screening_status": "PENDING_HUMAN_REVIEW",
        "warning": "Proposed splits are not final. Human screening and leakage review must pass before annotation and sealing test.",
    }
    (output_root / "selection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1050)
    parser.add_argument("--val", type=int, default=225)
    parser.add_argument("--test", type=int, default=225)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--max-per-scene", type=int, default=30)
    parser.add_argument(
        "--max-dhash-distance",
        type=int,
        default=48,
        help="Maximum 256-bit dHash distance for conservative global near-duplicate grouping.",
    )
    parser.add_argument("--min-histogram-correlation", type=float, default=0.985)
    parser.add_argument("--min-orb-good-matches", type=int, default=25)
    parser.add_argument("--lane-predictions", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = prepare_lane_legal_candidate_pool(
        args.source,
        args.output_root,
        proposed_counts={"train": args.train, "val": args.val, "test": args.test},
        seed=args.seed,
        max_per_scene=args.max_per_scene,
        max_dhash_distance=args.max_dhash_distance,
        min_histogram_correlation=args.min_histogram_correlation,
        min_orb_good_matches=args.min_orb_good_matches,
        lane_predictions_path=args.lane_predictions,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
