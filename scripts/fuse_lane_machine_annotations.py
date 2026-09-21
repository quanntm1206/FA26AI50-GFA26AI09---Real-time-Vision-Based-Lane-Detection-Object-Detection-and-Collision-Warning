"""Fuse independent lane predictions into a machine-only provisional manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np

from adas_baselines.lane.legal import BoundaryGroup, LaneLegalFrame, LaneMarking


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    values = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(not isinstance(value, dict) for value in values):
        raise ValueError(f"{path} must contain JSON objects")
    return values


def _index(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id or image_id in result:
            raise ValueError(f"{path} contains a missing or duplicate image_id")
        result[image_id] = row
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _resample(points: Sequence[Sequence[float]], count: int = 32) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("lane polyline must contain at least two finite points")
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))))
    if lengths[-1] == 0:
        return np.repeat(values[:1], count, axis=0)
    targets = np.linspace(0, lengths[-1], count)
    return np.column_stack((np.interp(targets, lengths, values[:, 0]), np.interp(targets, lengths, values[:, 1])))


def _distance(first: dict[str, Any], second: dict[str, Any], *, width: int, height: int) -> float:
    left, right = _resample(first["points_px"]), _resample(second["points_px"])
    forward = np.linalg.norm(left - right, axis=1).mean()
    reverse = np.linalg.norm(left - right[::-1], axis=1).mean()
    return float(min(forward, reverse) / math.hypot(width, height))


def classical_lane_candidates(image: np.ndarray) -> list[dict[str, Any]]:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be BGR")
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] <= 90) & (hsv[..., 2] >= 145)).astype(np.uint8) * 255
    yellow = ((hsv[..., 0] >= 12) & (hsv[..., 0] <= 42) & (hsv[..., 1] >= 65) & (hsv[..., 2] >= 85)).astype(np.uint8) * 255
    marking_mask = cv2.morphologyEx(cv2.bitwise_or(white, yellow), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(marking_mask, 50, 150)
    mask = np.zeros_like(edges)
    polygon = np.array(
        [[
            (int(width * 0.05), height - 1),
            (int(width * 0.34), int(height * 0.45)),
            (int(width * 0.66), int(height * 0.45)),
            (int(width * 0.95), height - 1),
        ]]
    )
    cv2.fillPoly(mask, polygon, 255)
    lines = cv2.HoughLinesP(cv2.bitwise_and(edges, mask), 1, np.pi / 180, 25, minLineLength=max(20, width // 14), maxLineGap=max(20, width // 16))
    if lines is None:
        return []
    groups: dict[str, list[tuple[int, int]]] = {"left": [], "right": []}
    center = width / 2
    for x1, y1, x2, y2 in lines[:, 0, :]:
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.35 or max(y1, y2) < height * 0.62:
            continue
        mean_x = (x1 + x2) / 2
        side = "left" if slope < 0 and mean_x < center else "right" if slope > 0 and mean_x > center else None
        if side:
            groups[side].extend(((x1, y1), (x2, y2)))
    candidates: list[dict[str, Any]] = []
    for side in ("left", "right"):
        points = groups[side]
        if len(points) < 2:
            continue
        ys = np.asarray([point[1] for point in points], dtype=np.float64)
        xs = np.asarray([point[0] for point in points], dtype=np.float64)
        coefficient, intercept = np.polyfit(ys, xs, 1)
        top_y, bottom_y = int(height * 0.48), height - 1
        top_x = float(np.clip(coefficient * top_y + intercept, 0, width - 1))
        bottom_x = float(np.clip(coefficient * bottom_y + intercept, 0, width - 1))
        if side == "left" and not (width * 0.10 <= bottom_x <= width * 0.55 and width * 0.25 <= top_x <= width * 0.68):
            continue
        if side == "right" and not (width * 0.45 <= bottom_x <= width * 0.90 and width * 0.32 <= top_x <= width * 0.75):
            continue
        displacement = abs(bottom_x - top_x)
        if not width * 0.05 <= displacement <= width * 0.45:
            continue
        candidates.append(
            {
                "points_px": [[round(bottom_x, 3), float(bottom_y)], [round(top_x, 3), float(top_y)]],
                "confidence": round(min(0.65, 0.3 + len(points) / 40), 6),
            }
        )
    return candidates


def _pixel_semantics(image: np.ndarray, points: Sequence[Sequence[float]]) -> tuple[str, str]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    yellow = white = present = 0
    occupancy: list[bool] = []
    for x, y in _resample(points, 48):
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - 4), min(width, xi + 5)
        y0, y1 = max(0, yi - 4), min(height, yi + 5)
        patch = hsv[y0:y1, x0:x1]
        if patch.size == 0:
            occupancy.append(False)
            continue
        yellow_mask = (patch[..., 0] >= 12) & (patch[..., 0] <= 42) & (patch[..., 1] >= 70) & (patch[..., 2] >= 90)
        white_mask = (patch[..., 1] <= 80) & (patch[..., 2] >= 150)
        yellow += int(yellow_mask.sum())
        white += int(white_mask.sum())
        visible = bool(yellow_mask.mean() >= 0.08 or white_mask.mean() >= 0.08)
        occupancy.append(visible)
        present += int(visible)
    color = "yellow" if yellow > white * 1.2 and yellow > 0 else "white" if white > yellow * 1.2 and white > 0 else "unknown"
    ratio = present / len(occupancy) if occupancy else 0.0
    transitions = sum(left != right for left, right in zip(occupancy, occupancy[1:]))
    style = "solid" if ratio >= 0.72 else "dashed" if ratio >= 0.22 and transitions >= 3 else "unknown"
    return color, style


def _deduplicate(lanes: list[dict[str, Any]], width: int) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for lane in sorted(lanes, key=lambda item: float(item["confidence"]), reverse=True):
        bottom_x = max(lane["points_px"], key=lambda point: point[1])[0]
        if any(abs(bottom_x - max(item["points_px"], key=lambda point: point[1])[0]) < width * 0.045 for item in kept):
            continue
        kept.append(lane)
    return sorted(kept, key=lambda item: max(item["points_px"], key=lambda point: point[1])[0])[:6]


def _fuse_lanes(primary: list[dict[str, Any]], review: list[dict[str, Any]], *, width: int, height: int):
    candidates = sorted(
        (_distance(left, right, width=width, height=height), left_index, right_index)
        for left_index, left in enumerate(primary)
        for right_index, right in enumerate(review)
    )
    used_primary: set[int] = set()
    used_review: set[int] = set()
    lanes: list[dict[str, Any]] = []
    distances: list[float] = []
    for distance, left_index, right_index in candidates:
        if distance > 0.08 or left_index in used_primary or right_index in used_review:
            continue
        used_primary.add(left_index)
        used_review.add(right_index)
        distances.append(distance)
        left, right = primary[left_index], review[right_index]
        chosen = left if float(left.get("confidence", 0.0)) >= float(right.get("confidence", 0.0)) else right
        lanes.append({**chosen, "geometry_source": "dual_model", "agreement_distance": distance})
    for source, values, used in (("primary_only", primary, used_primary), ("review_only", review, used_review)):
        for index, lane in enumerate(values):
            if index not in used and float(lane.get("confidence", 0.0)) >= 0.35:
                lanes.append({**lane, "geometry_source": source, "agreement_distance": None})
    return _deduplicate(lanes, width), distances


def fuse_machine_annotations(
    manifest_path: str | Path,
    primary_predictions: str | Path,
    review_predictions: str | Path,
    *,
    data_root: str | Path,
    output_path: str | Path,
    eligible_output_path: str | Path | None = None,
) -> dict[str, Any]:
    manifest = _read_jsonl(Path(manifest_path))
    primary = _index(Path(primary_predictions))
    review = _index(Path(review_predictions))
    root, output = Path(data_root), Path(output_path)
    manifest_ids = {row["image_id"] for row in manifest}
    if set(primary) != manifest_ids or set(review) != manifest_ids:
        raise ValueError("prediction image IDs must exactly match the selected manifest")
    primary_model = next(iter(primary.values())).get("model")
    review_model = next(iter(review.values())).get("model")
    if not isinstance(primary_model, dict) or not isinstance(review_model, dict):
        raise ValueError("predictions are missing model provenance")
    if primary_model.get("model_id") == review_model.get("model_id"):
        raise ValueError("primary and review models must be different")

    output_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    quality_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    distances: list[float] = []
    frames_without_geometry = 0
    for row in manifest:
        image_id = row["image_id"]
        width, height = int(row["width"]), int(row["height"])
        image = _read_image(_safe_path(root, row["image_path"]))
        lanes, matched_distances = _fuse_lanes(primary[image_id]["lanes"], review[image_id]["lanes"], width=width, height=height)
        distances.extend(matched_distances)
        if not lanes:
            lanes = [{**lane, "geometry_source": "classical_fallback", "agreement_distance": None} for lane in classical_lane_candidates(image)]
            lanes = _deduplicate(lanes, width)
        if not lanes:
            frames_without_geometry += 1
        bottom = [max(lane["points_px"], key=lambda point: point[1])[0] for lane in lanes]
        left_indices = [index for index, x in enumerate(bottom) if x < width / 2]
        right_indices = [index for index, x in enumerate(bottom) if x >= width / 2]
        ego_left = max(left_indices, key=lambda index: bottom[index]) if left_indices else None
        ego_right = min(right_indices, key=lambda index: bottom[index]) if right_indices else None
        markings: list[LaneMarking] = []
        groups: list[BoundaryGroup] = []
        geometry_sources: list[str] = []
        for index, lane in enumerate(lanes, start=1):
            lane_index = index - 1
            marking_id = f"machine-lane-{index:02d}"
            group_id = f"machine-group-{index:02d}"
            color, style = _pixel_semantics(image, lane["points_px"])
            relation = "left_boundary" if lane_index == ego_left else "right_boundary" if lane_index == ego_right else "other"
            points = tuple((float(x), float(y)) for x, y in lane["points_px"])
            markings.append(
                LaneMarking(
                    marking_id=marking_id,
                    boundary_group_id=group_id,
                    polyline_px=points,
                    color=color,
                    style=style,
                    occluded=False,
                    truncated=any(y <= height * 0.5 for _, y in points),
                    review_status="pending",
                    image_size=(width, height),
                )
            )
            groups.append(
                BoundaryGroup(
                    boundary_group_id=group_id,
                    marking_ids=(marking_id,),
                    multiplicity="single",
                    ego_relation=relation,
                    ego_side_marking_id=marking_id if relation != "other" else None,
                    direction_role="unknown",
                )
            )
            source = str(lane["geometry_source"])
            source_counts[source] += 1
            geometry_sources.append(source)
        frame = LaneLegalFrame(image_id, width, height, tuple(markings), tuple(groups))
        if not geometry_sources:
            quality_tier = "unresolved"
        elif "classical_fallback" in geometry_sources:
            quality_tier = "low"
        elif all(source == "dual_model" for source in geometry_sources) and matched_distances and max(matched_distances) <= 0.04:
            quality_tier = "high"
        else:
            quality_tier = "medium"
        training_eligible = quality_tier in {"high", "medium"}
        quality_counts[quality_tier] += 1
        split_counts[row["proposed_split"]] += 1
        output_rows.append(
            {
                **row,
                "annotation_status": "machine_provisional",
                "markings": [value.to_dict() for value in frame.markings],
                "boundary_groups": [value.to_dict() for value in frame.boundary_groups],
                "machine_annotation": {
                    "human_verified": False,
                    "primary_model": primary_model,
                    "review_model": review_model,
                    "geometry_sources": geometry_sources,
                    "matched_normalized_distances": matched_distances,
                    "legal_semantics_policy": "pixel-heuristics-with-unknown-fallback-v1",
                    "quality_tier": quality_tier,
                    "training_eligible": training_eligible,
                },
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    eligible_output = Path(eligible_output_path) if eligible_output_path is not None else None
    eligible_rows = [row for row in output_rows if row["machine_annotation"]["training_eligible"]]
    if eligible_output is not None:
        eligible_output.parent.mkdir(parents=True, exist_ok=True)
        eligible_output.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in eligible_rows),
            encoding="utf-8",
        )
    return {
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "images": len(output_rows),
        "counts_by_split": dict(sorted(split_counts.items())),
        "geometry_sources": dict(sorted(source_counts.items())),
        "quality_tiers": dict(sorted(quality_counts.items())),
        "training_eligible_images": quality_counts["high"] + quality_counts["medium"],
        "training_eligible_counts_by_split": dict(
            sorted(Counter(row["proposed_split"] for row in eligible_rows).items())
        ),
        "frames_without_geometry": frames_without_geometry,
        "matched_lanes": len(distances),
        "mean_matched_normalized_distance": sum(distances) / len(distances) if distances else None,
        "primary_model": primary_model,
        "review_model": review_model,
        "output": str(output.resolve()),
        "output_sha256": _sha256(output),
        "eligible_output": str(eligible_output.resolve()) if eligible_output is not None else None,
        "eligible_output_sha256": _sha256(eligible_output) if eligible_output is not None else None,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eligible-output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = fuse_machine_annotations(
        args.manifest,
        args.primary,
        args.review,
        data_root=args.data_root,
        output_path=args.output,
        eligible_output_path=args.eligible_output,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
