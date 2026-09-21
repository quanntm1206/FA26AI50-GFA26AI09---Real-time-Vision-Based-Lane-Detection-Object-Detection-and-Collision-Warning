"""Measure independent Lane Legal annotation agreement and create an adjudication queue."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence


SEMANTIC_FIELDS = ("color", "style", "multiplicity", "ego_relation", "direction_role")


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path} line {line_number} must contain an object")
        image_id = value.get("image_id")
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError(f"{path} line {line_number} is missing image_id")
        if image_id in rows:
            raise ValueError(f"{path} contains duplicate image_id: {image_id}")
        rows[image_id] = value
    return rows


def _points(raw: Any, *, image_id: str) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError(f"{image_id} contains a marking with fewer than two points")
    parsed: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{image_id} contains an invalid polyline point")
        x, y = point
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (x, y)):
            raise ValueError(f"{image_id} contains a non-finite polyline point")
        parsed.append((float(x), float(y)))
    return parsed


def _resample(points: list[tuple[float, float]], count: int = 32) -> list[tuple[float, float]]:
    lengths = [0.0]
    for first, second in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(first, second))
    total = lengths[-1]
    if total == 0:
        return [points[0]] * count
    samples: list[tuple[float, float]] = []
    segment = 0
    for index in range(count):
        target = total * index / (count - 1)
        while segment + 1 < len(lengths) and lengths[segment + 1] < target:
            segment += 1
        start_length, end_length = lengths[segment], lengths[segment + 1]
        ratio = 0.0 if end_length == start_length else (target - start_length) / (end_length - start_length)
        first, second = points[segment], points[segment + 1]
        samples.append((first[0] + (second[0] - first[0]) * ratio, first[1] + (second[1] - first[1]) * ratio))
    return samples


def _polyline_disagreement(
    primary: list[tuple[float, float]], review: list[tuple[float, float]], *, width: int, height: int
) -> float:
    first = _resample(primary)
    second = _resample(review)
    forward = sum(math.dist(left, right) for left, right in zip(first, second)) / len(first)
    reverse = sum(math.dist(left, right) for left, right in zip(first, reversed(second))) / len(first)
    diagonal = math.hypot(width, height)
    return min(forward, reverse) / diagonal if diagonal else math.inf


def _group_views(frame: dict[str, Any]) -> list[dict[str, Any]]:
    image_id = str(frame.get("image_id", ""))
    markings = frame.get("markings")
    groups = frame.get("boundary_groups")
    if not isinstance(markings, list) or not isinstance(groups, list):
        raise ValueError(f"{image_id} is missing markings or boundary_groups")
    marking_by_id = {item.get("marking_id"): item for item in markings if isinstance(item, dict)}
    views: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError(f"{image_id} contains an invalid boundary group")
        marking_ids = group.get("marking_ids")
        if not isinstance(marking_ids, list) or not marking_ids:
            raise ValueError(f"{image_id} contains a boundary group without markings")
        representative_id = group.get("ego_side_marking_id") or marking_ids[0]
        marking = marking_by_id.get(representative_id)
        if not isinstance(marking, dict):
            raise ValueError(f"{image_id} references a missing marking: {representative_id}")
        views.append(
            {
                "group_id": group.get("boundary_group_id"),
                "polyline": _points(marking.get("polyline_px"), image_id=image_id),
                "color": marking.get("color", "unknown"),
                "style": marking.get("style", "unknown"),
                "multiplicity": group.get("multiplicity", "unknown"),
                "ego_relation": group.get("ego_relation", "other"),
                "direction_role": group.get("direction_role", "unknown"),
            }
        )
    return views


def _kappa(primary: list[str], review: list[str]) -> float:
    if len(primary) != len(review):
        raise ValueError("kappa inputs must have equal length")
    if not primary:
        return 0.0
    observed = sum(left == right for left, right in zip(primary, review)) / len(primary)
    first_counts = Counter(primary)
    second_counts = Counter(review)
    categories = set(first_counts) | set(second_counts)
    expected = sum((first_counts[item] / len(primary)) * (second_counts[item] / len(review)) for item in categories)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1 - expected)


def evaluate_lane_legal_agreement(
    primary_manifest: str | Path,
    review_manifest: str | Path,
    *,
    primary_id: str,
    reviewer_id: str,
    semantic_kappa_threshold: float = 0.80,
    geometry_threshold: float = 0.01,
) -> dict[str, Any]:
    primary_id = primary_id.strip()
    reviewer_id = reviewer_id.strip()
    if not primary_id or not reviewer_id:
        raise ValueError("primary_id and reviewer_id are required")
    if primary_id == reviewer_id:
        raise ValueError("primary annotator and reviewer must be different people")
    if not -1 <= semantic_kappa_threshold <= 1:
        raise ValueError("semantic_kappa_threshold must be between -1 and 1")
    if geometry_threshold < 0:
        raise ValueError("geometry_threshold must be non-negative")

    primary_rows = _read_manifest(Path(primary_manifest))
    review_rows = _read_manifest(Path(review_manifest))
    semantic_pairs: dict[str, tuple[list[str], list[str]]] = {
        field: ([], []) for field in SEMANTIC_FIELDS
    }
    distances: list[float] = []
    queue: list[dict[str, Any]] = []
    matched_groups = 0
    unmatched_groups = 0
    reviewed_by_split: Counter[str] = Counter()
    reviewed_image_ids_by_split: defaultdict[str, list[str]] = defaultdict(list)

    for image_id in sorted(set(primary_rows) | set(review_rows)):
        primary_frame = primary_rows.get(image_id)
        review_frame = review_rows.get(image_id)
        if primary_frame is None or review_frame is None:
            present = primary_frame or review_frame
            missing_side = "primary" if primary_frame is None else "review"
            count = len(_group_views(present)) if present is not None else 0
            unmatched_groups += count
            queue.append({"image_id": image_id, "reason": "missing_frame", "missing_side": missing_side})
            continue
        width = primary_frame.get("width")
        height = primary_frame.get("height")
        if width != review_frame.get("width") or height != review_frame.get("height"):
            raise ValueError(f"image dimensions disagree for {image_id}")
        split = primary_frame.get("split")
        if split != review_frame.get("split") or split not in {"train", "val", "test"}:
            raise ValueError(f"dataset split disagrees or is invalid for {image_id}")
        reviewed_by_split[split] += 1
        reviewed_image_ids_by_split[split].append(image_id)
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError(f"invalid image dimensions for {image_id}")
        primary_groups = _group_views(primary_frame)
        review_groups = _group_views(review_frame)
        candidates = sorted(
            (
                _polyline_disagreement(first["polyline"], second["polyline"], width=width, height=height),
                first_index,
                second_index,
            )
            for first_index, first in enumerate(primary_groups)
            for second_index, second in enumerate(review_groups)
        )
        used_primary: set[int] = set()
        used_review: set[int] = set()
        for distance, first_index, second_index in candidates:
            if first_index in used_primary or second_index in used_review:
                continue
            used_primary.add(first_index)
            used_review.add(second_index)
            matched_groups += 1
            distances.append(distance)
            first = primary_groups[first_index]
            second = review_groups[second_index]
            disagreements: list[str] = []
            for field in SEMANTIC_FIELDS:
                left, right = str(first[field]), str(second[field])
                semantic_pairs[field][0].append(left)
                semantic_pairs[field][1].append(right)
                if left != right:
                    disagreements.append(field)
            if disagreements:
                queue.append(
                    {
                        "image_id": image_id,
                        "reason": "semantic_disagreement",
                        "fields": disagreements,
                        "primary_group_id": first["group_id"],
                        "review_group_id": second["group_id"],
                    }
                )
            if distance > geometry_threshold:
                queue.append(
                    {
                        "image_id": image_id,
                        "reason": "geometry_disagreement",
                        "normalized_distance": distance,
                        "primary_group_id": first["group_id"],
                        "review_group_id": second["group_id"],
                    }
                )
        for side, groups, used in (
            ("primary", primary_groups, used_primary),
            ("review", review_groups, used_review),
        ):
            for index, group in enumerate(groups):
                if index not in used:
                    unmatched_groups += 1
                    queue.append(
                        {"image_id": image_id, "reason": "unmatched_group", "side": side, "group_id": group["group_id"]}
                    )

    semantic_kappa = {
        field: _kappa(values[0], values[1]) for field, values in semantic_pairs.items()
    }
    mean_distance = sum(distances) / len(distances) if distances else None
    semantic_pass = bool(matched_groups) and all(value >= semantic_kappa_threshold for value in semantic_kappa.values())
    geometry_pass = mean_distance is not None and mean_distance <= geometry_threshold
    passed = semantic_pass and geometry_pass and unmatched_groups == 0 and not queue
    queue.sort(key=lambda item: (item["image_id"], item["reason"], str(item.get("group_id", ""))))
    return {
        "pass": passed,
        "annotators": {"primary": primary_id, "reviewer": reviewer_id},
        "thresholds": {
            "semantic_kappa_min": semantic_kappa_threshold,
            "mean_normalized_polyline_disagreement_max": geometry_threshold,
        },
        "semantic_kappa": semantic_kappa,
        "summary": {
            "primary_frames": len(primary_rows),
            "review_frames": len(review_rows),
            "reviewed_by_split": dict(sorted(reviewed_by_split.items())),
            "matched_groups": matched_groups,
            "unmatched_groups": unmatched_groups,
            "mean_normalized_polyline_disagreement": mean_distance,
            "adjudication_items": len(queue),
        },
        "reviewed_image_ids_by_split": {
            split: sorted(image_ids) for split, image_ids in sorted(reviewed_image_ids_by_split.items())
        },
        "adjudication_queue": queue,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--primary-id", required=True)
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--semantic-kappa-threshold", type=float, default=0.80)
    parser.add_argument("--geometry-threshold", type=float, default=0.01)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = evaluate_lane_legal_agreement(
        args.primary,
        args.review,
        primary_id=args.primary_id,
        reviewer_id=args.reviewer_id,
        semantic_kappa_threshold=args.semantic_kappa_threshold,
        geometry_threshold=args.geometry_threshold,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
