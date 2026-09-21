"""Dependency-free depth metrics used by smoke tests and evaluators.

LOCKED FOR FAIR COMPARISON: do not change masks, units, formulas, or validity
rules for a single model. Add experimental metrics separately.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Iterable, Sequence


def _flatten(values: Sequence[Sequence[float]]) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError("depth map must be a two-dimensional sequence")
    rows = list(values)
    if not rows:
        raise ValueError("depth map must not be empty")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("depth map rows must have equal non-zero width")
    return [float(value) for row in rows for value in row]


def compute_depth_metrics(
    prediction: Sequence[Sequence[float]],
    ground_truth: Sequence[Sequence[float]],
) -> dict[str, float | int]:
    """Compute common KITTI-style metrics over finite positive pixel pairs."""
    predicted = _flatten(prediction)
    expected = _flatten(ground_truth)
    prediction_shape = (len(prediction), len(prediction[0]))
    ground_truth_shape = (len(ground_truth), len(ground_truth[0]))
    if prediction_shape != ground_truth_shape:
        raise ValueError("prediction and ground truth must have identical shapes")

    pairs = [
        (pred, truth)
        for pred, truth in zip(predicted, expected, strict=True)
        if math.isfinite(pred) and math.isfinite(truth) and pred > 0 and truth > 0
    ]
    if not pairs:
        raise ValueError("no valid positive depth pairs")

    count = len(pairs)
    valid_ground_truth = sum(math.isfinite(truth) and truth > 0 for truth in expected)
    absolute = [abs(pred - truth) for pred, truth in pairs]
    squared = [(pred - truth) ** 2 for pred, truth in pairs]
    log_squared = [(math.log(pred) - math.log(truth)) ** 2 for pred, truth in pairs]
    ratios = [max(pred / truth, truth / pred) for pred, truth in pairs]
    return {
        "valid_pixels": count,
        "valid_ratio": count / valid_ground_truth,
        "mae": sum(absolute) / count,
        "abs_rel": sum(error / truth for error, (_, truth) in zip(absolute, pairs, strict=True)) / count,
        "sq_rel": sum(error / truth for error, (_, truth) in zip(squared, pairs, strict=True)) / count,
        "rmse": math.sqrt(sum(squared) / count),
        "rmse_log": math.sqrt(sum(log_squared) / count),
        "delta1": sum(ratio < 1.25 for ratio in ratios) / count,
        "delta2": sum(ratio < 1.25**2 for ratio in ratios) / count,
        "delta3": sum(ratio < 1.25**3 for ratio in ratios) / count,
    }


def object_distance_median(
    depth_map: Sequence[Sequence[float]],
    bbox_xyxy: tuple[float, float, float, float],
) -> float:
    """Return the median valid metric depth inside a clipped pixel-space box."""
    rows = list(depth_map)
    if not rows or not rows[0]:
        raise ValueError("depth map must not be empty")
    height, width = len(rows), len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("depth map rows must have equal width")
    xmin, ymin, xmax, ymax = bbox_xyxy
    left = max(0, min(width, math.floor(xmin)))
    top = max(0, min(height, math.floor(ymin)))
    right = max(0, min(width, math.ceil(xmax)))
    bottom = max(0, min(height, math.ceil(ymax)))
    if right <= left or bottom <= top:
        raise ValueError("bbox does not overlap the depth map")
    values: Iterable[float] = (
        float(rows[y][x]) for y in range(top, bottom) for x in range(left, right)
    )
    valid = [value for value in values if math.isfinite(value) and value > 0]
    if not valid:
        raise ValueError("bbox contains no valid metric depth")
    return float(median(valid))


def compute_object_distance_mae(
    predictions_m: Sequence[float], ground_truth_m: Sequence[float]
) -> dict[str, float | int]:
    """Compute metric object-distance MAE over aligned observations."""
    if len(predictions_m) != len(ground_truth_m):
        raise ValueError("predictions and ground truth must have identical lengths")
    if not predictions_m:
        raise ValueError("at least one object-distance pair is required")
    pairs = [(float(predicted), float(expected)) for predicted, expected in zip(predictions_m, ground_truth_m, strict=True)]
    if any(not math.isfinite(value) or value <= 0 for pair in pairs for value in pair):
        raise ValueError("object distances must be finite and positive")
    return {
        "count": len(pairs),
        "mae_m": sum(abs(predicted - expected) for predicted, expected in pairs) / len(pairs),
    }
