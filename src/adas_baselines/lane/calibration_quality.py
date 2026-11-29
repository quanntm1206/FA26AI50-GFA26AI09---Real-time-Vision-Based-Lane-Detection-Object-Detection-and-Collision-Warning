"""Fail-closed quality checks for checkerboard camera calibration captures."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from typing import Any, Mapping, Sequence, TypeVar


class CalibrationQualityError(ValueError):
    """Raised when calibration evidence cannot satisfy the frozen protocol."""


_Record = TypeVar("_Record", bound=Mapping[str, Any])


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CalibrationQualityError(f"{field} must be a finite number")
    return float(value)


def _shoelace_area(points: Sequence[tuple[float, float]]) -> float:
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def describe_capture(
    corners: Any,
    *,
    image_size: tuple[int, int],
    columns: int,
    rows: int,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe checkerboard pose diversity using image-space, unitless proxies."""

    width, height = image_size
    if width <= 0 or height <= 0 or columns < 2 or rows < 2:
        raise CalibrationQualityError("image size and checkerboard dimensions must be positive")
    try:
        points = [(float(point[0]), float(point[1])) for point in corners.reshape(-1, 2)]
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise CalibrationQualityError("corners must be an array shaped as checkerboard x/y points") from exc
    if len(points) != columns * rows:
        raise CalibrationQualityError(f"expected {columns * rows} corners, got {len(points)}")
    if any(not math.isfinite(value) for point in points for value in point):
        raise CalibrationQualityError("corner coordinates must be finite")

    center_x = sum(point[0] for point in points) / len(points)
    center_y = sum(point[1] for point in points) / len(points)
    center_x_norm = center_x / width
    center_y_norm = center_y / height
    center_min = _finite_number(thresholds["center_min"], "center_min")
    center_max = _finite_number(thresholds["center_max"], "center_max")
    if not 0.0 < center_min < center_max < 1.0:
        raise CalibrationQualityError("center thresholds must satisfy 0 < min < max < 1")
    if center_min <= center_x_norm <= center_max and center_min <= center_y_norm <= center_max:
        position_bin = "center"
    else:
        vertical = "top" if center_y_norm < 0.5 else "bottom"
        horizontal = "left" if center_x_norm < 0.5 else "right"
        position_bin = f"{vertical}_{horizontal}"

    outer = (points[0], points[columns - 1], points[-1], points[-columns])
    board_area_ratio = _shoelace_area(outer) / float(width * height)
    far_max = _finite_number(thresholds["far_area_ratio_max"], "far_area_ratio_max")
    near_min = _finite_number(thresholds["near_area_ratio_min"], "near_area_ratio_min")
    if not 0.0 < far_max < near_min < 1.0:
        raise CalibrationQualityError("scale thresholds must satisfy 0 < far < near < 1")
    scale_bin = "far" if board_area_ratio <= far_max else "near" if board_area_ratio >= near_min else "mid"

    top_left, top_right = points[0], points[columns - 1]
    bottom_left, bottom_right = points[-columns], points[-1]
    roll_deg = math.degrees(math.atan2(top_right[1] - top_left[1], top_right[0] - top_left[0]))
    roll_min = _finite_number(thresholds["roll_min_abs_deg"], "roll_min_abs_deg")
    roll_bin = "clockwise" if roll_deg >= roll_min else "counterclockwise" if roll_deg <= -roll_min else "level"

    top_width = math.dist(top_left, top_right)
    bottom_width = math.dist(bottom_left, bottom_right)
    if top_width <= 0.0 or bottom_width <= 0.0:
        raise CalibrationQualityError("checkerboard row width must be positive")
    pitch_log_ratio = math.log(bottom_width / top_width)
    pitch_min = _finite_number(thresholds["pitch_min_abs_log_ratio"], "pitch_min_abs_log_ratio")
    pitch_bin = "positive" if pitch_log_ratio >= pitch_min else "negative" if pitch_log_ratio <= -pitch_min else "neutral"

    return {
        "centroid_normalized": {"x": center_x_norm, "y": center_y_norm},
        "board_area_ratio": board_area_ratio,
        "roll_deg": roll_deg,
        "pitch_log_width_ratio": pitch_log_ratio,
        "position_bin": position_bin,
        "scale_bin": scale_bin,
        "roll_bin": roll_bin,
        "pitch_bin": pitch_bin,
    }


def assess_capture_diversity(
    descriptors: Sequence[Mapping[str, Any]],
    requirements: Mapping[str, Any],
) -> dict[str, Any]:
    """Count protocol bins and fail when any required pose category is absent."""

    dimensions = {
        "position": ("position_bin", "required_position_bins"),
        "scale": ("scale_bin", "required_scale_bins"),
        "roll": ("roll_bin", "required_roll_bins"),
        "pitch": ("pitch_bin", "required_pitch_bins"),
    }
    counts: dict[str, dict[str, int]] = {}
    missing: dict[str, list[str]] = {}
    for dimension, (descriptor_key, requirement_key) in dimensions.items():
        observed = Counter(str(item.get(descriptor_key, "missing")) for item in descriptors)
        required = [str(value) for value in requirements.get(requirement_key, [])]
        counts[dimension] = dict(sorted(observed.items()))
        absent = [value for value in required if observed[value] == 0]
        if absent:
            missing[dimension] = absent
    return {
        "status": "pass" if not missing else "fail",
        "views_assessed": len(descriptors),
        "counts": counts,
        "missing_bins": missing,
    }


def split_calibration_holdout(
    records: Sequence[_Record],
    *,
    holdout_fraction: float,
    minimum_calibration_views: int,
    minimum_holdout_views: int,
) -> tuple[list[_Record], list[_Record]]:
    """Create a deterministic, input-order-independent calibration/holdout split."""

    if not 0.0 < holdout_fraction < 1.0:
        raise CalibrationQualityError("holdout_fraction must be between zero and one")
    if minimum_calibration_views < 1 or minimum_holdout_views < 1:
        raise CalibrationQualityError("minimum calibration and holdout views must be positive")
    minimum_total = minimum_calibration_views + minimum_holdout_views
    if len(records) < minimum_total:
        raise CalibrationQualityError(f"need at least {minimum_total} valid views for calibration and holdout")

    keyed: list[tuple[str, _Record]] = []
    identifiers = set()
    for record in records:
        identifier = record.get("sha256")
        if not isinstance(identifier, str) or not identifier:
            raise CalibrationQualityError("each capture record must contain a non-empty sha256")
        if identifier in identifiers:
            raise CalibrationQualityError(f"duplicate capture sha256: {identifier}")
        identifiers.add(identifier)
        rank = hashlib.sha256(identifier.encode("ascii", errors="strict")).hexdigest()
        keyed.append((rank, record))
    keyed.sort(key=lambda pair: (pair[0], str(pair[1]["sha256"])))

    desired_holdout = max(minimum_holdout_views, int(round(len(records) * holdout_fraction)))
    holdout_count = min(desired_holdout, len(records) - minimum_calibration_views)
    holdout = [record for _, record in keyed[:holdout_count]]
    calibration = [record for _, record in keyed[holdout_count:]]
    return calibration, holdout


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_reprojection_errors(
    records: Sequence[Mapping[str, Any]],
    *,
    quality_target_px: float,
    hard_gate_px: float,
    outlier_threshold_px: float,
) -> dict[str, Any]:
    """Summarize image-space error without implying physical centimetre accuracy."""

    if not records:
        raise CalibrationQualityError("at least one reprojection record is required")
    quality_target = _finite_number(quality_target_px, "quality_target_px")
    hard_gate = _finite_number(hard_gate_px, "hard_gate_px")
    outlier_threshold = _finite_number(outlier_threshold_px, "outlier_threshold_px")
    if not 0.0 < quality_target <= hard_gate or outlier_threshold <= 0.0:
        raise CalibrationQualityError("reprojection thresholds must be positive and target <= hard gate")

    normalized = []
    for record in records:
        path = record.get("path")
        if not isinstance(path, str) or not path:
            raise CalibrationQualityError("each reprojection record must contain a path")
        normalized.append({"path": path, "error_px": _finite_number(record.get("error_px"), "error_px")})
    errors = [record["error_px"] for record in normalized]
    mean = sum(errors) / len(errors)
    return {
        "count": len(errors),
        "mean_px": mean,
        "p95_px": _percentile(errors, 0.95),
        "max_px": max(errors),
        "quality_target_px": quality_target,
        "hard_gate_px": hard_gate,
        "outlier_threshold_px": outlier_threshold,
        "quality_target_met": mean <= quality_target,
        "hard_gate_pass": mean <= hard_gate,
        "outliers": [record for record in normalized if record["error_px"] > outlier_threshold],
    }


__all__ = [
    "CalibrationQualityError",
    "assess_capture_diversity",
    "describe_capture",
    "split_calibration_holdout",
    "summarize_reprojection_errors",
]
