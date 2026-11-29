"""Geometry and split utilities for public nuScenes TTC experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import statistics
from typing import Any, Mapping, Sequence

import numpy as np


Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Bounds = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class CausalExpansionEstimate:
    rate: float | None
    uncertainty: float | None
    support: int
    reason: str


def quaternion_rotation_matrix(rotation_wxyz: Sequence[float]) -> np.ndarray:
    if len(rotation_wxyz) != 4:
        raise ValueError("quaternion must contain four values in wxyz order")
    w, x, y, z = (float(value) for value in rotation_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be finite and non-zero")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def global_to_ego(
    point_global: Sequence[float],
    *,
    ego_translation: Sequence[float],
    ego_rotation_wxyz: Sequence[float],
) -> Vector3:
    point = _vector3(point_global, "point_global")
    translation = _vector3(ego_translation, "ego_translation")
    rotation = quaternion_rotation_matrix(ego_rotation_wxyz)
    local = rotation.T @ (point - translation)
    return (float(local[0]), float(local[1]), float(local[2]))


def project_box_to_image(
    *,
    translation_global: Sequence[float],
    size_wlh: Sequence[float],
    rotation_global_wxyz: Sequence[float],
    ego_translation: Sequence[float],
    ego_rotation_wxyz: Sequence[float],
    sensor_translation: Sequence[float],
    sensor_rotation_wxyz: Sequence[float],
    camera_intrinsic: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
    minimum_depth: float = 0.1,
) -> Bounds | None:
    """Project a nuScenes 3-D annotation box to a clipped camera bbox."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    center = _vector3(translation_global, "translation_global")
    size = _vector3(size_wlh, "size_wlh")
    if np.any(size <= 0.0):
        raise ValueError("box size must be positive")
    box_rotation = quaternion_rotation_matrix(rotation_global_wxyz)
    ego_rotation = quaternion_rotation_matrix(ego_rotation_wxyz)
    sensor_rotation = quaternion_rotation_matrix(sensor_rotation_wxyz)
    ego_translation_array = _vector3(ego_translation, "ego_translation")
    sensor_translation_array = _vector3(sensor_translation, "sensor_translation")
    intrinsic = np.asarray(camera_intrinsic, dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
        raise ValueError("camera_intrinsic must be a finite 3x3 matrix")

    half_width, half_length, half_height = size / 2.0
    local_corners = np.asarray(
        [
            (sx * half_width, sy * half_length, sz * half_height)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    ).T
    global_corners = box_rotation @ local_corners + center.reshape(3, 1)
    ego_corners = ego_rotation.T @ (
        global_corners - ego_translation_array.reshape(3, 1)
    )
    sensor_corners = sensor_rotation.T @ (
        ego_corners - sensor_translation_array.reshape(3, 1)
    )
    visible = sensor_corners[2, :] > float(minimum_depth)
    if int(np.count_nonzero(visible)) < 2:
        return None
    projected = intrinsic @ sensor_corners[:, visible]
    projected[:2, :] /= projected[2:3, :]
    x_values = projected[0, :]
    y_values = projected[1, :]
    left = max(0.0, float(np.min(x_values)))
    top = max(0.0, float(np.min(y_values)))
    right = min(float(image_width), float(np.max(x_values)))
    bottom = min(float(image_height), float(np.max(y_values)))
    if right - left < 1.0 or bottom - top < 1.0:
        return None
    return (left, top, right, bottom)


def split_scene_tokens(
    event_counts: Mapping[str, int],
    *,
    dev_fraction: float,
    seed: int,
    minimum_scenes_per_split: int = 10,
) -> dict[str, tuple[str, ...]]:
    """Create a deterministic, sequence-disjoint split balanced by event count."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be within (0, 1)")
    eligible = {
        str(token): int(count)
        for token, count in event_counts.items()
        if int(count) > 0
    }
    minimum_total = minimum_scenes_per_split * 2
    if len(eligible) < minimum_total:
        raise ValueError(
            f"at least {minimum_total} positive-event scenes are required"
        )
    dev_target = round(len(eligible) * dev_fraction)
    dev_target = max(minimum_scenes_per_split, dev_target)
    dev_target = min(len(eligible) - minimum_scenes_per_split, dev_target)
    validation_target = len(eligible) - dev_target

    randomizer = random.Random(seed)
    ranked = list(eligible.items())
    randomizer.shuffle(ranked)
    ranked.sort(key=lambda item: item[1], reverse=True)
    dev: list[str] = []
    validation: list[str] = []
    dev_events = 0
    validation_events = 0
    for token, count in ranked:
        if len(dev) >= dev_target:
            destination = validation
        elif len(validation) >= validation_target:
            destination = dev
        else:
            dev_load = dev_events / dev_target
            validation_load = validation_events / validation_target
            destination = dev if dev_load <= validation_load else validation
        destination.append(token)
        if destination is dev:
            dev_events += count
        else:
            validation_events += count
    return {
        "research_dev": tuple(sorted(dev)),
        "sealed_validation": tuple(sorted(validation)),
    }


def centered_ttc_events(
    rows: Sequence[Mapping[str, Any]],
    *,
    maximum_ttc_seconds: float,
    closing_epsilon_mps: float,
    ego_path_half_width_m: float,
    minimum_bbox_height_px: float,
) -> tuple[dict[str, Any], ...]:
    """Build centered GT TTC events from sequence-disjoint nuScenes tracks."""
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["scene_token"]), str(row["instance_token"]))
        grouped.setdefault(key, []).append(row)
    events: list[dict[str, Any]] = []
    for track_rows in grouped.values():
        ordered = sorted(track_rows, key=lambda item: float(item["timestamp_seconds"]))
        for previous, current, following in zip(
            ordered, ordered[1:], ordered[2:], strict=False
        ):
            previous_time = float(previous["timestamp_seconds"])
            current_time = float(current["timestamp_seconds"])
            following_time = float(following["timestamp_seconds"])
            if not previous_time < current_time < following_time:
                continue
            distance = float(current["longitudinal_distance_m"])
            lateral = float(current["lateral_distance_m"])
            bbox_height = float(current["bbox_height_px"])
            if (
                not math.isfinite(distance)
                or distance <= 0.0
                or not math.isfinite(lateral)
                or abs(lateral) > ego_path_half_width_m
                or not math.isfinite(bbox_height)
                or bbox_height < minimum_bbox_height_px
            ):
                continue
            previous_distance = float(previous["longitudinal_distance_m"])
            following_distance = float(following["longitudinal_distance_m"])
            elapsed = following_time - previous_time
            closing_speed = -(following_distance - previous_distance) / elapsed
            if not math.isfinite(closing_speed) or closing_speed <= closing_epsilon_mps:
                continue
            oracle_ttc = distance / closing_speed
            if not math.isfinite(oracle_ttc) or not 0.0 < oracle_ttc <= maximum_ttc_seconds:
                continue
            events.append(
                {
                    **dict(current),
                    "oracle_ttc_seconds": oracle_ttc,
                    "oracle_closing_speed_mps": closing_speed,
                    "oracle_first_sample_token": str(previous["sample_token"]),
                    "oracle_last_sample_token": str(following["sample_token"]),
                    "oracle_first_timestamp_seconds": previous_time,
                    "oracle_last_timestamp_seconds": following_time,
                }
            )
    events.sort(
        key=lambda item: (
            str(item["scene_token"]),
            float(item["timestamp_seconds"]),
            str(item["instance_token"]),
        )
    )
    return tuple(events)


def causal_bbox_angular_expansion(
    *,
    previous_bbox: Sequence[float],
    current_bbox: Sequence[float],
    elapsed_seconds: float,
) -> float:
    """Estimate angular-size growth using only previous and current bboxes."""
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError("elapsed_seconds must be finite and positive")
    previous_area = _bbox_area(previous_bbox, "previous_bbox")
    current_area = _bbox_area(current_bbox, "current_bbox")
    return 0.5 * math.log(current_area / previous_area) / elapsed


def aggregate_multiscale_expansion(
    detector_rates: Sequence[float | None], *, bbox_rate: float | None
) -> float | None:
    """Return the robust median of positive causal expansion estimates."""
    values: list[float] = []
    for value in (*detector_rates, bbox_rate):
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number) and number > 1e-9:
            values.append(number)
    return statistics.median(values) if values else None


def causal_robust_expansion(
    history: Sequence[tuple[float, float | None]],
    *,
    horizon_seconds: float,
    decay_seconds: float,
    minimum_support: int,
    maximum_relative_mad: float,
) -> CausalExpansionEstimate:
    """Smooth positive bbox expansion with a causal time-weighted median."""
    horizon = _positive_scalar(horizon_seconds, "horizon_seconds")
    decay = _positive_scalar(decay_seconds, "decay_seconds")
    if minimum_support < 1:
        raise ValueError("minimum_support must be positive")
    uncertainty_limit = float(maximum_relative_mad)
    if not math.isfinite(uncertainty_limit) or uncertainty_limit < 0.0:
        raise ValueError("maximum_relative_mad must be finite and non-negative")
    if not history:
        return CausalExpansionEstimate(None, None, 0, "insufficient_support")

    normalized: list[tuple[float, float | None]] = []
    previous_timestamp: float | None = None
    for timestamp_raw, rate_raw in history:
        timestamp = float(timestamp_raw)
        if not math.isfinite(timestamp):
            raise ValueError("timestamps must be finite")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("timestamps must be strictly increasing")
        previous_timestamp = timestamp
        if rate_raw is None:
            normalized.append((timestamp, None))
            continue
        rate = float(rate_raw)
        if not math.isfinite(rate):
            raise ValueError("rates must be finite or null")
        normalized.append((timestamp, rate))

    current_timestamp = normalized[-1][0]
    supported = [
        (timestamp, rate)
        for timestamp, rate in normalized
        if current_timestamp - timestamp <= horizon and rate is not None and rate > 1e-9
    ]
    if len(supported) < minimum_support:
        return CausalExpansionEstimate(
            None, None, len(supported), "insufficient_support"
        )

    weighted_rates = [
        (rate, math.exp(-(current_timestamp - timestamp) / decay))
        for timestamp, rate in supported
    ]
    center = _weighted_median(weighted_rates)
    # Keep uncertainty robust to a single extreme rate even when recency weighting
    # makes the newest observation dominate the center estimate.
    relative_mad = statistics.median(
        abs(rate - center) for rate, _ in weighted_rates
    ) / max(center, 1e-9)
    if relative_mad > uncertainty_limit:
        return CausalExpansionEstimate(
            None, relative_mad, len(supported), "uncertain"
        )
    return CausalExpansionEstimate(center, relative_mad, len(supported), "finite")


def _vector3(values: Sequence[float], name: str) -> np.ndarray:
    if len(values) != 3:
        raise ValueError(f"{name} must contain three values")
    result = np.asarray(tuple(float(value) for value in values), dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _bbox_area(values: Sequence[float], name: str) -> float:
    if len(values) != 4:
        raise ValueError(f"{name} must contain four values")
    left, top, right, bottom = (float(value) for value in values)
    area = (right - left) * (bottom - top)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f"{name} must have positive finite area")
    return area


def _positive_scalar(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _weighted_median(values: Sequence[tuple[float, float]]) -> float:
    ordered = sorted((float(value), float(weight)) for value, weight in values)
    total_weight = sum(weight for _, weight in ordered)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("weighted median requires positive finite weight")
    midpoint = total_weight / 2.0
    cumulative = 0.0
    for value, weight in ordered:
        if not math.isfinite(value) or not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("weighted median values and weights must be finite")
        cumulative += weight
        if cumulative >= midpoint:
            return value
    return ordered[-1][0]


__all__ = [
    "CausalExpansionEstimate",
    "aggregate_multiscale_expansion",
    "causal_bbox_angular_expansion",
    "causal_robust_expansion",
    "centered_ttc_events",
    "global_to_ego",
    "project_box_to_image",
    "quaternion_rotation_matrix",
    "split_scene_tokens",
]
