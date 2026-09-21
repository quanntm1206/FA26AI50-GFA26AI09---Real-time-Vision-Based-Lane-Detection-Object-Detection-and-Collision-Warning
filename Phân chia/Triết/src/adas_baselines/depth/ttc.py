"""Time-to-collision estimation from timestamped object-distance history.

LOCKED INTEGRATION CONVENTION: do not change TTC null semantics, closing-speed
sign, or warning levels locally because downstream comparisons depend on them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Sequence


TTC_METHODS = (
    "finite_difference",
    "linear_regression",
    "theil_sen",
    "kalman_constant_velocity",
)


@dataclass(frozen=True, slots=True)
class DistanceObservation:
    timestamp_seconds: float
    distance_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp_seconds) or self.timestamp_seconds < 0:
            raise ValueError("timestamp_seconds must be finite and non-negative")
        if not math.isfinite(self.distance_m) or self.distance_m <= 0:
            raise ValueError("distance_m must be finite and positive")


@dataclass(frozen=True, slots=True)
class TtcEstimate:
    distance_m: float
    relative_speed_mps: float
    ttc_seconds: float | None
    reason: str


def estimate_ttc(
    observations: Sequence[DistanceObservation],
    *,
    method: str = "linear_regression",
    closing_epsilon_mps: float = 0.05,
) -> TtcEstimate:
    """Estimate TTC with one of the four locked research baselines."""
    if len(observations) < 2:
        raise ValueError("at least two distance observations are required")
    if closing_epsilon_mps < 0:
        raise ValueError("closing_epsilon_mps must be non-negative")
    if any(
        current.timestamp_seconds <= previous.timestamp_seconds
        for previous, current in zip(observations, observations[1:])
    ):
        raise ValueError("observation timestamps must be strictly increasing")

    if method not in TTC_METHODS:
        raise ValueError(f"unsupported TTC method: {method}")

    times = [item.timestamp_seconds for item in observations]
    distances = [item.distance_m for item in observations]

    if method == "finite_difference":
        duration = times[-1] - times[-2]
        slope = (distances[-1] - distances[-2]) / duration
    elif method == "linear_regression":
        slope = _least_squares_slope(times, distances)
    elif method == "theil_sen":
        slope = median(
            (distances[right] - distances[left]) / (times[right] - times[left])
            for left in range(len(times) - 1)
            for right in range(left + 1, len(times))
        )
    else:
        slope = _kalman_velocity(times, distances)

    closing_speed = -slope
    current_distance = distances[-1]
    if closing_speed <= closing_epsilon_mps:
        return TtcEstimate(current_distance, closing_speed, None, "not_closing")
    return TtcEstimate(current_distance, closing_speed, current_distance / closing_speed, "closing")


def _least_squares_slope(times: Sequence[float], distances: Sequence[float]) -> float:
    mean_time = sum(times) / len(times)
    mean_distance = sum(distances) / len(distances)
    denominator = sum((time - mean_time) ** 2 for time in times)
    if denominator == 0:
        raise ValueError("observation timestamps must span a positive duration")
    return sum(
        (time - mean_time) * (distance - mean_distance)
        for time, distance in zip(times, distances, strict=True)
    ) / denominator


def _kalman_velocity(times: Sequence[float], distances: Sequence[float]) -> float:
    """Return the velocity state of a small 1-D constant-velocity Kalman filter."""
    position = distances[0]
    velocity = (distances[1] - distances[0]) / (times[1] - times[0])
    covariance = [[10.0, 0.0], [0.0, 10.0]]
    process_noise = 0.05
    measurement_noise = 1.0
    for index in range(1, len(times)):
        dt = times[index] - times[index - 1]
        position += velocity * dt
        p00 = covariance[0][0] + dt * (covariance[1][0] + covariance[0][1]) + dt * dt * covariance[1][1] + process_noise
        p01 = covariance[0][1] + dt * covariance[1][1]
        p10 = covariance[1][0] + dt * covariance[1][1]
        p11 = covariance[1][1] + process_noise
        innovation = distances[index] - position
        innovation_covariance = p00 + measurement_noise
        gain_position = p00 / innovation_covariance
        gain_velocity = p10 / innovation_covariance
        position += gain_position * innovation
        velocity += gain_velocity * innovation
        covariance = [
            [(1.0 - gain_position) * p00, (1.0 - gain_position) * p01],
            [p10 - gain_velocity * p00, p11 - gain_velocity * p01],
        ]
    return velocity


def classify_warning(
    *,
    distance_m: float,
    ttc_seconds: float | None,
    in_ego_path: bool,
    warning_ttc_seconds: float = 1.5,
    caution_ttc_seconds: float = 3.0,
    emergency_distance_m: float = 3.0,
) -> str:
    """Classify a deterministic baseline warning for controlled comparisons."""
    if distance_m <= 0 or not math.isfinite(distance_m):
        raise ValueError("distance_m must be finite and positive")
    if warning_ttc_seconds <= 0 or caution_ttc_seconds <= warning_ttc_seconds:
        raise ValueError("TTC thresholds must satisfy 0 < warning < caution")
    if emergency_distance_m <= 0:
        raise ValueError("emergency_distance_m must be positive")
    if not in_ego_path:
        return "safe"
    if distance_m <= emergency_distance_m:
        return "warning"
    if ttc_seconds is None:
        return "safe"
    if not math.isfinite(ttc_seconds) or ttc_seconds < 0:
        raise ValueError("ttc_seconds must be finite and non-negative or null")
    if ttc_seconds <= warning_ttc_seconds:
        return "warning"
    if ttc_seconds <= caution_ttc_seconds:
        return "caution"
    return "safe"


def compute_ttc_mae(
    predictions_seconds: Sequence[float | None],
    ground_truth_seconds: Sequence[float | None],
) -> dict[str, float | int]:
    """Compute TTC MAE where both predicted and oracle TTC are finite."""
    if len(predictions_seconds) != len(ground_truth_seconds):
        raise ValueError("predictions and ground truth must have identical lengths")
    pairs: list[tuple[float, float]] = []
    for predicted, expected in zip(predictions_seconds, ground_truth_seconds, strict=True):
        if predicted is None or expected is None:
            continue
        predicted_value, expected_value = float(predicted), float(expected)
        if not math.isfinite(predicted_value) or not math.isfinite(expected_value):
            continue
        if predicted_value < 0 or expected_value < 0:
            raise ValueError("TTC values must be non-negative")
        pairs.append((predicted_value, expected_value))
    if not pairs:
        raise ValueError("no finite TTC pairs are available")
    return {
        "count": len(pairs),
        "mae_seconds": sum(abs(predicted - expected) for predicted, expected in pairs) / len(pairs),
    }
