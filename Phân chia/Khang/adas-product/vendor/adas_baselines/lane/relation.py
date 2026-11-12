# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/relation.py
"""Fail-closed track-to-lane relation and cut-in classification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from adas_baselines.contracts_v2 import TrackLaneRelation


class LaneRelationError(ValueError):
    """Raised when track/lane relation inputs violate the runtime contract."""


def _finite(value: Any, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LaneRelationError(f"{name} must be a finite number")
    result = float(value)
    if positive and result <= 0:
        raise LaneRelationError(f"{name} must be > 0")
    if non_negative and result < 0:
        raise LaneRelationError(f"{name} must be >= 0")
    return result


def _timestamp(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LaneRelationError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class TrackFootprint:
    track_id: str
    longitudinal_m: float
    lateral_m: float
    half_width_m: float
    lateral_velocity_mps: float
    uncertainty_m: float
    timestamp_ns: int

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise LaneRelationError("track_id must be a non-empty string")
        for name in ("longitudinal_m", "lateral_m", "lateral_velocity_mps"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        object.__setattr__(self, "half_width_m", _finite(self.half_width_m, "half_width_m", positive=True))
        object.__setattr__(self, "uncertainty_m", _finite(self.uncertainty_m, "uncertainty_m", non_negative=True))
        object.__setattr__(self, "timestamp_ns", _timestamp(self.timestamp_ns, "timestamp_ns"))


@dataclass(frozen=True, slots=True)
class _Boundary:
    points: tuple[tuple[float, float], ...]

    @property
    def minimum_x(self) -> float:
        return self.points[0][0]

    @property
    def maximum_x(self) -> float:
        return self.points[-1][0]

    def y_at(self, x: float) -> float:
        for first, second in zip(self.points, self.points[1:], strict=True):
            if first[0] <= x <= second[0]:
                scale = (x - first[0]) / (second[0] - first[0])
                return first[1] + scale * (second[1] - first[1])
        raise LaneRelationError("query is outside boundary coverage")


def _boundary(points: Sequence[Sequence[float]], name: str) -> _Boundary | None:
    if not points:
        return None
    normalized = []
    for index, point in enumerate(points):
        if not isinstance(point, Sequence) or len(point) < 2:
            raise LaneRelationError(f"{name}[{index}] must contain x and y")
        normalized.append((_finite(point[0], f"{name}[{index}].x"), _finite(point[1], f"{name}[{index}].y")))
    normalized.sort(key=lambda item: item[0])
    deduplicated = []
    for point in normalized:
        if deduplicated and point[0] == deduplicated[-1][0]:
            raise LaneRelationError(f"{name} contains duplicate longitudinal coordinates")
        deduplicated.append(point)
    if len(deduplicated) < 2:
        raise LaneRelationError(f"{name} needs at least two points")
    return _Boundary(tuple(deduplicated))


def _overlaps(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return min(first[1], second[1]) >= max(first[0], second[0])


def _unknown(track: TrackFootprint, now_ns: int, horizon_s: float, reason: str) -> TrackLaneRelation:
    return TrackLaneRelation(
        track.track_id,
        "UNKNOWN",
        None,
        None,
        None,
        horizon_s,
        None,
        track.uncertainty_m,
        (reason,),
        now_ns,
    )


def classify_track_lane_relation(
    *,
    track: TrackFootprint,
    left_boundary_ground_points_m: Sequence[Sequence[float]],
    right_boundary_ground_points_m: Sequence[Sequence[float]],
    lane_timestamp_ns: int,
    range_timestamp_ns: int,
    now_ns: int,
    calibration_valid: bool,
    stale_after_ms: float = 300.0,
    prediction_horizon_s: float = 2.0,
) -> TrackLaneRelation:
    """Classify current occupancy and lateral cut-in under a fresh full-lane corridor."""

    if not isinstance(track, TrackFootprint):
        raise LaneRelationError("track must be a TrackFootprint")
    now = _timestamp(now_ns, "now_ns")
    lane_timestamp = _timestamp(lane_timestamp_ns, "lane_timestamp_ns")
    range_timestamp = _timestamp(range_timestamp_ns, "range_timestamp_ns")
    stale_limit = _finite(stale_after_ms, "stale_after_ms", positive=True)
    horizon = _finite(prediction_horizon_s, "prediction_horizon_s", non_negative=True)
    if type(calibration_valid) is not bool:
        raise LaneRelationError("calibration_valid must be a boolean")
    if not calibration_valid:
        return _unknown(track, now, horizon, "CALIBRATION_UNAVAILABLE")

    timestamps = {
        "TRACK_STALE": track.timestamp_ns,
        "LANE_STALE": lane_timestamp,
        "RANGE_STALE": range_timestamp,
    }
    for reason, timestamp in timestamps.items():
        if timestamp > now:
            raise LaneRelationError(f"{reason.removesuffix('_STALE').lower()} timestamp is in the future")
        if (now - timestamp) / 1_000_000.0 > stale_limit:
            return _unknown(track, now, horizon, reason)

    left = _boundary(left_boundary_ground_points_m, "left_boundary_ground_points_m")
    right = _boundary(right_boundary_ground_points_m, "right_boundary_ground_points_m")
    if left is None or right is None:
        return _unknown(track, now, horizon, "LANE_BOUNDARY_INCOMPLETE")

    coverage_min = max(left.minimum_x, right.minimum_x)
    coverage_max = min(left.maximum_x, right.maximum_x)
    current_interval = (track.lateral_m - track.half_width_m, track.lateral_m + track.half_width_m)
    predicted_center = track.lateral_m + track.lateral_velocity_mps * horizon
    predicted_interval = (predicted_center - track.half_width_m, predicted_center + track.half_width_m)
    freshness_ms = max((now - timestamp) / 1_000_000.0 for timestamp in timestamps.values())
    if not coverage_min <= track.longitudinal_m <= coverage_max:
        return TrackLaneRelation(
            track.track_id,
            "OUTSIDE_COVERAGE",
            None,
            current_interval,
            predicted_interval,
            horizon,
            freshness_ms,
            track.uncertainty_m,
            ("LONGITUDINAL_OUTSIDE_LANE_COVERAGE",),
            now,
        )

    left_y = left.y_at(track.longitudinal_m)
    right_y = right.y_at(track.longitudinal_m)
    if left_y <= right_y:
        return _unknown(track, now, horizon, "INVALID_LANE_GEOMETRY")
    lane_interval = (right_y, left_y)
    lane_width = left_y - right_y
    if _overlaps(current_interval, lane_interval):
        relation = "SAME_LANE"
        reasons = ("FOOTPRINT_OVERLAPS_EGO_LANE",)
    elif _overlaps(predicted_interval, lane_interval):
        relation = "CUT_IN"
        reasons = ("PREDICTED_LATERAL_FOOTPRINT_OVERLAP",)
    else:
        lateral_gap = (
            current_interval[0] - lane_interval[1]
            if current_interval[0] > lane_interval[1]
            else lane_interval[0] - current_interval[1]
        )
        if lateral_gap <= lane_width:
            relation = "ADJACENT"
            reasons = ("WITHIN_ONE_LANE_WIDTH",)
        else:
            relation = "OUTSIDE_COVERAGE"
            reasons = ("LATERAL_OUTSIDE_ADJACENT_COVERAGE",)
    return TrackLaneRelation(
        track.track_id,
        relation,
        lane_interval,
        current_interval,
        predicted_interval,
        horizon,
        freshness_ms,
        track.uncertainty_m,
        reasons,
        now,
    )


__all__ = [
    "LaneRelationError",
    "TrackFootprint",
    "TrackLaneRelation",
    "classify_track_lane_relation",
]
