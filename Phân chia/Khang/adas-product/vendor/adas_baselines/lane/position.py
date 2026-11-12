# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/position.py
"""Metric ego-lane positioning and fail-closed lane warning state logic."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

from adas_baselines.contracts_v2 import LaneAlert, LanePositionEstimate

from .intrusion import VehicleProfile


class LanePositionError(ValueError):
    """Raised when metric lane-position inputs are malformed."""


def _finite(value: Any, name: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LanePositionError(f"{name} must be a finite number")
    result = float(value)
    if non_negative and result < 0:
        raise LanePositionError(f"{name} must be >= 0")
    return result


def _timestamp(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LanePositionError("timestamp_ns must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class _BoundaryFit:
    points: tuple[tuple[float, float], ...]

    def _segment(self, x: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if len(self.points) == 1:
            return None
        if x <= self.points[0][0]:
            return self.points[0], self.points[1]
        if x >= self.points[-1][0]:
            return self.points[-2], self.points[-1]
        for left, right in zip(self.points, self.points[1:], strict=True):
            if left[0] <= x <= right[0]:
                return left, right
        raise AssertionError("sorted boundary points must contain the query segment")

    def y_at(self, x: float) -> float:
        segment = self._segment(x)
        if segment is None:
            return self.points[0][1]
        left, right = segment
        scale = (x - left[0]) / (right[0] - left[0])
        return left[1] + scale * (right[1] - left[1])

    def slope_at(self, x: float) -> float:
        segment = self._segment(x)
        if segment is None:
            return 0.0
        left, right = segment
        return (right[1] - left[1]) / (right[0] - left[0])


def _fit_boundary(points: Sequence[Sequence[float]], name: str) -> _BoundaryFit | None:
    if not points:
        return None
    parsed: list[tuple[float, float]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise LanePositionError(f"{name}[{index}] must contain x, y and z")
        x = _finite(point[0], f"{name}[{index}].x")
        y = _finite(point[1], f"{name}[{index}].y")
        z = _finite(point[2], f"{name}[{index}].z")
        if abs(z) <= 0.25:
            parsed.append((x, y))
    if not parsed:
        return None
    grouped: dict[float, list[float]] = {}
    for x, y in parsed:
        grouped.setdefault(x, []).append(y)
    ordered = tuple(
        (x, sum(values) / len(values))
        for x, values in sorted(grouped.items())
    )
    return _BoundaryFit(ordered)


def _unknown(timestamp_ns: int, reason: str) -> LanePositionEstimate:
    return LanePositionEstimate(
        None, None, None, None, None, None, None, None, None, None, None,
        "UNKNOWN", (reason,), timestamp_ns,
    )


def estimate_lane_position(
    *,
    left_boundary_ground_points_m: Sequence[Sequence[float]],
    right_boundary_ground_points_m: Sequence[Sequence[float]],
    vehicle_profile: VehicleProfile,
    calibration_valid: bool,
    road_plane_confidence: float,
    uncertainty_m: float | None,
    lateral_velocity_mps: float | None,
    timestamp_ns: int,
) -> LanePositionEstimate:
    """Measure footprint clearance, intrusion, centering, heading, and TLC."""

    if not isinstance(vehicle_profile, VehicleProfile):
        raise LanePositionError("vehicle_profile must be a VehicleProfile")
    timestamp = _timestamp(timestamp_ns)
    if type(calibration_valid) is not bool:
        raise LanePositionError("calibration_valid must be a boolean")
    road_confidence = _finite(road_plane_confidence, "road_plane_confidence")
    if not calibration_valid:
        return _unknown(timestamp, "CALIBRATION_UNAVAILABLE")
    if road_confidence < 0.5:
        return _unknown(timestamp, "ROAD_PLANE_LOW_CONFIDENCE")

    left = _fit_boundary(left_boundary_ground_points_m, "left_boundary_ground_points_m")
    right = _fit_boundary(right_boundary_ground_points_m, "right_boundary_ground_points_m")
    if left is None and right is None:
        return _unknown(timestamp, "LANE_BOUNDARIES_UNAVAILABLE")

    uncertainty = None if uncertainty_m is None else _finite(uncertainty_m, "uncertainty_m", non_negative=True)
    lateral_velocity = (
        None if lateral_velocity_mps is None else _finite(lateral_velocity_mps, "lateral_velocity_mps")
    )
    footprint = tuple(
        (x, y + vehicle_profile.camera_lateral_offset_m)
        for x, y in vehicle_profile.ego_footprint_polygon_m
    )
    left_clearance = None if left is None else min(left.y_at(x) - y for x, y in footprint)
    right_clearance = None if right is None else min(y - right.y_at(x) for x, y in footprint)
    left_intrusion = None if left_clearance is None else max(0.0, -left_clearance)
    right_intrusion = None if right_clearance is None else max(0.0, -right_clearance)

    lane_width = None
    center_offset = None
    correction = None
    heading_error = None
    reasons: list[str] = []
    reference_x = vehicle_profile.front_axle_offset_m
    if left is None:
        reasons.append("LEFT_BOUNDARY_UNAVAILABLE")
    if right is None:
        reasons.append("RIGHT_BOUNDARY_UNAVAILABLE")
    if left is not None and right is not None:
        left_y = left.y_at(reference_x)
        right_y = right.y_at(reference_x)
        lane_width = left_y - right_y
        if lane_width <= 0:
            return _unknown(timestamp, "INVALID_LANE_GEOMETRY")
        lane_center = (left_y + right_y) / 2.0
        ego_center_y = vehicle_profile.camera_lateral_offset_m
        center_offset = ego_center_y - lane_center
        correction = -center_offset
        center_slope = (left.slope_at(reference_x) + right.slope_at(reference_x)) / 2.0
        heading_error = -math.degrees(math.atan(center_slope))

    tlc = None
    if lateral_velocity is not None and abs(lateral_velocity) > 1e-6:
        if lateral_velocity > 0 and left_clearance is not None:
            tlc = max(0.0, left_clearance) / lateral_velocity
        elif lateral_velocity < 0 and right_clearance is not None:
            tlc = max(0.0, right_clearance) / abs(lateral_velocity)

    return LanePositionEstimate(
        lane_width,
        center_offset,
        left_clearance,
        right_clearance,
        left_intrusion,
        right_intrusion,
        correction,
        heading_error,
        lateral_velocity,
        tlc,
        uncertainty,
        "CENTERED",
        tuple(reasons),
        timestamp,
    )


@dataclass(frozen=True, slots=True)
class LaneWarningConfig:
    approach_clearance_m: float = 0.15
    approach_tlc_s: float = 2.0
    approach_hold_s: float = 0.5
    intrusion_threshold_m: float = 0.05
    intrusion_hold_s: float = 0.3
    severe_intrusion_m: float = 0.20
    recovery_hold_s: float = 0.5
    numeric_uncertainty_max_m: float = 0.10

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _finite(getattr(self, name), name, non_negative=True)
            object.__setattr__(self, name, value)


class LaneWarningStateMachine:
    """Apply persistence, severity, and recovery hysteresis to lane geometry."""

    def __init__(self, config: LaneWarningConfig | None = None) -> None:
        self.config = LaneWarningConfig() if config is None else config
        if not isinstance(self.config, LaneWarningConfig):
            raise LanePositionError("config must be a LaneWarningConfig")
        self._state = "UNKNOWN"
        self._candidate: str | None = None
        self._candidate_since_ns: int | None = None
        self._recovery_since_ns: int | None = None
        self._last_side: str | None = None
        self._last_timestamp_ns: int | None = None

    def _set_candidate(self, candidate: str, timestamp_ns: int, hold_s: float) -> bool:
        if self._candidate != candidate:
            self._candidate = candidate
            self._candidate_since_ns = timestamp_ns
            return False
        assert self._candidate_since_ns is not None
        return timestamp_ns - self._candidate_since_ns >= round(hold_s * 1_000_000_000)

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since_ns = None

    @staticmethod
    def _side_value(estimate: LanePositionEstimate, side: str, field: str) -> float | None:
        return getattr(estimate, f"{side}_{field}_m")

    def update(
        self,
        estimate: LanePositionEstimate,
        *,
        legal_severity: str = "none",
    ) -> LanePositionEstimate:
        if not isinstance(estimate, LanePositionEstimate):
            raise LanePositionError("estimate must be a LanePositionEstimate")
        timestamp = estimate.timestamp_ns
        if self._last_timestamp_ns is not None and timestamp < self._last_timestamp_ns:
            raise LanePositionError("lane estimates must have monotonic timestamps")
        self._last_timestamp_ns = timestamp
        if estimate.state == "UNKNOWN" or (
            estimate.left_clearance_m is None and estimate.right_clearance_m is None
        ):
            self._state = "UNKNOWN"
            self._last_side = None
            self._recovery_since_ns = None
            self._clear_candidate()
            return replace(estimate, state=self._state)

        intrusions = {
            "left": estimate.left_intrusion_m or 0.0,
            "right": estimate.right_intrusion_m or 0.0,
        }
        severe_side = max(intrusions, key=intrusions.get)
        if intrusions[severe_side] > self.config.severe_intrusion_m or legal_severity == "opposite_direction":
            self._state = "SEVERE"
            self._last_side = severe_side
            self._recovery_since_ns = None
            self._clear_candidate()
            return replace(estimate, state=self._state)

        intrusion_side = next(
            (side for side in ("left", "right") if intrusions[side] > self.config.intrusion_threshold_m),
            None,
        )
        if intrusion_side is not None:
            candidate = f"INTRUDING_{intrusion_side.upper()}"
            if self._set_candidate(candidate, timestamp, self.config.intrusion_hold_s):
                self._state = candidate
                self._last_side = intrusion_side
            self._recovery_since_ns = None
            return replace(estimate, state=self._state)

        serious_states = {"INTRUDING_LEFT", "INTRUDING_RIGHT", "SEVERE", "RECOVERING"}
        moving_inward = (
            self._last_side == "left"
            and estimate.lateral_velocity_mps is not None
            and estimate.lateral_velocity_mps < 0
        ) or (
            self._last_side == "right"
            and estimate.lateral_velocity_mps is not None
            and estimate.lateral_velocity_mps > 0
        )
        centered_geometry = (
            estimate.center_offset_m is not None
            and abs(estimate.center_offset_m) <= self.config.approach_clearance_m
            and (estimate.left_clearance_m is None or estimate.left_clearance_m >= self.config.approach_clearance_m)
            and (estimate.right_clearance_m is None or estimate.right_clearance_m >= self.config.approach_clearance_m)
        )
        if self._state in serious_states:
            if self._state != "RECOVERING" and moving_inward:
                self._state = "RECOVERING"
                self._recovery_since_ns = timestamp
                self._clear_candidate()
                return replace(estimate, state=self._state)
            if self._state == "RECOVERING":
                if self._recovery_since_ns is None:
                    self._recovery_since_ns = timestamp
                elapsed = timestamp - self._recovery_since_ns
                if centered_geometry and elapsed >= round(self.config.recovery_hold_s * 1_000_000_000):
                    self._state = "CENTERED"
                    self._last_side = None
                    self._recovery_since_ns = None
                return replace(estimate, state=self._state)

        approach_side = None
        for side in ("left", "right"):
            clearance = self._side_value(estimate, side, "clearance")
            if clearance is not None and clearance < self.config.approach_clearance_m:
                approach_side = side
                break
        if approach_side is None and estimate.time_to_lane_crossing_s is not None:
            if estimate.time_to_lane_crossing_s < self.config.approach_tlc_s:
                velocity = estimate.lateral_velocity_mps or 0.0
                approach_side = "left" if velocity > 0 else "right" if velocity < 0 else None
        if approach_side is not None:
            candidate = f"APPROACHING_{approach_side.upper()}"
            if self._set_candidate(candidate, timestamp, self.config.approach_hold_s):
                self._state = candidate
                self._last_side = approach_side
            return replace(estimate, state=self._state)

        self._state = "CENTERED"
        self._last_side = None
        self._recovery_since_ns = None
        self._clear_candidate()
        return replace(estimate, state=self._state)


def _rounded_five_cm(distance_m: float) -> int:
    centimetres = abs(distance_m) * 100.0
    return int(math.floor(centimetres / 5.0 + 0.5) * 5)


def build_lane_alert(
    estimate: LanePositionEstimate,
    *,
    legal_severity: str = "none",
    speed_mps: float | None = None,
    speed_reliable: bool = False,
    config: LaneWarningConfig | None = None,
) -> LaneAlert:
    """Build UI-safe output, suppressing centimetres when uncertainty is high."""

    if not isinstance(estimate, LanePositionEstimate):
        raise LanePositionError("estimate must be a LanePositionEstimate")
    settings = LaneWarningConfig() if config is None else config
    if not isinstance(settings, LaneWarningConfig):
        raise LanePositionError("config must be a LaneWarningConfig")
    if type(speed_reliable) is not bool:
        raise LanePositionError("speed_reliable must be a boolean")
    speed = None if speed_mps is None else _finite(speed_mps, "speed_mps", non_negative=True)

    state = estimate.state
    severity = {
        "UNKNOWN": "unknown",
        "CENTERED": "centered",
        "APPROACHING_LEFT": "approaching",
        "APPROACHING_RIGHT": "approaching",
        "INTRUDING_LEFT": "intruding",
        "INTRUDING_RIGHT": "intruding",
        "SEVERE": "severe",
        "RECOVERING": "recovering",
    }[state]
    if state.endswith("_LEFT"):
        side = "left"
    elif state.endswith("_RIGHT"):
        side = "right"
    elif estimate.left_intrusion_m and estimate.left_intrusion_m >= (estimate.right_intrusion_m or 0.0):
        side = "left"
    elif estimate.right_intrusion_m:
        side = "right"
    elif estimate.center_offset_m is not None and estimate.center_offset_m != 0:
        side = "left" if estimate.center_offset_m > 0 else "right"
    else:
        side = None
    intrusion = (
        estimate.left_intrusion_m if side == "left" else estimate.right_intrusion_m if side == "right" else None
    )
    intrusion_cm = None if intrusion is None else intrusion * 100.0

    reasons = list(estimate.reason_codes)
    correction_direction = None
    correction_cm = None
    numeric_allowed = (
        estimate.correction_to_center_m is not None
        and estimate.uncertainty_m is not None
        and estimate.uncertainty_m <= settings.numeric_uncertainty_max_m
    )
    if numeric_allowed and estimate.correction_to_center_m != 0:
        correction_direction = "left" if estimate.correction_to_center_m > 0 else "right"
        correction_cm = _rounded_five_cm(estimate.correction_to_center_m)
    elif estimate.correction_to_center_m is not None and (
        estimate.uncertainty_m is None or estimate.uncertainty_m > settings.numeric_uncertainty_max_m
    ):
        reasons.append("NUMERIC_OUTPUT_SUPPRESSED")

    urgent = state != "UNKNOWN" and (
        severity in {"intruding", "severe"} or legal_severity in {"solid", "opposite_direction"}
    )
    speed_gate = speed_reliable and speed is not None and speed >= 15.0 / 3.6
    return LaneAlert(
        side=side,
        position_severity=severity,
        legal_severity=legal_severity,
        intrusion_cm=intrusion_cm,
        correction_direction=correction_direction,
        correction_cm_rounded=correction_cm,
        audio_allowed=urgent and speed_gate,
        haptic_allowed=urgent and speed_gate,
        reason_codes=tuple(dict.fromkeys(reasons)),
    )


__all__ = [
    "LanePositionError",
    "LaneWarningConfig",
    "LaneWarningStateMachine",
    "build_lane_alert",
    "estimate_lane_position",
]
