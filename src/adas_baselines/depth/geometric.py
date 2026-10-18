"""Geometry-first object range estimation with uncertainty-aware fusion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from adas_baselines.contracts_v2 import GeometricRangeEstimate
from adas_baselines.lane.intrusion import CameraProfile, LaneIntrusionError, project_image_points_to_ground


class GeometricRangeError(ValueError):
    """Raised when a geometric range input is malformed."""


def _finite(value: Any, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GeometricRangeError(f"{name} must be a finite number")
    result = float(value)
    if positive and result <= 0:
        raise GeometricRangeError(f"{name} must be > 0")
    if non_negative and result < 0:
        raise GeometricRangeError(f"{name} must be >= 0")
    return result


def _timestamp(value: int | None, name: str = "timestamp_ns") -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GeometricRangeError(f"{name} must be a non-negative integer or null")
    return value


def _reasons(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


@dataclass(frozen=True, slots=True)
class RangeCue:
    source: str
    longitudinal_m: float | None
    sigma_m: float | None
    lateral_m: float | None = None
    timestamp_ns: int | None = None
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise GeometricRangeError("source must be a non-empty string")
        if (self.longitudinal_m is None) != (self.sigma_m is None):
            raise GeometricRangeError("longitudinal_m and sigma_m must both be set or both be null")
        if self.longitudinal_m is not None:
            object.__setattr__(self, "longitudinal_m", _finite(self.longitudinal_m, "longitudinal_m", positive=True))
            object.__setattr__(self, "sigma_m", _finite(self.sigma_m, "sigma_m", positive=True))
        if self.lateral_m is not None:
            object.__setattr__(self, "lateral_m", _finite(self.lateral_m, "lateral_m"))
        object.__setattr__(self, "timestamp_ns", _timestamp(self.timestamp_ns))
        if not isinstance(self.reason_codes, (tuple, list)) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.reason_codes
        ):
            raise GeometricRangeError("reason_codes must contain non-empty strings")
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))

    @property
    def valid(self) -> bool:
        return self.longitudinal_m is not None and self.sigma_m is not None

    @classmethod
    def invalid(
        cls,
        source: str,
        reason: str,
        *,
        timestamp_ns: int | None = None,
    ) -> RangeCue:
        return cls(source, None, None, timestamp_ns=timestamp_ns, reason_codes=(reason,))


def estimate_size_range(
    *,
    fx: float,
    fy: float,
    bbox_width_px: float | None,
    bbox_height_px: float | None,
    object_width_m: float | None,
    object_height_m: float | None,
    object_length_m: float | None,
    yaw_deg: float,
    dimension_sigma_m: float,
    bbox_sigma_px: float,
    timestamp_ns: int | None = None,
) -> RangeCue:
    """Estimate longitudinal range from height and yaw-adjusted visible width."""

    fx_value = _finite(fx, "fx", positive=True)
    fy_value = _finite(fy, "fy", positive=True)
    yaw = math.radians(_finite(yaw_deg, "yaw_deg"))
    dimension_sigma = _finite(dimension_sigma_m, "dimension_sigma_m", positive=True)
    pixel_sigma = _finite(bbox_sigma_px, "bbox_sigma_px", positive=True)
    measurements: list[tuple[float, float]] = []

    if bbox_height_px is not None and object_height_m is not None:
        height_px = _finite(bbox_height_px, "bbox_height_px", positive=True)
        height_m = _finite(object_height_m, "object_height_m", positive=True)
        distance = fy_value * height_m / height_px
        sigma = distance * math.sqrt((dimension_sigma / height_m) ** 2 + (pixel_sigma / height_px) ** 2)
        measurements.append((distance, max(sigma, 1e-6)))

    if bbox_width_px is not None and object_width_m is not None:
        width_px = _finite(bbox_width_px, "bbox_width_px", positive=True)
        width_m = _finite(object_width_m, "object_width_m", positive=True)
        if object_length_m is None:
            effective_width = width_m
        else:
            length_m = _finite(object_length_m, "object_length_m", positive=True)
            effective_width = abs(width_m * math.cos(yaw)) + abs(length_m * math.sin(yaw))
        distance = fx_value * effective_width / width_px
        sigma = distance * math.sqrt((dimension_sigma / effective_width) ** 2 + (pixel_sigma / width_px) ** 2)
        measurements.append((distance, max(sigma, 1e-6)))

    if not measurements:
        return RangeCue.invalid("size", "SIZE_GEOMETRY_UNAVAILABLE", timestamp_ns=timestamp_ns)

    weight_sum = sum(1.0 / sigma**2 for _, sigma in measurements)
    fused = sum(distance / sigma**2 for distance, sigma in measurements) / weight_sum
    return RangeCue("size", fused, math.sqrt(1.0 / weight_sum), timestamp_ns=timestamp_ns)


def estimate_ground_contact_range(
    *,
    contact_point_px: tuple[float, float],
    camera_profile: CameraProfile,
    contact_point_sigma_px: float,
    front_bumper_x_m: float = 0.0,
    road_plane_sigma_m: float = 0.05,
    timestamp_ns: int | None = None,
) -> RangeCue:
    """Project a contact point to the road plane and propagate pixel uncertainty."""

    if not isinstance(camera_profile, CameraProfile):
        raise GeometricRangeError("camera_profile must be a CameraProfile")
    if not isinstance(contact_point_px, (tuple, list)) or len(contact_point_px) != 2:
        raise GeometricRangeError("contact_point_px must contain u and v")
    u = _finite(contact_point_px[0], "contact_point_px.u")
    v = _finite(contact_point_px[1], "contact_point_px.v")
    sigma_px = _finite(contact_point_sigma_px, "contact_point_sigma_px", positive=True)
    front_x = _finite(front_bumper_x_m, "front_bumper_x_m")
    plane_sigma = _finite(road_plane_sigma_m, "road_plane_sigma_m", non_negative=True)
    try:
        x, y, _ = project_image_points_to_ground(((u, v),), camera_profile)[0]
    except LaneIntrusionError:
        return RangeCue.invalid("ground_plane", "CONTACT_POINT_INVALID", timestamp_ns=timestamp_ns)
    longitudinal = x - front_x
    if longitudinal <= 0:
        return RangeCue.invalid("ground_plane", "CONTACT_POINT_BEHIND_FRONT_BUMPER", timestamp_ns=timestamp_ns)

    delta = max(0.25, sigma_px)
    try:
        x_u_plus = project_image_points_to_ground(((u + delta, v),), camera_profile)[0][0]
        x_u_minus = project_image_points_to_ground(((u - delta, v),), camera_profile)[0][0]
        x_v_plus = project_image_points_to_ground(((u, v + delta),), camera_profile)[0][0]
        x_v_minus = project_image_points_to_ground(((u, v - delta),), camera_profile)[0][0]
        dx_du = (x_u_plus - x_u_minus) / (2 * delta)
        dx_dv = (x_v_plus - x_v_minus) / (2 * delta)
        sigma_m = math.sqrt((dx_du * sigma_px) ** 2 + (dx_dv * sigma_px) ** 2 + plane_sigma**2)
    except LaneIntrusionError:
        horizon_distance_px = max(abs(v - camera_profile.cy), 1.0)
        sigma_m = abs(longitudinal) * sigma_px / horizon_distance_px + plane_sigma
    return RangeCue(
        "ground_plane",
        longitudinal,
        max(sigma_m, 1e-6),
        lateral_m=y,
        timestamp_ns=timestamp_ns,
    )


def fuse_range_cues(
    *,
    track_id: str,
    cues: Iterable[RangeCue],
    timestamp_ns: int,
    max_age_ns: int = 300_000_000,
    disagreement_sigma: float = 3.0,
    prefer_ground_on_disagreement: bool = False,
) -> GeometricRangeEstimate:
    """Fuse fresh compatible cues; abstain when measurements conflict."""

    if not isinstance(track_id, str) or not track_id.strip():
        raise GeometricRangeError("track_id must be a non-empty string")
    now = _timestamp(timestamp_ns)
    assert now is not None
    if isinstance(max_age_ns, bool) or not isinstance(max_age_ns, int) or max_age_ns < 0:
        raise GeometricRangeError("max_age_ns must be a non-negative integer")
    threshold = _finite(disagreement_sigma, "disagreement_sigma", positive=True)
    cue_values = tuple(cues)
    if any(not isinstance(cue, RangeCue) for cue in cue_values):
        raise GeometricRangeError("cues must contain RangeCue values")

    reasons: list[str] = []
    fresh: list[RangeCue] = []
    stale_valid = False
    for cue in cue_values:
        reasons.extend(cue.reason_codes)
        if not cue.valid:
            continue
        if cue.timestamp_ns is not None and now - cue.timestamp_ns > max_age_ns:
            stale_valid = True
            reasons.append("STALE_CUE_IGNORED")
            continue
        if cue.timestamp_ns is not None and cue.timestamp_ns > now:
            reasons.append("FUTURE_CUE_IGNORED")
            continue
        fresh.append(cue)

    size_range = next((cue.longitudinal_m for cue in fresh if cue.source == "size"), None)
    ground_range = next((cue.longitudinal_m for cue in fresh if cue.source == "ground_plane"), None)
    temporal_range = next((cue.longitudinal_m for cue in fresh if cue.source == "temporal"), None)
    valid_sources = tuple(cue.source for cue in fresh)

    if not fresh:
        reasons.append("NO_VALID_RANGE_CUE")
        return GeometricRangeEstimate(
            track_id, None, None, None, size_range, ground_range, temporal_range,
            (), 0.0, stale_valid, _reasons(reasons), now,
        )

    for index, left in enumerate(fresh):
        for right in fresh[index + 1 :]:
            assert left.longitudinal_m is not None and left.sigma_m is not None
            assert right.longitudinal_m is not None and right.sigma_m is not None
            combined_sigma = math.sqrt(left.sigma_m**2 + right.sigma_m**2)
            if abs(left.longitudinal_m - right.longitudinal_m) > threshold * combined_sigma:
                reasons.append("CUE_DISAGREEMENT_3SIGMA")
                if prefer_ground_on_disagreement:
                    ground_cues = [c for c in fresh if c.source == "ground_plane"]
                    if ground_cues:
                        g = ground_cues[0]
                        reasons.append("GROUND_PREFERRED_ON_DISAGREEMENT")
                        assert g.longitudinal_m is not None and g.sigma_m is not None
                        conf = max(0.0, min(1.0, 1.0 / (1.0 + g.sigma_m)))
                        return GeometricRangeEstimate(
                            track_id,
                            g.longitudinal_m,
                            g.lateral_m,
                            g.sigma_m,
                            size_range,
                            ground_range,
                            temporal_range,
                            ("ground_plane",),
                            conf,
                            False,
                            _reasons(reasons),
                            now,
                        )
                return GeometricRangeEstimate(
                    track_id, None, None, None, size_range, ground_range, temporal_range,
                    valid_sources, 0.0, False, _reasons(reasons), now,
                )

    weight_sum = sum(1.0 / cue.sigma_m**2 for cue in fresh if cue.sigma_m is not None)
    longitudinal = sum(
        cue.longitudinal_m / cue.sigma_m**2
        for cue in fresh
        if cue.longitudinal_m is not None and cue.sigma_m is not None
    ) / weight_sum
    sigma = math.sqrt(1.0 / weight_sum)
    lateral_cues = [cue for cue in fresh if cue.lateral_m is not None and cue.sigma_m is not None]
    lateral = None
    if lateral_cues:
        lateral_weight = sum(1.0 / cue.sigma_m**2 for cue in lateral_cues if cue.sigma_m is not None)
        lateral = sum(
            cue.lateral_m / cue.sigma_m**2
            for cue in lateral_cues
            if cue.lateral_m is not None and cue.sigma_m is not None
        ) / lateral_weight
    confidence = max(0.0, min(1.0, 1.0 / (1.0 + sigma)))
    return GeometricRangeEstimate(
        track_id,
        longitudinal,
        lateral,
        sigma,
        size_range,
        ground_range,
        temporal_range,
        valid_sources,
        confidence,
        False,
        _reasons(reasons),
        now,
    )


@dataclass(frozen=True, slots=True)
class TemporalRangeState:
    range_m: float
    relative_range_rate_mps: float
    sigma_m: float
    timestamp_ns: int


class GeometricRangeFilter:
    """Small constant-velocity Kalman filter for per-track range smoothing."""

    def __init__(self, *, process_acceleration_sigma_mps2: float = 2.0) -> None:
        self._process_sigma = _finite(
            process_acceleration_sigma_mps2,
            "process_acceleration_sigma_mps2",
            positive=True,
        )
        self._state: tuple[float, float] | None = None
        self._covariance: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._timestamp_ns: int | None = None

    def update(
        self,
        measurement_m: float,
        *,
        timestamp_ns: int,
        measurement_sigma_m: float,
    ) -> TemporalRangeState:
        measurement = _finite(measurement_m, "measurement_m", positive=True)
        sigma = _finite(measurement_sigma_m, "measurement_sigma_m", positive=True)
        timestamp = _timestamp(timestamp_ns)
        assert timestamp is not None
        if self._state is None:
            self._state = (measurement, 0.0)
            self._covariance = ((sigma**2, 0.0), (0.0, 25.0))
            self._timestamp_ns = timestamp
            return TemporalRangeState(measurement, 0.0, sigma, timestamp)
        assert self._covariance is not None and self._timestamp_ns is not None
        if timestamp <= self._timestamp_ns:
            raise GeometricRangeError("timestamp_ns must be strictly increasing")

        dt = (timestamp - self._timestamp_ns) / 1_000_000_000.0
        position, velocity = self._state
        p00, p01 = self._covariance[0]
        p10, p11 = self._covariance[1]
        q = self._process_sigma**2
        predicted_position = position + dt * velocity
        predicted_velocity = velocity
        pp00 = p00 + dt * (p01 + p10) + dt**2 * p11 + q * dt**4 / 4
        pp01 = p01 + dt * p11 + q * dt**3 / 2
        pp10 = p10 + dt * p11 + q * dt**3 / 2
        pp11 = p11 + q * dt**2

        innovation_variance = pp00 + sigma**2
        k0 = pp00 / innovation_variance
        k1 = pp10 / innovation_variance
        innovation = measurement - predicted_position
        updated_position = predicted_position + k0 * innovation
        updated_velocity = predicted_velocity + k1 * innovation
        updated_p00 = (1 - k0) * pp00
        updated_p01 = (1 - k0) * pp01
        updated_p10 = pp10 - k1 * pp00
        updated_p11 = pp11 - k1 * pp01

        self._state = (updated_position, updated_velocity)
        self._covariance = ((updated_p00, updated_p01), (updated_p10, updated_p11))
        self._timestamp_ns = timestamp
        return TemporalRangeState(updated_position, updated_velocity, math.sqrt(max(updated_p00, 1e-12)), timestamp)

    def as_cue(self) -> RangeCue:
        if self._state is None or self._covariance is None or self._timestamp_ns is None:
            return RangeCue.invalid("temporal", "TEMPORAL_FILTER_UNINITIALIZED")
        return RangeCue(
            "temporal",
            self._state[0],
            math.sqrt(max(self._covariance[0][0], 1e-12)),
            timestamp_ns=self._timestamp_ns,
        )


__all__ = [
    "GeometricRangeError",
    "GeometricRangeFilter",
    "RangeCue",
    "TemporalRangeState",
    "estimate_ground_contact_range",
    "estimate_size_range",
    "fuse_range_cues",
]
