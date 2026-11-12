# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/intrusion.py
"""Calibrated lane-intrusion geometry and centimetre-level evaluation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import median
from typing import Any, Sequence


class LaneIntrusionError(ValueError):
    """Raised when metric lane-intrusion geometry is invalid."""


def _finite(value: Any, field: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LaneIntrusionError(f"{field} must be a finite number")
    number = float(value)
    if positive and number <= 0:
        raise LaneIntrusionError(f"{field} must be > 0")
    if non_negative and number < 0:
        raise LaneIntrusionError(f"{field} must be >= 0")
    return number


@dataclass(frozen=True, slots=True)
class CameraProfile:
    camera_id: str
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_coefficients: tuple[float, ...]
    camera_height_m: float
    camera_pitch_deg: float
    camera_yaw_deg: float
    camera_roll_deg: float
    camera_offset_from_vehicle_center_m: float
    calibration_method: str
    calibration_error: float

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise LaneIntrusionError("camera_id must be a non-empty string")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (self.image_width, self.image_height)):
            raise LaneIntrusionError("image dimensions must be positive integers")
        for field in ("fx", "fy"):
            object.__setattr__(self, field, _finite(getattr(self, field), field, positive=True))
        for field in ("cx", "cy", "camera_pitch_deg", "camera_yaw_deg", "camera_roll_deg", "camera_offset_from_vehicle_center_m"):
            object.__setattr__(self, field, _finite(getattr(self, field), field))
        object.__setattr__(self, "camera_height_m", _finite(self.camera_height_m, "camera_height_m", positive=True))
        object.__setattr__(self, "calibration_error", _finite(self.calibration_error, "calibration_error", non_negative=True))
        if not isinstance(self.calibration_method, str) or not self.calibration_method.strip():
            raise LaneIntrusionError("calibration_method must be a non-empty string")
        if not isinstance(self.distortion_coefficients, (tuple, list)):
            raise LaneIntrusionError("distortion_coefficients must be an array")
        object.__setattr__(
            self,
            "distortion_coefficients",
            tuple(_finite(value, "distortion_coefficients") for value in self.distortion_coefficients),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VehicleProfile:
    vehicle_profile_id: str
    vehicle_width_m: float
    vehicle_length_m: float
    camera_lateral_offset_m: float
    front_axle_offset_m: float
    ego_footprint_polygon_m: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.vehicle_profile_id, str) or not self.vehicle_profile_id.strip():
            raise LaneIntrusionError("vehicle_profile_id must be a non-empty string")
        for field in ("vehicle_width_m", "vehicle_length_m"):
            object.__setattr__(self, field, _finite(getattr(self, field), field, positive=True))
        for field in ("camera_lateral_offset_m", "front_axle_offset_m"):
            object.__setattr__(self, field, _finite(getattr(self, field), field))
        if not isinstance(self.ego_footprint_polygon_m, (tuple, list)) or len(self.ego_footprint_polygon_m) < 3:
            raise LaneIntrusionError("ego_footprint_polygon_m must contain at least three points")
        points = []
        for point in self.ego_footprint_polygon_m:
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise LaneIntrusionError("ego footprint points must contain x and y")
            points.append((_finite(point[0], "footprint.x"), _finite(point[1], "footprint.y")))
        object.__setattr__(self, "ego_footprint_polygon_m", tuple(points))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LaneIntrusionEstimate:
    boundary_group_id: str
    side: str
    signed_intrusion_m: float | None
    intrusion_cm: float | None
    uncertainty_cm: float | None
    method: str
    calibration_id: str | None
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rotation_matrix(profile: CameraProfile) -> tuple[tuple[float, float, float], ...]:
    roll = math.radians(profile.camera_roll_deg)
    pitch = math.radians(profile.camera_pitch_deg)
    yaw = math.radians(profile.camera_yaw_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _matvec(matrix: tuple[tuple[float, float, float], ...], vector: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(row[index] * vector[index] for index in range(3)) for row in matrix)  # type: ignore[return-value]


def project_image_points_to_ground(
    image_points_px: Sequence[Sequence[float]],
    profile: CameraProfile,
) -> tuple[tuple[float, float, float], ...]:
    """Project undistorted pixels to z=0 in vehicle coordinates.

    Camera coordinates are x-right, y-down, z-forward. Vehicle coordinates are
    x-forward, y-left, z-up. Positive configured pitch rotates the camera frame
    around vehicle y; callers must undistort pixels before this function.
    """

    rotation = _rotation_matrix(profile)
    origin = (
        profile.camera_offset_from_vehicle_center_m,
        0.0,
        profile.camera_height_m,
    )
    projected = []
    for index, point in enumerate(image_points_px):
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise LaneIntrusionError(f"image point {index} must contain u and v")
        u = _finite(point[0], f"image_points_px[{index}].u")
        v = _finite(point[1], f"image_points_px[{index}].v")
        camera_ray = ((u - profile.cx) / profile.fx, (v - profile.cy) / profile.fy, 1.0)
        base_vehicle_ray = (camera_ray[2], -camera_ray[0], -camera_ray[1])
        dx, dy, dz = _matvec(rotation, base_vehicle_ray)
        if dz >= -1e-9:
            raise LaneIntrusionError(f"image point {index} ray does not intersect the ground plane")
        scale = -origin[2] / dz
        if scale <= 0:
            raise LaneIntrusionError(f"image point {index} ray does not intersect the ground plane in front of camera")
        projected.append((origin[0] + scale * dx, origin[1] + scale * dy, 0.0))
    return tuple(projected)


def estimate_ground_intrusion(
    *,
    boundary_group_id: str,
    side: str,
    lane_boundary_ground_points_m: Sequence[Sequence[float]],
    vehicle_profile: VehicleProfile,
    method: str,
    calibration_id: str | None,
    uncertainty_m: float | None = None,
    calibration_valid: bool = True,
    road_plane_confidence: float = 1.0,
) -> LaneIntrusionEstimate:
    if side not in {"left", "right"}:
        raise LaneIntrusionError("side must be left or right")
    if method not in {"calibrated_ipm", "depth_fused"}:
        raise LaneIntrusionError("method must be calibrated_ipm or depth_fused")
    confidence = _finite(road_plane_confidence, "road_plane_confidence")
    if not calibration_valid or calibration_id is None:
        return LaneIntrusionEstimate(boundary_group_id, side, None, None, None, method, calibration_id, ("CALIBRATION_UNAVAILABLE",))
    if confidence < 0.5:
        return LaneIntrusionEstimate(boundary_group_id, side, None, None, None, method, calibration_id, ("ROAD_PLANE_LOW_CONFIDENCE",))
    if not lane_boundary_ground_points_m:
        return LaneIntrusionEstimate(boundary_group_id, side, None, None, None, method, calibration_id, ("LANE_BOUNDARY_UNAVAILABLE",))
    boundary_y = []
    for index, point in enumerate(lane_boundary_ground_points_m):
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise LaneIntrusionError(f"ground point {index} must contain x, y and z")
        x, y, z = (_finite(value, f"ground_point[{index}]") for value in point)
        if 0 <= x <= 5.0 and abs(z) <= 0.25:
            boundary_y.append(y)
    if not boundary_y:
        return LaneIntrusionEstimate(boundary_group_id, side, None, None, None, method, calibration_id, ("NO_NEAR_FIELD_BOUNDARY",))
    footprint_y = [point[1] + vehicle_profile.camera_lateral_offset_m for point in vehicle_profile.ego_footprint_polygon_m]
    lane_y = median(boundary_y)
    signed = max(footprint_y) - lane_y if side == "left" else lane_y - min(footprint_y)
    uncertainty_cm = None if uncertainty_m is None else _finite(uncertainty_m, "uncertainty_m", non_negative=True) * 100.0
    return LaneIntrusionEstimate(
        boundary_group_id,
        side,
        signed,
        signed * 100.0,
        uncertainty_cm,
        method,
        calibration_id,
        (),
    )


def compute_intrusion_metrics(
    predictions_m: Sequence[float],
    ground_truth_m: Sequence[float],
) -> dict[str, float]:
    if len(predictions_m) != len(ground_truth_m) or not predictions_m:
        raise LaneIntrusionError("predictions and ground truth must be non-empty and aligned")
    pairs = [
        (_finite(predicted, "prediction"), _finite(expected, "ground_truth"))
        for predicted, expected in zip(predictions_m, ground_truth_m, strict=True)
    ]
    errors_cm = [abs(predicted - expected) * 100.0 for predicted, expected in pairs]
    sorted_errors = sorted(errors_cm)
    p95_index = min(len(sorted_errors) - 1, math.ceil(0.95 * len(sorted_errors)) - 1)

    def classification(threshold_m: float) -> tuple[float, float, float, float]:
        predicted_positive = [predicted > threshold_m for predicted, _ in pairs]
        expected_positive = [expected > threshold_m for _, expected in pairs]
        tp = sum(predicted and expected for predicted, expected in zip(predicted_positive, expected_positive, strict=True))
        fp = sum(predicted and not expected for predicted, expected in zip(predicted_positive, expected_positive, strict=True))
        fn = sum(not predicted and expected for predicted, expected in zip(predicted_positive, expected_positive, strict=True))
        correct = sum(predicted == expected for predicted, expected in zip(predicted_positive, expected_positive, strict=True))
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1, correct / len(pairs)

    precision0, recall0, f10, _ = classification(0.0)
    _, _, _, accuracy5 = classification(0.05)
    _, _, _, accuracy10 = classification(0.10)
    return {
        "mae_cm": sum(errors_cm) / len(errors_cm),
        "rmse_cm": math.sqrt(sum(error * error for error in errors_cm) / len(errors_cm)),
        "p95_absolute_error_cm": sorted_errors[p95_index],
        "crossing_precision_at_0cm": precision0,
        "crossing_recall_at_0cm": recall0,
        "crossing_f1_at_0cm": f10,
        "warning_accuracy_at_5cm": accuracy5,
        "warning_accuracy_at_10cm": accuracy10,
    }

