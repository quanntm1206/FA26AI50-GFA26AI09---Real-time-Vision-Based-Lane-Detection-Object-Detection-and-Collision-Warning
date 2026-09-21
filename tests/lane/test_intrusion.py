import math

import pytest

from adas_baselines.lane.intrusion import (
    CameraProfile,
    LaneIntrusionError,
    VehicleProfile,
    compute_intrusion_metrics,
    estimate_ground_intrusion,
    project_image_points_to_ground,
)


def vehicle() -> VehicleProfile:
    return VehicleProfile(
        vehicle_profile_id="car-1",
        vehicle_width_m=1.8,
        vehicle_length_m=4.4,
        camera_lateral_offset_m=0.0,
        front_axle_offset_m=1.2,
        ego_footprint_polygon_m=((2.2, 0.9), (2.2, -0.9), (-2.2, -0.9), (-2.2, 0.9)),
    )


def camera() -> CameraProfile:
    return CameraProfile(
        camera_id="front-1",
        image_width=1280,
        image_height=720,
        fx=1000.0,
        fy=1000.0,
        cx=640.0,
        cy=360.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=1.5,
        camera_pitch_deg=0.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=1.0,
        calibration_method="checkerboard",
        calibration_error=0.2,
    )


@pytest.mark.parametrize(
    ("side", "boundary_y", "expected"),
    [
        ("left", 1.20, -0.30),
        ("left", 0.75, 0.15),
        ("right", -1.20, -0.30),
        ("right", -0.75, 0.15),
    ],
)
def test_signed_intrusion_uses_vehicle_edge(side: str, boundary_y: float, expected: float) -> None:
    estimate = estimate_ground_intrusion(
        boundary_group_id="g1",
        side=side,
        lane_boundary_ground_points_m=((1.0, boundary_y, 0.0), (5.0, boundary_y, 0.0)),
        vehicle_profile=vehicle(),
        method="calibrated_ipm",
        calibration_id="front-1",
        uncertainty_m=0.02,
    )
    assert estimate.signed_intrusion_m == pytest.approx(expected)
    assert estimate.intrusion_cm == pytest.approx(expected * 100.0)


def test_missing_calibration_returns_null_instead_of_fake_centimetres() -> None:
    estimate = estimate_ground_intrusion(
        boundary_group_id="g1",
        side="left",
        lane_boundary_ground_points_m=((1.0, 1.2, 0.0),),
        vehicle_profile=vehicle(),
        method="calibrated_ipm",
        calibration_id=None,
        calibration_valid=False,
    )
    assert estimate.signed_intrusion_m is None
    assert estimate.intrusion_cm is None
    assert estimate.reason_codes == ("CALIBRATION_UNAVAILABLE",)


def test_flat_ground_projection_has_known_scale() -> None:
    points = project_image_points_to_ground(((640.0, 860.0),), camera())
    x, y, z = points[0]
    assert x == pytest.approx(4.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert z == pytest.approx(0.0, abs=1e-6)


def test_projection_rejects_pixels_above_horizon() -> None:
    with pytest.raises(LaneIntrusionError, match="does not intersect"):
        project_image_points_to_ground(((640.0, 300.0),), camera())


def test_intrusion_metrics_report_centimetre_errors_and_thresholds() -> None:
    metrics = compute_intrusion_metrics(
        predictions_m=(-0.10, 0.04, 0.18),
        ground_truth_m=(-0.12, 0.06, 0.20),
    )
    assert metrics["mae_cm"] == pytest.approx(2.0)
    assert metrics["rmse_cm"] == pytest.approx(2.0)
    assert metrics["crossing_recall_at_0cm"] == 1.0
    assert metrics["warning_accuracy_at_5cm"] == pytest.approx(2 / 3)
