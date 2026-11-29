from dataclasses import replace

import pytest

from adas_baselines.contracts_v2 import LanePositionEstimate
from adas_baselines.lane.intrusion import VehicleProfile
from adas_baselines.lane.position import (
    LaneWarningStateMachine,
    build_lane_alert,
    estimate_lane_position,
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


def test_metric_lane_position_api_is_exported_from_lane_package() -> None:
    from adas_baselines.lane import LaneWarningStateMachine as ExportedStateMachine
    from adas_baselines.lane import estimate_lane_position as exported_estimate_lane_position

    assert ExportedStateMachine is LaneWarningStateMachine
    assert exported_estimate_lane_position is estimate_lane_position


def position(
    left_y: float | None = 1.75,
    right_y: float | None = -1.75,
    *,
    timestamp_ns: int = 0,
    lateral_velocity_mps: float = 0.0,
    uncertainty_m: float = 0.04,
) -> LanePositionEstimate:
    left = () if left_y is None else ((0.0, left_y, 0.0), (10.0, left_y, 0.0))
    right = () if right_y is None else ((0.0, right_y, 0.0), (10.0, right_y, 0.0))
    return estimate_lane_position(
        left_boundary_ground_points_m=left,
        right_boundary_ground_points_m=right,
        vehicle_profile=vehicle(),
        calibration_valid=True,
        road_plane_confidence=0.9,
        uncertainty_m=uncertainty_m,
        lateral_velocity_mps=lateral_velocity_mps,
        timestamp_ns=timestamp_ns,
    )


def test_metric_lane_position_reports_center_clearance_and_correction_sign() -> None:
    centered = position()
    assert centered.lane_width_m == pytest.approx(3.5)
    assert centered.center_offset_m == pytest.approx(0.0)
    assert centered.correction_to_center_m == pytest.approx(0.0)
    assert centered.left_clearance_m == pytest.approx(0.85)
    assert centered.right_clearance_m == pytest.approx(0.85)

    ego_left_of_center = position(left_y=1.45, right_y=-2.05)
    assert ego_left_of_center.center_offset_m == pytest.approx(0.30)
    assert ego_left_of_center.correction_to_center_m == pytest.approx(-0.30)


def test_intrusion_is_non_negative_and_one_boundary_degrades_safely() -> None:
    intruding = position(left_y=0.80, right_y=-2.70)
    assert intruding.left_clearance_m == pytest.approx(-0.10)
    assert intruding.left_intrusion_m == pytest.approx(0.10)
    assert intruding.right_intrusion_m == pytest.approx(0.0)

    one_side = position(left_y=1.2, right_y=None)
    assert one_side.left_clearance_m == pytest.approx(0.30)
    assert one_side.right_clearance_m is None
    assert one_side.center_offset_m is None
    assert one_side.correction_to_center_m is None
    assert "RIGHT_BOUNDARY_UNAVAILABLE" in one_side.reason_codes


def test_curved_boundary_is_checked_at_each_footprint_corner() -> None:
    estimate = estimate_lane_position(
        left_boundary_ground_points_m=(
            (-2.2, 1.50, 0.0),
            (0.0, 1.50, 0.0),
            (2.2, 0.85, 0.0),
        ),
        right_boundary_ground_points_m=(
            (-2.2, -2.00, 0.0),
            (0.0, -2.00, 0.0),
            (2.2, -2.65, 0.0),
        ),
        vehicle_profile=vehicle(),
        calibration_valid=True,
        road_plane_confidence=0.9,
        uncertainty_m=0.04,
        lateral_velocity_mps=0.0,
        timestamp_ns=0,
    )
    assert estimate.left_clearance_m == pytest.approx(-0.05)
    assert estimate.left_intrusion_m == pytest.approx(0.05)


def test_invalid_calibration_returns_unknown_without_fake_metric_output() -> None:
    estimate = estimate_lane_position(
        left_boundary_ground_points_m=((0.0, 1.75, 0.0),),
        right_boundary_ground_points_m=((0.0, -1.75, 0.0),),
        vehicle_profile=vehicle(),
        calibration_valid=False,
        road_plane_confidence=0.9,
        uncertainty_m=0.04,
        lateral_velocity_mps=0.0,
        timestamp_ns=0,
    )
    assert estimate.state == "UNKNOWN"
    assert estimate.center_offset_m is None
    assert "CALIBRATION_UNAVAILABLE" in estimate.reason_codes


def test_time_to_lane_crossing_uses_clearance_and_lateral_velocity() -> None:
    estimate = position(left_y=1.10, right_y=-2.40, lateral_velocity_mps=0.1)
    assert estimate.left_clearance_m == pytest.approx(0.20)
    assert estimate.time_to_lane_crossing_s == pytest.approx(2.0)


def test_warning_state_machine_covers_approach_intrusion_severe_and_recovery() -> None:
    machine = LaneWarningStateMachine()
    assert machine.update(position(timestamp_ns=0)).state == "CENTERED"

    approaching = position(left_y=1.00, right_y=-2.50, timestamp_ns=100_000_000)
    assert machine.update(approaching).state == "CENTERED"
    assert machine.update(replace(approaching, timestamp_ns=700_000_000)).state == "APPROACHING_LEFT"

    intruding = position(left_y=0.80, right_y=-2.70, timestamp_ns=800_000_000)
    assert machine.update(intruding).state == "APPROACHING_LEFT"
    assert machine.update(replace(intruding, timestamp_ns=1_150_000_000)).state == "INTRUDING_LEFT"

    severe = position(left_y=0.65, right_y=-2.85, timestamp_ns=1_200_000_000)
    assert machine.update(severe).state == "SEVERE"

    recovering = position(
        left_y=1.20,
        right_y=-2.30,
        timestamp_ns=1_300_000_000,
        lateral_velocity_mps=-0.2,
    )
    assert machine.update(recovering).state == "RECOVERING"
    stable = position(timestamp_ns=2_000_000_000)
    assert machine.update(stable).state == "CENTERED"


def test_warning_state_machine_returns_unknown_for_invalid_measurement() -> None:
    machine = LaneWarningStateMachine()
    unknown = position(left_y=None, right_y=None)
    assert machine.update(unknown).state == "UNKNOWN"


def test_lane_alert_rounds_correction_and_suppresses_numbers_when_uncertain() -> None:
    estimate = replace(
        position(left_y=0.80, right_y=-2.70),
        state="INTRUDING_LEFT",
        correction_to_center_m=-0.283,
    )
    alert = build_lane_alert(estimate)
    assert alert.side == "left"
    assert alert.intrusion_cm == pytest.approx(10.0)
    assert alert.correction_direction == "right"
    assert alert.correction_cm_rounded == 30

    uncertain = build_lane_alert(replace(estimate, uncertainty_m=0.11))
    assert uncertain.correction_direction is None
    assert uncertain.correction_cm_rounded is None
    assert "NUMERIC_OUTPUT_SUPPRESSED" in uncertain.reason_codes
