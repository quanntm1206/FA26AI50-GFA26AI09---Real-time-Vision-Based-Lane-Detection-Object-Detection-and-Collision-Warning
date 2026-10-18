import pytest

from adas_baselines.depth.geometric import (
    GeometricRangeFilter,
    RangeCue,
    estimate_ground_contact_range,
    estimate_size_range,
    fuse_range_cues,
)
from adas_baselines.lane.intrusion import CameraProfile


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
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="checkerboard",
        calibration_error=0.2,
    )


def test_geometric_range_api_is_exported_from_depth_package() -> None:
    from adas_baselines.depth import RangeCue as ExportedRangeCue
    from adas_baselines.depth import fuse_range_cues as exported_fuse_range_cues

    assert ExportedRangeCue is RangeCue
    assert exported_fuse_range_cues is fuse_range_cues


def test_size_range_supports_height_and_yaw_adjusted_width_geometry() -> None:
    height_only = estimate_size_range(
        fx=1000.0,
        fy=1000.0,
        bbox_width_px=None,
        bbox_height_px=200.0,
        object_width_m=None,
        object_height_m=2.0,
        object_length_m=None,
        yaw_deg=0.0,
        dimension_sigma_m=0.1,
        bbox_sigma_px=1.0,
    )
    assert height_only.longitudinal_m == pytest.approx(10.0)

    width_only = estimate_size_range(
        fx=1000.0,
        fy=1000.0,
        bbox_width_px=400.0,
        bbox_height_px=None,
        object_width_m=2.0,
        object_height_m=None,
        object_length_m=4.0,
        yaw_deg=90.0,
        dimension_sigma_m=0.1,
        bbox_sigma_px=1.0,
    )
    assert width_only.longitudinal_m == pytest.approx(10.0)


def test_ground_contact_range_uses_calibrated_projection_and_front_bumper_origin() -> None:
    cue = estimate_ground_contact_range(
        contact_point_px=(640.0, 660.0),
        camera_profile=camera(),
        contact_point_sigma_px=1.0,
        front_bumper_x_m=1.0,
        timestamp_ns=1_000_000_000,
    )
    assert cue.longitudinal_m == pytest.approx(4.0)
    assert cue.lateral_m == pytest.approx(0.0)
    assert cue.sigma_m is not None and cue.sigma_m > 0


def test_inverse_variance_fusion_weights_precise_cue_more_heavily() -> None:
    estimate = fuse_range_cues(
        track_id="t1",
        cues=(
            RangeCue("size", 10.0, 1.0, timestamp_ns=1_000_000_000),
            RangeCue("ground_plane", 14.0, 2.0, timestamp_ns=1_000_000_000),
        ),
        timestamp_ns=1_000_000_000,
    )
    assert estimate.range_longitudinal_m == pytest.approx(10.8)
    assert estimate.range_sigma_m == pytest.approx((1 / 1.25) ** 0.5)
    assert estimate.valid_cues == ("size", "ground_plane")


def test_three_sigma_disagreement_abstains_instead_of_emitting_false_precision() -> None:
    estimate = fuse_range_cues(
        track_id="t1",
        cues=(
            RangeCue("size", 10.0, 0.5, timestamp_ns=1_000_000_000),
            RangeCue("ground_plane", 20.0, 0.5, timestamp_ns=1_000_000_000),
        ),
        timestamp_ns=1_000_000_000,
    )
    assert estimate.range_longitudinal_m is None
    assert estimate.confidence == 0.0
    assert "CUE_DISAGREEMENT_3SIGMA" in estimate.reason_codes


def test_stale_and_invalid_cues_are_not_reused_indefinitely() -> None:
    estimate = fuse_range_cues(
        track_id="t1",
        cues=(
            RangeCue("size", 12.0, 1.0, timestamp_ns=0),
            RangeCue.invalid("ground_plane", "CONTACT_POINT_INVALID"),
        ),
        timestamp_ns=1_000_000_000,
        max_age_ns=300_000_000,
    )
    assert estimate.range_longitudinal_m is None
    assert estimate.stale is True
    assert "NO_VALID_RANGE_CUE" in estimate.reason_codes
    assert "STALE_CUE_IGNORED" in estimate.reason_codes


def test_all_invalid_cues_return_null_distance() -> None:
    estimate = fuse_range_cues(
        track_id="t1",
        cues=(RangeCue.invalid("size", "OCCLUDED"),),
        timestamp_ns=5,
    )
    assert estimate.range_longitudinal_m is None
    assert estimate.range_sigma_m is None
    assert estimate.valid_cues == ()


def test_temporal_filter_estimates_range_and_closing_rate() -> None:
    tracker = GeometricRangeFilter()
    first = tracker.update(10.0, timestamp_ns=0, measurement_sigma_m=0.5)
    second = tracker.update(8.0, timestamp_ns=1_000_000_000, measurement_sigma_m=0.5)

    assert first.range_m == pytest.approx(10.0)
    assert second.range_m < 10.0
    assert second.relative_range_rate_mps < 0.0
    assert second.sigma_m > 0.0


def test_fuse_prefer_ground_on_disagreement():
    estimate = fuse_range_cues(
        track_id="t1",
        cues=(
            RangeCue(source="size", longitudinal_m=20.0, sigma_m=1.0, timestamp_ns=0),
            RangeCue(source="ground_plane", longitudinal_m=8.0, sigma_m=0.5, timestamp_ns=0),
        ),
        timestamp_ns=0,
        prefer_ground_on_disagreement=True,
    )
    assert estimate.range_longitudinal_m == 8.0
    assert "CUE_DISAGREEMENT_3SIGMA" in estimate.reason_codes
    assert "GROUND_PREFERRED_ON_DISAGREEMENT" in estimate.reason_codes

