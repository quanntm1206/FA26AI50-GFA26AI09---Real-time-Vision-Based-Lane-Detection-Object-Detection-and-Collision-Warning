from __future__ import annotations

import math

import pytest

from adas_baselines.depth.nuscenes_ttc_public import (
    aggregate_multiscale_expansion,
    causal_bbox_angular_expansion,
    causal_robust_expansion,
    centered_ttc_events,
    global_to_ego,
    project_box_to_image,
    split_scene_tokens,
)


def test_global_to_ego_uses_nuscenes_wxyz_quaternion_order() -> None:
    identity = global_to_ego(
        (12.0, 2.0, 0.0),
        ego_translation=(10.0, 1.0, 0.0),
        ego_rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
    )
    assert identity == pytest.approx((2.0, 1.0, 0.0))

    yaw_90 = (
        math.cos(math.pi / 4.0),
        0.0,
        0.0,
        math.sin(math.pi / 4.0),
    )
    rotated = global_to_ego(
        (10.0, 2.0, 0.0),
        ego_translation=(10.0, 1.0, 0.0),
        ego_rotation_wxyz=yaw_90,
    )
    assert rotated == pytest.approx((1.0, 0.0, 0.0), abs=1e-7)


def test_project_box_to_image_returns_clipped_forward_bbox() -> None:
    bbox = project_box_to_image(
        translation_global=(0.0, 0.0, 10.0),
        size_wlh=(2.0, 4.0, 2.0),
        rotation_global_wxyz=(1.0, 0.0, 0.0, 0.0),
        ego_translation=(0.0, 0.0, 0.0),
        ego_rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_translation=(0.0, 0.0, 0.0),
        sensor_rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
        camera_intrinsic=((100.0, 0.0, 50.0), (0.0, 100.0, 40.0), (0.0, 0.0, 1.0)),
        image_width=100,
        image_height=80,
    )

    assert bbox is not None
    left, top, right, bottom = bbox
    assert 0.0 <= left < right <= 100.0
    assert 0.0 <= top < bottom <= 80.0
    assert left < 50.0 < right
    assert top < 40.0 < bottom


def test_split_scene_tokens_is_deterministic_and_disjoint() -> None:
    counts = {f"scene-{index:04d}": index + 1 for index in range(20)}

    first = split_scene_tokens(counts, dev_fraction=0.6, seed=17)
    second = split_scene_tokens(counts, dev_fraction=0.6, seed=17)

    assert first == second
    assert set(first["research_dev"]).isdisjoint(first["sealed_validation"])
    assert set(first["research_dev"]) | set(first["sealed_validation"]) == set(counts)
    assert len(first["research_dev"]) >= 10
    assert len(first["sealed_validation"]) >= 10


def test_centered_ttc_events_use_real_timestamps_and_track_continuity() -> None:
    rows = [
        {
            "scene_token": "scene-a",
            "instance_token": "track-1",
            "sample_token": f"sample-{index}",
            "timestamp_seconds": index * 0.5,
            "longitudinal_distance_m": 20.0 - index,
            "lateral_distance_m": 0.2,
            "bbox_height_px": 40.0,
        }
        for index in range(5)
    ]

    events = centered_ttc_events(
        rows,
        maximum_ttc_seconds=20.0,
        closing_epsilon_mps=0.05,
        ego_path_half_width_m=2.5,
        minimum_bbox_height_px=25.0,
    )

    assert len(events) == 3
    assert events[1]["oracle_ttc_seconds"] == pytest.approx(9.0)
    assert events[1]["oracle_first_sample_token"] == "sample-1"
    assert events[1]["oracle_last_sample_token"] == "sample-3"


def test_v7_bbox_expansion_is_causal_and_scale_normalized() -> None:
    rate = causal_bbox_angular_expansion(
        previous_bbox=(10.0, 10.0, 30.0, 30.0),
        current_bbox=(8.0, 8.0, 32.0, 32.0),
        elapsed_seconds=0.5,
    )

    assert rate == pytest.approx(math.log(24.0 / 20.0) / 0.5)
    assert causal_bbox_angular_expansion(
        previous_bbox=(8.0, 8.0, 32.0, 32.0),
        current_bbox=(10.0, 10.0, 30.0, 30.0),
        elapsed_seconds=0.5,
    ) < 0.0


def test_v7_multiscale_aggregation_requires_positive_supported_evidence() -> None:
    assert aggregate_multiscale_expansion((0.10, 0.12), bbox_rate=0.11) == pytest.approx(
        0.11
    )
    assert aggregate_multiscale_expansion((None, -0.2), bbox_rate=-0.1) is None


def test_v8_robust_expansion_is_causal_and_rejects_an_outlier() -> None:
    estimate = causal_robust_expansion(
        ((0.0, 0.10), (0.5, 2.00), (1.0, 0.11)),
        horizon_seconds=2.0,
        decay_seconds=1.0,
        minimum_support=2,
        maximum_relative_mad=1.0,
    )

    assert estimate.rate == pytest.approx(0.11)
    assert estimate.support == 3
    assert estimate.uncertainty is not None
    assert estimate.reason == "finite"


def test_v8_robust_expansion_abstains_on_unstable_history() -> None:
    estimate = causal_robust_expansion(
        ((0.0, 0.02), (0.5, 0.40), (1.0, 0.08)),
        horizon_seconds=2.0,
        decay_seconds=1.0,
        minimum_support=2,
        maximum_relative_mad=0.25,
    )

    assert estimate.rate is None
    assert estimate.uncertainty is not None
    assert estimate.uncertainty > 0.25
    assert estimate.reason == "uncertain"


def test_v8_robust_expansion_rejects_non_monotonic_timestamps() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        causal_robust_expansion(
            ((0.5, 0.1), (0.5, 0.2)),
            horizon_seconds=2.0,
            decay_seconds=1.0,
            minimum_support=2,
            maximum_relative_mad=1.0,
        )
