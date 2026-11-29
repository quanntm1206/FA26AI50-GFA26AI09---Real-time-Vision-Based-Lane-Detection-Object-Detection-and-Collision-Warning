"""RGB lane-pair identity diagnostics must reject same-side pseudo-corridors."""

import pytest

from scripts.audit_quan_rgb_identity import classify_pair, lane_paint_distances


def _prediction(left, right):
    return {"pixel_lanes": [[(2, 2)], [(8, 2)]],
            "left_ground_points_m": [[5, left, 0]] if left is not None else [],
            "right_ground_points_m": [[5, right, 0]] if right is not None else []}


def test_same_side_pair_is_not_bilateral_ego_candidate() -> None:
    result = classify_pair(_prediction(5.2, 1.7))
    assert result["identity_status"] == "SAME_SIDE_PAIR_REJECTED"
    assert result["reason_codes"] == ["BOTH_BOUNDARIES_ON_SAME_VEHICLE_SIDE"]
    assert result["numeric_ready"] is False


def test_cross_side_pair_remains_candidate_not_verified_identity() -> None:
    result = classify_pair(_prediction(1.8, -1.8))
    assert result["identity_status"] == "CROSS_SIDE_PAIR_CANDIDATE"
    assert result["numeric_ready"] is False


def test_one_boundary_or_center_ambiguous_abstains() -> None:
    assert classify_pair(_prediction(1.8, None))["identity_status"] == "ONE_BOUNDARY_ONLY"
    assert classify_pair(_prediction(1.8, 0.01))["identity_status"] == "NEAR_CENTER_AMBIGUOUS"


def test_invalid_geometry_rejected() -> None:
    with pytest.raises(ValueError):
        classify_pair(_prediction(float("nan"), -1.8))


def test_paint_distance_is_not_identity_metric() -> None:
    import numpy as np

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2, 2] = 255
    result = lane_paint_distances([[(2, 2)], [(8, 2)]], mask)
    assert result[0] == 0.0
    assert result[1] > 0.0
