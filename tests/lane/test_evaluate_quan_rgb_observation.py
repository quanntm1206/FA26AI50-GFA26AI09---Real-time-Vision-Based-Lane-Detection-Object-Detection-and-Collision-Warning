"""Detector coverage must fail closed before any numeric-intrusion claim."""

import pytest

from scripts.evaluate_quan_rgb_observation import classify_observation, coverage_decision


def _prediction(lane_count: int, left: bool, right: bool) -> dict:
    return {"pixel_lanes": [[(0, 0)]] * lane_count,
            "left_ground_points_m": [(1, 1, 0)] if left else [],
            "right_ground_points_m": [(1, -1, 0)] if right else []}


def test_bilateral_observation_is_still_not_physical_numeric_ready() -> None:
    result = classify_observation(_prediction(2, True, True))
    assert result["geometry_status"] == "BILATERAL_DETECTED"
    assert result["numeric_ready"] is False
    assert result["reason_codes"] == []


def test_one_or_no_boundary_abstains() -> None:
    assert classify_observation(_prediction(1, True, False))["reason_codes"] == ["ONE_BOUNDARY_ONLY"]
    assert classify_observation(_prediction(0, False, False))["reason_codes"] == ["NO_BOUNDARY"]


def test_impossible_pair_count_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="prediction geometry contract"):
        classify_observation(_prediction(1, True, True))


def test_low_bilateral_coverage_is_not_mislabeled_numeric_gate_failure() -> None:
    decision = coverage_decision(bilateral_frames=8, total_frames=30)
    assert decision["status"] == "DEVELOPMENT_OBSERVATION_DIAGNOSTIC_ONLY"
    assert decision["numeric_gate_status"] == "NOT_EVALUATED_NO_INDEPENDENT_GT"
    assert decision["bilateral_reference_below_90_percent"] is True
