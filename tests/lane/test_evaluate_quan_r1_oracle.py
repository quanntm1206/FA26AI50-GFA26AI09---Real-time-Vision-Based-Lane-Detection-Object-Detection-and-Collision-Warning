"""Saved-map R1 upper-bound replay has no detector or future-frame inputs."""

from __future__ import annotations

import pytest

from scripts.evaluate_quan_r1_oracle import replay_saved_ground_truth, summarize_oracle_rows


def test_replay_saved_ground_truth_reports_coverage_not_imputation() -> None:
    base = {
        "pose_world": {"location": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
        "ego_footprint_vehicle_m": [[-1.8, -0.9], [-1.8, 0.9], [1.8, -0.9], [1.8, 0.9]],
        "boundary_world_points_m": {"left": [[x, -1.75, 0.0] for x in range(-8, 21)]},
    }
    value, reason = replay_saved_ground_truth(base, "left")
    assert reason is None
    assert value == pytest.approx(-0.85)
    base["boundary_world_points_m"]["left"] = [[x, -1.75, 0.0] for x in range(5, 21)]
    value, reason = replay_saved_ground_truth(base, "left")
    assert value is None
    assert reason == "footprint corner outside boundary coverage"


def test_oracle_summary_counts_unknown_on_positive_as_false_negative() -> None:
    rows = [
        {"scenario": "curve", "side": "left", "ground_truth_signed_intrusion_m": 0.1,
         "numeric": {"oracle_visible_strict": None, "oracle_visible_quadratic": None,
                     "oracle_visible_pose_memory": None}},
        {"scenario": "curve", "side": "left", "ground_truth_signed_intrusion_m": -0.1,
         "numeric": {"oracle_visible_strict": None, "oracle_visible_quadratic": -0.1,
                     "oracle_visible_pose_memory": None}},
    ]
    result = summarize_oracle_rows(rows)
    metric = result["overall"]["oracle_visible_quadratic"]
    assert metric["valid"] == 1
    assert metric["crossing_fn"] == 1
    assert metric["coverage_on_valid_ground_truth"] == 0.5
