import pytest

from scripts.evaluate_quan_carla_metric import metrics, project_world_to_pixel, signed_intrusion


def test_project_world_camera_axis_and_right() -> None:
    inverse = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    assert project_world_to_pixel((10, 0, 0), inverse, 100, 100, 50, 40) == (50, 40)
    assert project_world_to_pixel((10, 1, -1), inverse, 100, 100, 50, 40) == (60, 50)
    assert project_world_to_pixel((-1, 0, 0), inverse, 100, 100, 50, 40) is None


def test_signed_intrusion_and_abstention_metrics() -> None:
    assert signed_intrusion({"left_clearance_m": -0.1}, "left") == pytest.approx(0.1)
    rows = [
        {"side": "left", "ground_truth": {"left_clearance_m": -0.1},
         "estimate": {"left_clearance_m": -0.08}},
        {"side": "left", "ground_truth": {"left_clearance_m": 0.1},
         "estimate": {"left_clearance_m": None}},
    ]
    result = metrics(rows)
    assert result["samples"] == 2
    assert result["valid_intrusion"] == 1
    assert result["unknown_rate"] == 0.5
    assert result["intrusion_mae_m"] == pytest.approx(0.02)
    assert result["crossing_tp"] == 1


def test_abstained_true_crossing_counts_as_false_negative() -> None:
    row = {"side": "left", "ground_truth": {"left_clearance_m": -0.2},
           "estimate": {"left_clearance_m": None}}
    result = metrics([row])
    assert result["crossing_fn"] == 1
    assert result["crossing_unknown_positive_fn"] == 1
    assert result["crossing_recall"] == 0
