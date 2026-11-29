"""Depth comparison distinguishes camera-forward Z from Euclidean ray length."""

import numpy as np

from scripts.validate_quan_carla_depth_projection import camera_coordinates, depth_residuals


def test_world_point_uses_recorded_inverse_matrix() -> None:
    inverse = np.eye(4)
    inverse[0, 3] = -1.0
    assert camera_coordinates([4.0, 2.0, 0.0], inverse) == (3.0, 2.0, 0.0)


def test_forward_depth_is_not_euclidean_distance() -> None:
    result = depth_residuals(3.0, (3.0, 4.0, 0.0))
    assert result == {"abs_forward_residual_m": 0.0,
                      "abs_euclidean_residual_m": 2.0}
