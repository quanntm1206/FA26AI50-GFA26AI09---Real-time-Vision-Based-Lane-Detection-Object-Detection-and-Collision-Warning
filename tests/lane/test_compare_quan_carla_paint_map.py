"""Map-to-rendered-paint diagnostic must preserve coverage and abstain on no paint."""

import math

import numpy as np

from scripts.compare_quan_carla_paint_map import camera_intrinsics, nearest_mask_pixel


def test_intrinsics_uses_horizontal_fov_and_square_pixels() -> None:
    fx, fy, cx, cy = camera_intrinsics(100, 50, 90.0)
    assert math.isclose(fx, 50.0)
    assert math.isclose(fy, 50.0)
    assert (cx, cy) == (50.0, 25.0)


def test_nearest_mask_pixel_is_explicit_lower_bound() -> None:
    mask = np.zeros((5, 6), dtype=bool)
    mask[2, 4] = True
    assert nearest_mask_pixel(mask, 1.0, 2.0) == (3.0, 4, 2)
    assert nearest_mask_pixel(mask, 4.0, 2.0) == (0.0, 4, 2)
    assert nearest_mask_pixel(np.zeros_like(mask), 1.0, 2.0) is None
