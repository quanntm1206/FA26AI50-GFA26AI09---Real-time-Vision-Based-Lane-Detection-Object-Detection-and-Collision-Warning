"""Map-conditioned paint components must not silently relabel ambiguous marks."""

import numpy as np

from scripts.analyze_quan_paint_components import assign_components, nearest_side_pixel


def test_two_clear_components_assign_to_separate_map_sides() -> None:
    mask = np.zeros((12, 12), dtype=bool)
    mask[2:10, 2] = True
    mask[2:10, 9] = True
    left = [(2.0, 2.0), (2.0, 9.0)]
    right = [(9.0, 2.0), (9.0, 9.0)]
    result = assign_components(mask, left, right, max_distance_px=2.0, margin_px=1.0)
    assert result["left_pixels"] == 8
    assert result["right_pixels"] == 8
    assert result["unknown_pixels"] == 0
    assert nearest_side_pixel(result["left_mask"], 2.0, 5.0)[0] == 0.0


def test_equally_close_component_abstains() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:7, 5] = True
    result = assign_components(mask, [(3.0, 3.0), (3.0, 7.0)],
                               [(7.0, 3.0), (7.0, 7.0)],
                               max_distance_px=4.0, margin_px=1.0)
    assert result["unknown_pixels"] == 4
    assert result["left_pixels"] == result["right_pixels"] == 0
    assert nearest_side_pixel(result["left_mask"], 3.0, 5.0) is None


def test_component_outside_both_map_curves_abstains() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[1, 1] = True
    result = assign_components(mask, [(8.0, 7.0), (8.0, 9.0)],
                               [(9.0, 7.0), (9.0, 9.0)],
                               max_distance_px=2.0, margin_px=1.0)
    assert result["unknown_pixels"] == 1
