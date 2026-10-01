from pathlib import Path

import numpy as np

from scripts.quan_y_laneatt_coordinates import filter_official_writer_points


def test_official_culane_writer_mask_is_still_present():
    source = Path("external/lane/laneatt/lib/datasets/culane.py").read_text(encoding="utf-8")
    assert "valid_mask = (xs >= 0) & (xs < 1)" in source


def test_laneatt_policy_drops_out_of_frame_points_without_clipping():
    points = np.array([[1646.651, 504.0], [1640.0, 503.0],
                       [1639.9, 502.0], [988.5, 501.0]])
    filtered, dropped = filter_official_writer_points(points, width=1640, height=590)
    np.testing.assert_array_equal(filtered, points[2:])
    assert dropped == 2
    assert filtered[:, 0].max() < 1640


def test_laneatt_policy_keeps_empty_lane_empty():
    filtered, dropped = filter_official_writer_points(
        np.array([[1646.0, 100.0], [1641.0, 90.0]]), width=1640, height=590)
    assert filtered.shape == (0, 2)
    assert dropped == 2
