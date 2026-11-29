import numpy as np

from scripts.associate_quan_multiview_ground import associate, ground_points, mount


def test_visual_wheel_pixel_projects_near_vehicle_ground():
    x, y, valid = ground_points(np.array([420.0]), np.array([484.0]), mount("left", "third"))
    assert valid[0]
    assert 1.2 < x[0] < 1.4
    assert -0.9 < y[0] < -0.7


def test_association_rejects_different_line_and_same_view():
    base = {"slope": 0.0, "residual_p95_m": 0.02}
    items = [{**base, "view": "third", "y_at_vehicle_center_m": -1.0},
             {**base, "view": "front_oblique", "y_at_vehicle_center_m": -1.1},
             {**base, "view": "rear_oblique", "y_at_vehicle_center_m": 1.0},
             {**base, "view": "third", "y_at_vehicle_center_m": -1.05}]
    pairs = associate(items, side="left")
    assert len(pairs) == 2  # distinct third-view candidates, no same-view pair
    assert all(pair["views"] == ["front_oblique", "third"] for pair in pairs)
