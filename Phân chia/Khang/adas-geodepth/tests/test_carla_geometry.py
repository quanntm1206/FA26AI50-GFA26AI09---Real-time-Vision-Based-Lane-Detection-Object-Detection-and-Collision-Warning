import math

import numpy as np

from geodepth.data.carla_geometry import fov_to_fx, nearest_longitudinal, project_box


def _box(cx, cy, cz, length=4.0, w=2.0, h=1.5):
    return np.array([[cx + sx * length / 2, cy + sy * w / 2, cz + sz * h / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def test_nearest_longitudinal_identity_camera():
    verts = _box(20.0, 0.0, 0.75)  # world == camera (UE axes: x forward, y right, z up)
    assert math.isclose(nearest_longitudinal(np.eye(4), verts), 18.0)


def test_nearest_longitudinal_uses_bottom_face_only():
    verts = _box(20.0, 0.0, 0.75)
    verts[verts[:, 2] > 1.0, 0] -= 5.0  # top face leaning towards camera must be ignored
    assert math.isclose(nearest_longitudinal(np.eye(4), verts), 18.0)


def test_projection_centre_and_fx():
    fx = fov_to_fx(1242, 90.0)
    assert math.isclose(fx, 621.0)
    box = project_box(np.eye(4), _box(20.0, 0.0, 0.0, length=0.01, w=0.01, h=0.01), fx, 621.0, 187.5, (1242, 375))
    assert box is not None and abs((box[0] + box[2]) / 2 - 621.0) < 1 and abs((box[1] + box[3]) / 2 - 187.5) < 1


def test_projection_behind_camera_none():
    assert project_box(np.eye(4), _box(-10.0, 0.0, 0.0), 621.0, 621.0, 187.5, (1242, 375)) is None


def test_visible_fraction_either_byte_order():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("cap", Path(__file__).parents[1] / "scripts" / "carla" / "capture_distance_gt.py")
    cap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cap)
    inst = np.zeros((10, 10, 4), np.uint8)
    inst[:5, :, 1], inst[:5, :, 0] = 0x34, 0x12  # G=0x34, B=0x12
    assert math.isclose(cap.visible_fraction(inst, [0, 0, 10, 10], 0x1234), 0.5)
    assert math.isclose(cap.visible_fraction(inst, [0, 0, 10, 10], 0x3412), 0.5)
    assert cap.visible_fraction(inst, [0, 0, 10, 10], 7) == 0.0
