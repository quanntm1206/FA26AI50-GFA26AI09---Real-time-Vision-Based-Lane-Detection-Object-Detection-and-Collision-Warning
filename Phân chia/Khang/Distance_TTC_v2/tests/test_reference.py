"""Run: python -m tests.test_reference   (or pytest)"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.reference import z_nearest


def test_hand_cases():
    # ry = -pi/2: the car's length lies along the camera axis -> the nearest end is l/2 closer than the centre
    assert abs(z_nearest(20.0, 4.0, 1.6, -np.pi / 2) - 18.0) < 1e-12
    # ry = 0: the car's width lies along the camera axis -> Z - w/2
    assert abs(z_nearest(20.0, 4.0, 1.6, 0.0) - (20.0 - 0.8)) < 1e-12


def test_vectorised():
    z = z_nearest(np.array([20.0, 10.0]), np.array([4.0, 4.0]), np.array([1.6, 1.6]), np.array([0.0, np.pi / 2]))
    assert np.allclose(z, [19.2, 8.0])


def test_matches_brute_force_on_real_labels():
    from dtt.config import load_config, path_of
    from dtt.kitti_io import list_frames, read_label
    cfg = load_config()
    try:
        frames = list_frames(cfg)[:400]
    except Exception:
        pytest.skip("KITTI labels not available")
    if not frames:
        pytest.skip("KITTI labels not available")
    base = path_of(cfg, "kitti_object") / "label_2"
    rows = [o for fr in frames for o in read_label(base / f"{fr}.txt") if o["type"] in cfg["filter"]["classes"]][:200]
    assert len(rows) == 200
    for o in rows:
        corners = [o["Z"] - np.sin(o["ry"]) * sl * o["dim_l"] / 2 + np.cos(o["ry"]) * sw * o["dim_w"] / 2
                   for sl in (1, -1) for sw in (1, -1)]
        assert abs(min(corners) - z_nearest(o["Z"], o["dim_l"], o["dim_w"], o["ry"])) < 1e-9


if __name__ == "__main__":
    test_hand_cases(); test_vectorised(); test_matches_brute_force_on_real_labels()
