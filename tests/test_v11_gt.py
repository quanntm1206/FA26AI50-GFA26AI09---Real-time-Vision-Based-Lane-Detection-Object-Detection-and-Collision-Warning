import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.v11.gt_lidar import lidar_distance, points_in_box, project_to_image, velo_to_cam


def test_inside_box_axis_aligned():
    # bottom centre (0,1.5,10), h=1.5 w=2 l=4, ry=0: x in [-2,2], z in [9,11], y_cam in [0,1.5] (y down)
    pts = np.array([[0, 0.75, 10], [1.9, 1.4, 10.9], [2.1, 0.75, 10], [0, 1.6, 10], [0, 0.75, 11.1], [0, -0.1, 10]], float)
    m = points_in_box(pts, 0, 1.5, 10, 1.5, 2.0, 4.0, 0.0)
    assert m.tolist() == [True, True, False, False, False, False]


def test_inside_box_rotated_90():
    # ry=pi/2 swaps the roles: length axis now along camera z (up to sign)
    p = np.array([[0.0, 0.0, 11.5], [1.5, 0.0, 10.0]])   # y=0 is the bottom face (included)
    m = points_in_box(p, 0, 0, 10, 1.5, 2.0, 4.0, np.pi / 2)
    assert m.tolist() == [True, False]   # |dz|=1.5<=l/2=2 inside; |dx|=1.5>w/2=1 outside


def test_percentile_known():
    d = np.arange(1, 101, dtype=float)
    assert np.isclose(lidar_distance(d, 10.0), np.percentile(d, 10))
    assert np.isclose(lidar_distance(d, 10.0), 10.9)
    assert np.isnan(lidar_distance([]))


def test_projection_and_velo_to_cam():
    # velodyne (x fwd, y left, z up) -> camera (x right, y down, z fwd): Tr = standard permutation, R0 = I
    Tr = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], float)
    cam = velo_to_cam(np.array([[10.0, 2.0, 1.0, 0.5]]), Tr, np.eye(3))
    assert np.allclose(cam, [[-2.0, -1.0, 10.0]])
    P2 = np.array([[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], float)
    uv = project_to_image(cam, P2)
    assert np.allclose(uv, [[600 - 140, 180 - 70]])


def test_end_to_end_box_depth():
    # points uniformly along depth 9..11 inside a box centred at z=10 (w=2 -> ry=0): p10 ~ 9.2
    z = np.linspace(9, 11, 101)
    pts = np.c_[np.zeros(101), np.full(101, -0.5), z]       # y=-0.5: above the bottom (y<=0), inside h=1.5
    m = points_in_box(pts, 0, 0, 10, 1.5, 2.0, 4.0, 0.0)
    assert m.all()
    assert np.isclose(lidar_distance(pts[m, 2]), 9.2)
