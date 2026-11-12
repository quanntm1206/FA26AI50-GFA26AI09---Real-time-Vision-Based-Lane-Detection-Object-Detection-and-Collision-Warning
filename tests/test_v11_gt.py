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


# ------------------------------------------------------------------ amendment A1: DistFormer-exact GT
from dtt.v11.gt_lidar import DF_EMPTY, df_filter_masks, df_points_in_hull, df_box_corners_velo, gt_distformer_exact

_TR = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], float)     # velodyne (x fwd, y left, z up) -> camera
_R0 = np.eye(3)


def _cam_to_velo(p):
    p = np.asarray(p, float)
    return np.c_[p[:, 2], -p[:, 0], -p[:, 1]]


def test_df_exact_sorts_by_velodyne_z_not_depth():
    # 20 points in a box (cam bottom centre (0,1,10), h=2, w=2, l=4): height rises while depth FALLS
    i = np.arange(20)
    depth, zup = 10.9 - 0.08 * i, -0.9 + 0.09 * i
    pts = np.c_[depth, np.zeros(20), zup]                      # velodyne x=depth, y=0, z=height
    rng = np.random.RandomState(0)
    pts = pts[rng.permutation(20)]
    d, n = gt_distformer_exact(pts, _TR, _R0, 0.0, 1.0, 10.0, 2.0, 2.0, 4.0, 0.0)
    assert n == 20
    assert np.isclose(d, 10.9 - 0.08 * 2, atol=1e-5)           # int(0.1*20)=2 -> third lowest point (depth 10.74), not the nearest by depth
    assert not np.isclose(d, np.percentile(depth, 10), atol=1e-2)   # percentile of depth would be ~9.5


def test_df_exact_index_is_floor_of_tenth():
    i = np.arange(9)                                            # N=9 -> int(0.9)=0 -> lowest point
    pts = np.c_[10.5 - 0.1 * i, np.zeros(9), -0.9 + 0.2 * i]
    d, n = gt_distformer_exact(pts, _TR, _R0, 0.0, 1.0, 10.0, 2.0, 2.0, 4.0, 0.0)
    assert n == 9 and np.isclose(d, 10.5, atol=1e-5)


def test_df_exact_empty_and_outside():
    pts = np.array([[30.0, 0, 0], [10, 5, 0]])
    d, n = gt_distformer_exact(pts, _TR, _R0, 0.0, 1.0, 10.0, 2.0, 2.0, 4.0, 0.0)
    assert d == DF_EMPTY and n == 0
    assert d == -1.0


def test_df_hull_matches_oriented_box_test():
    rng = np.random.RandomState(1)
    cam = rng.uniform([-6, -3, 4], [6, 2, 16], size=(4000, 3))
    for ry in (0.0, 0.7, -1.9, np.pi / 2, 3.0):
        X, Y, Z, h, w, l = 0.5, 1.0, 10.0, 1.6, 1.8, 4.2
        ref = points_in_box(cam, X, Y, Z, h, w, l, ry)
        got = df_points_in_hull(_cam_to_velo(cam), df_box_corners_velo(X, Y, Z, h, w, l, ry, _TR, _R0))
        assert (ref != got).sum() <= 2, (ry, (ref != got).sum())   # only points within float noise of a face may differ
        assert ref.sum() > 50


def test_df_filter_masks():
    import pandas as pd
    df = pd.DataFrame(dict(type=["Car", "Van", "Pedestrian", "Cyclist", "Car"], df_exact=[10.0, 12.0, -1.0, 5.0, 0.0]))
    m = df_filter_masks(df)
    assert m["df_code"].tolist() == [True, True, False, True, False]
    assert m["df_paper3"].tolist() == [True, False, False, True, False]
    assert m["car_only"].tolist() == [True, False, False, False, False]
