"""Synthetic tests of the v12 nuScenes GT geometry (src/dtt/v12/nusc.py): projection, truncation, DistFormer-style GT, TTC."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtt.v12 import nusc

K = np.array([[1000.0, 0, 800.0], [0, 1000.0, 450.0], [0, 0, 1.0]])
IMSZ = (1600, 900)
IDQ = [1.0, 0.0, 0.0, 0.0]


def cam_box(cx, cy, cz, w=2.0, l=4.0, h=1.5):
    """Corners in a camera-like frame (x right, y down, z forward), axis-aligned: use quaternion identity -> the box 'x' is length.
    nusc.box_corners puts length on x, width on y, height on z of the frame it is given; for camera-frame tests we only need a
    convex axis-aligned hexahedron, so size = (w along y, l along x, h along z)."""
    return nusc.box_corners([cx, cy, cz], (w, l, h), IDQ)


def test_quat_to_rot_z90():
    R = nusc.quat_to_rot([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_box_corners_size_and_centre():
    c = nusc.box_corners([1, 2, 3], (2.0, 4.0, 1.5), IDQ)
    assert c.shape == (8, 3)
    assert np.allclose(c.mean(0), [1, 2, 3])
    assert (
        np.ptp(c[:, 0]) == pytest.approx(4.0)
        and np.ptp(c[:, 1]) == pytest.approx(2.0)
        and np.ptp(c[:, 2]) == pytest.approx(1.5)
    )


def test_transform_roundtrip():
    T = nusc.make_T([3.0, -1.0, 0.5], [0.9238795325, 0.0, 0.0, 0.3826834324])
    p = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(nusc.apply_T(nusc.inv_T(T), nusc.apply_T(T, p)), p)


def test_project_box_untruncated_matches_pinhole():
    cc = cam_box(
        0.0, 0.0, 20.0, w=1.0, l=2.0, h=1.0
    )  # span x [-1,1], y [-0.5,0.5], z [19.5,20.5]
    pj = nusc.project_box(cc, K, IMSZ)
    assert pj["ok"] and pj["trunc"] == pytest.approx(0.0, abs=1e-9)
    # nearest face (z=19.5) gives the widest extent: x +-1 m -> +-1000/19.5 px, y +-0.5 m
    assert pj["x2"] - pj["x1"] == pytest.approx(2 * 1000 / 19.5)
    assert pj["y2"] - pj["y1"] == pytest.approx(2 * 0.5 * 1000 / 19.5)


def test_project_box_truncation_fraction():
    # shift so that exactly the right half of the (unclipped) box lies beyond the image edge
    cc = cam_box(0.0, 0.0, 20.0, w=1.0, l=2.0, h=1.0)
    ux = lambda x, z: 800 + 1000 * x / z
    # box x-extent in px is [800-1000/19.5, 800+1000/19.5]; move centre so its centre sits on the right edge (u=1600)
    shift = (1600 - 800) / 1000 * 20.0
    pj = nusc.project_box(cc + np.array([shift, 0, 0]), K, IMSZ)
    assert pj["ok"]
    assert 0.35 < pj["trunc"] < 0.55 and pj["x2"] == pytest.approx(1600.0)
    # fully outside -> not ok
    assert not nusc.project_box(cc + np.array([4 * shift, 0, 0]), K, IMSZ)["ok"]


def test_project_box_behind_and_straddling_near_plane():
    assert not nusc.project_box(cam_box(0, 0, -10.0), K, IMSZ)["ok"]
    cc = cam_box(0.0, 0.0, 0.0, w=1.0, l=2.0, h=1.0)  # straddles z=0: half in front
    pj = nusc.project_box(cc, K, IMSZ)
    assert pj["ok"] and pj["n_front"] == 4
    assert pj["trunc"] > 0.9  # near-plane clip blows the box up beyond the image


def test_gt_distformer_percentile_and_empty():
    # world == camera frame here (T = I); height axis = world z, so build the box around z axis: depth along world x? use T that
    # maps world (x,y,z) -> camera (x=y, y=-z, z=x): camera Z = world x.
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], float)
    corners = nusc.box_corners(
        [20.0, 0.0, 1.0], (2.0, 4.0, 2.0), IDQ
    )  # x in [18,22], y in [-1,1], z in [0,2]
    # 100 points on a vertical line with strictly increasing height AND increasing depth (x = 18 + 4*h/2)
    h = np.linspace(0.01, 1.99, 100)
    pts = np.c_[18.0 + 2.0 * h, np.zeros(100), h]
    far = np.array([[40.0, 0, 1.0], [20.0, 5.0, 1.0]])  # outside the box
    z, n = nusc.gt_distformer(np.vstack([pts, far]), corners, T)
    assert n == 100
    k = int(0.1 * 100)
    assert z == pytest.approx(
        18.0 + 2.0 * h[k]
    )  # index int(0.1 N) of the height-sorted points
    z0, n0 = nusc.gt_distformer(far, corners, T)
    assert (z0, n0) == (nusc.DF_EMPTY, 0)


def test_df_uses_height_not_depth_order():
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], float)
    corners = nusc.box_corners([20.0, 0.0, 1.0], (2.0, 4.0, 2.0), IDQ)
    h = np.linspace(0.01, 1.99, 50)
    pts = np.c_[22.0 - 2.0 * h, np.zeros(50), h]  # depth DEcreases with height
    z, n = nusc.gt_distformer(pts, corners, T)
    assert z == pytest.approx(
        22.0 - 2.0 * h[int(0.1 * 50)]
    )  # NOT the depth minimum (20.0)


def test_horizon_row_pitch():
    # camera looking level: ego z (up) = -y_cam -> horizon at cy
    R = np.array(
        [[0, -1, 0], [0, 0, -1], [1, 0, 0]], float
    )  # cam_from_ego for a level, forward camera
    assert nusc.horizon_row(K, R) == pytest.approx(450.0)
    a = np.deg2rad(2.0)  # camera pitched down by 2 deg -> horizon moves UP
    Rp = (
        np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ R
    )
    assert nusc.horizon_row(K, Rp) == pytest.approx(450.0 - 1000 * np.tan(a), abs=1e-6)


def test_smooth_track_linear_and_quadratic_exact():
    t = np.arange(7) * 0.5
    z = 30.0 - 5.0 * t
    zs, dz, n, deg = nusc.smooth_track(t, z, 3)
    assert (
        (n, deg) == (5, 2) and zs == pytest.approx(z[3]) and dz == pytest.approx(-5.0)
    )
    assert nusc.ttc_from(zs, dz) == pytest.approx(z[3] / 5.0)
    zq = 40.0 - 6.0 * t + 0.4 * t**2
    zs, dz, n, deg = nusc.smooth_track(t, zq, 3)
    assert dz == pytest.approx(-6.0 + 0.8 * t[3])


def test_smooth_track_edges_and_degenerate():
    t = np.arange(4) * 0.5
    z = 20.0 - 2.0 * t
    _, dz, n, deg = nusc.smooth_track(t, z, 0)  # window i0..i0+2 -> 3 points, linear
    assert (n, deg) == (3, 1) and dz == pytest.approx(-2.0)
    assert np.isnan(nusc.smooth_track(t[:2], z[:2], 0)[0])


def test_smoothing_reduces_noise_vs_finite_difference():
    rng = np.random.default_rng(1)
    t = np.arange(40) * 0.5
    z = 50.0 - 4.0 * t + rng.normal(0, 0.15, 40)
    fd = np.diff(z) / np.diff(t)
    sm = np.array([nusc.smooth_track(t, z, i)[1] for i in range(2, 38)])
    assert np.std(sm + 4.0) < np.std(fd + 4.0)


def test_ttc_from_rules():
    assert np.isnan(nusc.ttc_from(10.0, +1.0))  # receding
    assert np.isnan(nusc.ttc_from(10.0, -0.1))  # below V_APPROACH_MIN
    assert nusc.ttc_from(10.0, -2.0) == pytest.approx(5.0)
    assert np.isnan(nusc.ttc_from(-1.0, -2.0))


def test_kitti_like_mapping():
    assert nusc.kitti_like("vehicle.car") == ("Car", "car")
    assert nusc.kitti_like("human.pedestrian.child")[0] == "Pedestrian"
    assert (
        nusc.kitti_like("vehicle.bicycle")[0] == "Cyclist"
        and nusc.kitti_like("vehicle.motorcycle")[0] == "Cyclist"
    )
    assert nusc.kitti_like("human.pedestrian.stroller") == ("Other", "")


def _fake_meta(n=7, ego_v=5.0, obj_v=0.0, dt=0.5):
    """n keyframes at 2 Hz: ego drives +x at ego_v (x forward, camera looks along ego +x, rotation = the nuScenes CAM_FRONT one);
    one instance 40 m ahead at t=0 moving along +x at obj_v. Returns (Meta, rows DataFrame)."""
    import pandas as pd

    q_cam = [0.5, -0.5, 0.5, -0.5]                 # CAM_FRONT-like: camera z = ego x, camera x = -ego y, camera y = -ego z
    d = dict(scenes={"s": dict(token="s", log="l", location="x", samples=[f"k{i}" for i in range(n)])}, samples={}, sd={}, poses={},
             cals={"cc": dict(t=[0.0, 0.0, 1.5], r=q_cam, K=K.tolist()), "cl": dict(t=[0.0, 0.0, 1.8], r=IDQ, K=K.tolist())},
             anns={}, sweeps={"s": []})
    for i in range(n):
        t = i * dt
        d["poses"][f"p{i}"] = dict(t=[ego_v * t, 0.0, 0.0], r=IDQ, ts=int(t * 1e6))
        d["sd"][f"c{i}"] = dict(file="x", ts=int(t * 1e6), key=True, sample=f"k{i}", pose=f"p{i}", cal="cc", w=1600, h=900)
        d["sd"][f"l{i}"] = dict(file="y", ts=int(t * 1e6), key=True, sample=f"k{i}", pose=f"p{i}", cal="cl", w=None, h=None)
        d["samples"][f"k{i}"] = dict(scene="s", ts=int(t * 1e6), anns=[f"a{i}"], cam_sd=f"c{i}", lid_sd=f"l{i}")
        d["anns"][f"a{i}"] = dict(sample=f"k{i}", inst="I", cat="vehicle.car", vis="4", attrs=[], t=[40.0 + obj_v * t, 0.0, 1.0],
                                  size=[2.0, 4.0, 1.5], r=IDQ, nlid=10, nrad=0)
    rows = pd.DataFrame([dict(ann_token=f"a{i}", instance_token="I", sample_token=f"k{i}", split="val", timestamp=i * int(dt * 1e6),
                              kitti_cls="Car") for i in range(n)])
    return nusc.Meta(d, "."), rows


def test_track_rows_static_object_closes_at_ego_speed(tmp_path):
    meta, rows = _fake_meta()
    tr = {r["sample_token"]: r for r in nusc.track_rows(meta, rows, tmp_path)}
    r = tr["k3"]
    assert r["dzdt_smooth"] == pytest.approx(-5.0, abs=1e-6) and r["fit_n"] == 5
    # near face of the box: x_front = 40 - 2 (length 4 along x) from the ego origin; camera is at the ego origin -> Z = 38 - 5*t(k3)
    assert r["z_near"] == pytest.approx(38.0 - 5.0 * 1.5, abs=1e-6)
    assert r["ttc_gt"] == pytest.approx(r["z_near"] / 5.0, abs=1e-6)
    assert r["obj_speed"] == pytest.approx(0.0, abs=1e-9)


def test_track_rows_lead_vehicle_relative_speed(tmp_path):
    meta, rows = _fake_meta(ego_v=10.0, obj_v=4.0)
    r = {x["sample_token"]: x for x in nusc.track_rows(meta, rows, tmp_path)}["k3"]
    assert r["dzdt_smooth"] == pytest.approx(-6.0, abs=1e-6) and r["moving"]
    assert r["dzdt_back"] == pytest.approx(-6.0, abs=1e-6) and r["dzdt_cent"] == pytest.approx(-6.0, abs=1e-6)
