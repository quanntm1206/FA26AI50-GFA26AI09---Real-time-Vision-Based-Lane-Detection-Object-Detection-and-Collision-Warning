"""v6: ground-plane cue, log inverse-variance fusion, leave-one-out frame scale, ROI statistics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.fm_depth import roi_stats
from dtt.fusion import fit_cue, frame_scale_loo, fuse_log
from dtt.v6 import camera_offsets, gp_z, methods

CFG = dict(
    camera_height_m=1.65, horizon_offset_px=0, gp_min_px=5, v6=dict(gp_bottom_edge_px=3)
)
P0 = dict(bias=0.0, a=0.05, b=0.0, sigma_min=0.01)


def test_ground_plane_recovers_synthetic_distance():
    fy, cy, cam_h = 721.5, 172.9, 1.65
    z = np.array([5.0, 12.0, 30.0, 60.0])
    y2 = cy + fy * cam_h / z  # contact row of an object on a flat road
    b = pd.DataFrame(dict(fy=fy, cy=cy, y2=y2, img_h=500.0))  # tall enough for the 5 m contact row
    np.testing.assert_allclose(gp_z(b, CFG), z, rtol=1e-9)


def test_ground_plane_invalid_at_image_bottom_and_near_horizon():
    b = pd.DataFrame(dict(fy=721.5, cy=172.9, y2=[374.0, 175.0, 300.0], img_h=375.0))
    z = gp_z(b, CFG)
    assert np.isnan(z[0]) and np.isnan(z[1]) and np.isfinite(z[2])


def test_fuse_equal_cues_returns_that_cue_and_missing_cue_drops_out():
    z = np.array([10.0, 20.0, 40.0])
    np.testing.assert_allclose(fuse_log([z, z], [P0, P0]), z)
    np.testing.assert_allclose(fuse_log([z, np.full(3, np.nan)], [P0, P0]), z)


def test_fuse_weights_follow_sigma():
    a, b = np.array([10.0]), np.array([20.0])
    pa, pb = (
        dict(P0, a=0.05),
        dict(P0, a=0.10),
    )  # var ratio 4 : 1 -> weights 0.8 / 0.2 in log space
    expect = np.exp(0.8 * np.log(10) + 0.2 * np.log(20))
    np.testing.assert_allclose(fuse_log([a, b], [pa, pb]), expect)
    huge = dict(P0, a=1e6)  # an (almost) infinitely uncertain cue has no effect
    np.testing.assert_allclose(fuse_log([a, b], [pa, huge]), a, rtol=1e-9)


def test_fit_cue_bias_and_fixed_bias():
    rng = np.random.default_rng(0)
    z_ref = rng.uniform(5, 60, 5000)
    z = z_ref * np.exp(0.1 + rng.normal(0, 0.05, z_ref.size))
    p = fit_cue(z, z_ref, [0, 20, 40, 60], 0.01)
    assert abs(p["bias"] - 0.1) < 0.005 and abs(p["a"] + p["b"] * 30 - 0.05) < 0.01
    assert fit_cue(z, z_ref, [0, 20, 40, 60], 0.01, fix_bias=0.0)["bias"] == 0.0


def test_frame_scale_never_uses_own_detection():
    obj_frame, obj_det = np.array(["a", "a"]), np.array([0, 5])
    det_frame = np.array(["a", "a", "a", "b"])
    det_idx = np.array([0, 1, 2, 0])
    ratio = np.array([100.0, 1.0, 3.0, 50.0])
    s = frame_scale_loo(obj_frame, obj_det, det_frame, det_idx, ratio, 1)
    assert s[0] == 2.0  # median of dets 1, 2 (own det 0 left out)
    assert s[1] == 3.0  # median of 100, 1, 3 (no own detection in the frame)
    changed = ratio.copy()
    changed[0] = -7.0  # changing the object's own ratio must not change its scale
    assert (
        frame_scale_loo(obj_frame, obj_det, det_frame, det_idx, changed, 1)[0] == s[0]
    )
    assert np.isnan(
        frame_scale_loo(obj_frame, obj_det, det_frame, det_idx, ratio, 3)[0]
    )


def test_single_cue_methods_fall_back_to_v2m():
    c = dict(
        v2m=np.array([10.0, 20.0]),
        gp=np.array([np.nan, 18.0]),
        fm=np.array([11.0, np.nan]),
        ss=np.array([np.nan, np.nan]),
    )
    c["gpc"], c["fmc"] = c["gp"], c["fm"]
    P = {k: P0 for k in ("v2m", "gp", "gpc", "fm", "fmc", "ss")}
    m = methods(c, P)
    np.testing.assert_allclose(m["GP"], [10.0, 18.0])
    np.testing.assert_allclose(m["FM"], [11.0, 20.0])
    np.testing.assert_allclose(m["SS"], [10.0, 20.0])
    np.testing.assert_allclose(m["V2-M"], c["v2m"])


def test_roi_stats_percentiles_and_empty_roi():
    depth = np.tile(np.arange(10, dtype=float)[:, None], (1, 20))  # depth = row index
    rois = dict(lower=dict(x_half=0.25, y0=0.5, y1=1.0))
    out = roi_stats(depth, np.array([[0, 0, 20, 10], [30, 0, 40, 10]]), rois, [50])
    assert out[0, 0] == pytest.approx(7.0)  # rows 5..9
    assert np.isnan(out[1, 0])  # box outside the image


def test_camera_offsets_use_only_that_cameras_detections():
    """GP of camera A reads 20 % far, camera B is exact: the label-free offset recovers log(1.2) and 0."""
    fy, cam_h = 721.5, 1.65
    rows = []
    for cam, cy, scale in (("A", 172.9, 1.2), ("B", 180.5, 1.0)):
        for z in (10.0, 15.0, 20.0, 30.0):
            y2 = cy + fy * cam_h / (z * scale)  # GP = f*cam_h/(y2-cy) = z*scale
            h = fy * 1.5 / z  # V2-M with H = 1.5 m gives exactly z
            rows.append(dict(fy=fy, cy=cy, x1=0.0, x2=10.0, y1=y2 - h, y2=y2, img_h=1000.0, cls="Car", fm=z * 2.0))
    det = pd.DataFrame(rows)
    off = camera_offsets(det, dict(Car=1.5), "fm", dict(CFG, v6=dict(CFG["v6"], min_det_box_h_px=0)))
    a, b = (off[k] for k in sorted(off))
    assert a["gp"]["offset"] == pytest.approx(np.log(1.2)) and b["gp"]["offset"] == pytest.approx(0.0, abs=1e-12)
    assert a["fm"]["offset"] == pytest.approx(np.log(2.0))
