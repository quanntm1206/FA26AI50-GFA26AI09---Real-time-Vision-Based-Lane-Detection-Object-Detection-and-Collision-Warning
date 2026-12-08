"""v12 L2: camera augmentation (focal / pitch / camera height) and the horizon-normalised geometry vector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from dtt.v12 import l2 as L2
from test_v12_ladder import CX, CY, H, W, fit, scene


def arrays(n=40, seed=2, horizon=CY, far_only=False):
    b, z = scene(n, seed)
    a = {
        k: np.array(b[k], dtype=float)
        for k in ("x1", "y1", "x2", "y2", "fx", "fy", "cx", "cy", "img_w", "img_h")
    }
    a["horizon_row"] = np.full(n, horizon)
    a["cls"] = b["cls"].to_numpy()
    if far_only:  # keep boxes whose bottom row stays well inside the image after a shift (no clipping)
        m = a["y2"] < 250
        a = {k: v[m] for k, v in a.items()}
        z = z[m]
    return a, z


def ident(n):
    return dict(s=np.ones(n), pitch=np.zeros(n), c=np.ones(n))


def test_identity_augmentation_changes_nothing():
    a, _ = arrays()
    o = L2.apply_aug(a, ident(40))
    for k in L2.KEYS:
        assert np.allclose(o[k], a[k], equal_nan=True)


def test_focal_zoom_keeps_normalised_geometry_and_base_depth():
    cfg, P = fit()
    a, z = arrays(30)
    inside = (a["x1"] > 200) & (
        a["x2"] < 1000
    )  # boxes that stay inside the image after a x1.15 zoom about the principal point
    a = {k: v[inside] for k, v in a.items()}
    n = len(a["x1"])
    ag = ident(n)
    ag["s"] = np.full(n, 1.15)
    o = L2.apply_aug(a, ag)
    assert np.allclose(o["fx"], a["fx"] * 1.15) and np.allclose(
        o["x2"] - o["x1"], 1.15 * (a["x2"] - a["x1"])
    )
    g0, z0 = L2.geom_v12(a, P, "D4")
    g1, z1 = L2.geom_v12(o, P, "D4")
    ok = (o["y1"] > 0) & (
        o["y2"] < H
    )  # (rows clipped by the image keep a different geometry)
    assert ok.sum() > 3
    assert np.allclose(
        g0[ok][:, :5], g1[ok][:, :5], atol=1e-6
    )  # log(h/fy), log(w/fx), (xc-cx)/fx, (y-hor)/fy are focal invariant
    assert np.allclose(z0[ok], z1[ok], rtol=1e-6)  # so is the base depth


def test_camera_height_scales_ground_cue_not_gt():
    cfg, P = fit()
    a, z = arrays(60, far_only=True)
    n = len(a["x1"])
    ag = ident(n)
    ag["c"] = np.full(n, 1.25)
    o = L2.apply_aug(a, ag)
    assert np.allclose(
        (o["y2"] - o["y1"]), (a["y2"] - a["y1"])
    )  # box height unchanged, box moved down
    assert (o["y2"] > a["y2"]).all()
    g0, _ = L2.geom_v12(a, P, "D3")
    g1, _ = L2.geom_v12(o, P, "D3")
    ratio_feature = slice(
        L2.GEOM2_DIM - 3, L2.GEOM2_DIM - 2
    )  # log(Z_ground / Z_height) drops by ~log(1.25)
    assert (g1[:, ratio_feature] - g0[:, ratio_feature]).mean() < -0.15


def test_pitch_shifts_all_rows_and_collapsed_boxes_are_reverted():
    a, _ = arrays(40, far_only=True)
    n = len(a["x1"])
    ag = ident(n)
    ag["pitch"] = np.full(n, 0.02)
    o = L2.apply_aug(a, ag)
    assert np.allclose(o["y1"] - a["y1"], 0.02 * a["fy"])
    # a zoom that collapses a tiny box (clipped away) is reverted
    a2, _ = arrays(2)
    a2["x1"][:] = np.array([1220.0, 100.0])
    a2["x2"][:] = np.array([1230.0, 300.0])
    ag = ident(2)
    ag["s"] = np.array([1.5, 1.0])
    o = L2.apply_aug(a2, ag)
    assert (o["x2"] - o["x1"] >= L2.MIN_BOX_PX).all()


def test_geometry_dim_and_flags():
    cfg, P = fit()
    a, _ = arrays(5)
    g, z = L2.geom_v12(a, P, "D2")
    assert (
        g.shape == (5, L2.GEOM2_DIM)
        and g.dtype == np.float32
        and np.isfinite(g).all()
        and (z > 0).all()
    )
    a["x2"][0] = float(W)  # touches the right border
    g2, _ = L2.geom_v12(a, P, "D2")
    assert g2[0, 7] == 1.0 and g[0, 7] == 0.0


def test_sample_aug_ranges():
    rng = np.random.RandomState(0)
    ag = L2.sample_aug(5000, rng, L2.AUG["aug"])
    cfg = L2.AUG["aug"]
    assert (
        ag["s"].min() >= cfg["focal"][0] - 1e-9
        and ag["s"].max() <= cfg["focal"][1] + 1e-9
    )
    assert (
        abs(ag["pitch"]).max() <= cfg["pitch"]
        and ag["c"].min() >= cfg["camh"][0] - 1e-9
    )
    assert abs((ag["s"] == 1.0).mean() - (1 - cfg["p"])) < 0.03
