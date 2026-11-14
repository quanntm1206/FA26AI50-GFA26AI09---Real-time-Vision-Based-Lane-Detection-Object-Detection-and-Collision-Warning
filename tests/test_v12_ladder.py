"""v12 ladder: input / output schema of dtt.v12.ladder on a synthetic flat-road scene (known depth)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from dtt.config import load_config
from dtt.v12 import ladder as LD
from dtt.v12 import truncation as TR

FX = FY = 720.0
CX, CY, W, H = 620.0, 175.0, 1242, 375
CAM_H = 1.65


def scene(n, seed=0, car_h=1.55, car_w=1.8):
    """Cars on a flat road at depth Z in [6, 45] m: box height f*H/Z, bottom row cy + f*cam_h/Z."""
    rng = np.random.RandomState(seed)
    z = rng.uniform(6, 45, n)
    h, w = FY * car_h / z, FX * car_w / z
    x = rng.uniform(-3, 3, n)
    xc = CX + FX * x / z
    y2 = CY + FY * CAM_H / z
    d = pd.DataFrame(
        dict(
            x1=xc - w / 2,
            y1=y2 - h,
            x2=xc + w / 2,
            y2=y2,
            cls="Car",
            fx=FX,
            fy=FY,
            cx=CX,
            cy=CY,
            img_w=W,
            img_h=H,
        )
    )
    d["frame"] = [f"{i:06d}" for i in range(n)]
    return d, z


def fit(seed=0):
    cfg = load_config()
    d, z = scene(400, seed)
    pop = d.assign(type="Car", box_h=d.y2 - d.y1, box_w=d.x2 - d.x1, z_near=z)
    yb = d.assign(z_ref=z, horizon_row=np.nan)
    det = pd.concat(
        [d.assign(horizon_row=np.nan)] * 2, ignore_index=True
    )  # 800 unlabeled detections of the camera
    P = LD.fit_params(
        pop,
        yb,
        det,
        cfg,
        d3=dict(bias_correct=False),
        d4=dict(margin_px=3.0, infl_h=3.0, use_width=False, infl_w=3.0, recal=False),
        frames=None,
    )
    return cfg, P


def test_schema_and_exact_rungs():
    cfg, P = fit()
    b, z = scene(50, seed=5)
    b["horizon_row"] = CY  # a perfect lane horizon
    out = LD.depth_rungs(b, P)
    assert list(out) == ["D0", "D1", "D2", "D3", "D4"]
    for r, (zz, ss) in out.items():
        assert zz.shape == (50,) and ss.shape == (50,)
        assert np.isfinite(zz).all() and (zz > 0).all()
    # D0: textbook triangle similarity with the config height (Car 1.5 m)
    assert np.allclose(out["D0"][0], FY * cfg["prior_fixed_h"]["Car"] / (b.y2 - b.y1))
    # D1 uses the fitted near-face height (synthetic scene: 1.55 m); D2-D4 fuse with the ground cue and stay close to the truth
    assert np.allclose(out["D1"][0], z, rtol=0.01)
    for r in ("D2", "D3", "D4"):
        assert np.median(np.abs(out[r][0] / z - 1)) < 0.02
        assert np.isfinite(out[r][1]).all()  # sigma_log available for D5


def test_d3_without_lane_horizon_equals_d2_and_uses_lane_horizon_otherwise():
    cfg, P = fit()
    b, z = scene(30, seed=6)
    b["horizon_row"] = np.nan
    o = LD.depth_rungs(b, P)
    assert np.allclose(o["D2"][0], o["D3"][0])  # no lane horizon -> fallback to cy (D2)
    b["horizon_row"] = (
        CY + 12.0
    )  # horizon 12 px lower: ground-plane distances grow, fused depth moves
    o2 = LD.depth_rungs(b, P, ("D2", "D3"))
    assert not np.allclose(o2["D2"][0], o2["D3"][0])


def test_d4_top_contact_drops_inflates_height_cue():
    cfg, P = fit()
    b, z = scene(1, seed=3)
    b["horizon_row"] = CY
    top_cut = b.copy()
    top_cut["y1"] = (
        0.0  # box cut by the top border: its height is too small, Z_height too large
    )
    o_clean = LD.depth_rungs(b, P, ("D3", "D4"))
    o_cut = LD.depth_rungs(top_cut, P, ("D3", "D4"))
    err = lambda r: abs(o_cut[r][0][0] / z[0] - 1)  # noqa: E731
    assert (
        err("D4") <= err("D3") + 1e-9
    )  # inflated height cue: the ground cue dominates
    assert (
        o_cut["D4"][1][0] >= o_clean["D4"][1][0]
    )  # and the reported sigma does not shrink
    # bottom contact: ground cue invalid, depth still returned (height cue only)
    bot = b.copy()
    bot["y2"] = float(H)
    o_b = LD.depth_rungs(bot, P, ("D4",))
    assert np.isfinite(o_b["D4"][0]).all()


def test_self_calibrate_returns_copy_with_camera_offset():
    cfg, P = fit()
    b, z = scene(300, seed=7)
    b["horizon_row"] = np.nan
    b["fy"] = 800.0  # a new camera (different focal length -> different camera key)
    Q = LD.self_calibrate(P, b, min_dets=100)
    key = str(LD.camera_key(b.fy.iloc[:1], b.cy.iloc[:1])[0])
    assert key in Q["modes"]["D2"]["offsets"] and key not in P["modes"]["D2"]["offsets"]


def test_track_depth_d5_smooths_noisy_depth():
    cfg = load_config()
    kf = dict(cfg["v8"]["kf"])
    kf.update(sigma_e=1.0, sigma_a=6.0)
    rng = np.random.RandomState(0)
    trk = LD.TrackDepth(kf, kappa=1.0, floor=0.03)
    z_true = np.linspace(30, 24, 40)
    err_raw, err_f = [], []
    for i, zt in enumerate(z_true):
        h = FY * 1.55 / zt
        z_meas = zt * np.exp(rng.normal(0, 0.12))
        o = trk.step(i * 0.1, h * 1.2, h, zt, z_meas, 0.12)
        if i >= 10:
            err_raw.append(abs(z_meas / zt - 1))
            err_f.append(abs(o["z"] / zt - 1))
    assert np.mean(err_f) < np.mean(err_raw)
