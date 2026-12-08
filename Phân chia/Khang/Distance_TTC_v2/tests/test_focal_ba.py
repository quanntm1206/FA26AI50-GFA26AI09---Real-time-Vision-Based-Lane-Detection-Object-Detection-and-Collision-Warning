"""Synthetic checks of the self-calibrating bundle adjustment (dtt.focal.ba): random K, a driving path with a turn."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")  # .venv (CUDA) has no scipy
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config  # noqa: E402
from dtt.focal import ba  # noqa: E402

KC = load_config()["v5_focal"]["ba"]
W, H = 1242, 375


def scene(rng, f, cx, cy, turn_deg, n_cams=60, n_pts=2500, noise=0.3, outliers=0.0):
    """Camera drives forward 1 m per keyframe, yaw grows linearly to turn_deg; y axis points down."""
    yaw = np.deg2rad(np.linspace(0, turn_deg, n_cams))
    C = np.cumsum(np.column_stack([np.sin(yaw), np.zeros(n_cams), np.cos(yaw)]), axis=0)
    Rs = []
    for a in yaw:  # world-to-camera = transpose of a yaw rotation about y
        c, s = np.cos(a), np.sin(a)
        Rs.append(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T)
    k = rng.integers(0, n_cams, n_pts)
    fwd = np.column_stack([np.sin(yaw[k]), np.zeros(n_pts), np.cos(yaw[k])])
    side = np.column_stack([np.cos(yaw[k]), np.zeros(n_pts), -np.sin(yaw[k])])
    X = (
        C[k]
        + fwd * rng.uniform(6, 60, (n_pts, 1))
        + side * rng.uniform(-15, 15, (n_pts, 1))
        + np.array([0, 1, 0]) * rng.uniform(-4, 1.6, (n_pts, 1))
    )
    obs = []
    for i, R in enumerate(Rs):
        Xc = (X - C[i]) @ R.T
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = f * Xc[:, 0] / z + cx
            v = f * Xc[:, 1] / z + cy
        vis = (z > 2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uv = np.column_stack([u, v])[vis] + rng.normal(0, noise, (vis.sum(), 2))
        obs.append(np.column_stack([np.full(vis.sum(), i), np.flatnonzero(vis), uv]))
    obs = np.vstack(obs)
    if outliers:
        bad = rng.random(len(obs)) < outliers
        obs[bad, 2] = rng.uniform(0, W, bad.sum())
        obs[bad, 3] = rng.uniform(0, H, bad.sum())
    return obs


def random_k(rng):
    fov = rng.uniform(55, 100)
    f = 0.5 * W / np.tan(np.deg2rad(fov) / 2)
    return f, W / 2 + rng.uniform(-0.05, 0.05) * W, H / 2 + rng.uniform(-0.05, 0.05) * H


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_turning_window_recovers_k(seed):
    rng = np.random.default_rng(seed)
    f, cx, cy = random_k(rng)
    r = ba.calibrate_window(scene(rng, f, cx, cy, turn_deg=25), W, H, KC, 20, 120)
    assert r.status == "ok", r
    assert abs(r.f / f - 1) < 0.01, (r.f, f)
    assert abs(r.cx - cx) < 5 and abs(r.cy - cy) < 5, (r.cx, cx, r.cy, cy)
    assert (
        abs(r.f / f - 1) < 4 * r.sigma_logf + 1e-3
    )  # the reported uncertainty is not wildly optimistic


def test_outliers_are_tolerated():
    rng = np.random.default_rng(5)
    f, cx, cy = random_k(rng)
    r = ba.calibrate_window(
        scene(rng, f, cx, cy, turn_deg=25, outliers=0.1), W, H, KC, 20, 120
    )
    assert r.status == "ok", r
    assert abs(r.f / f - 1) < 0.01, (r.f, f)


def test_straight_driving_is_refused():
    """Pure forward translation: f is not identifiable (Sturm 2001), the window must not return a value."""
    rng = np.random.default_rng(7)
    f, cx, cy = random_k(rng)
    r = ba.calibrate_window(scene(rng, f, cx, cy, turn_deg=0), W, H, KC, 20, 120)
    assert r.status != "ok", r


def test_combine_inflates_disagreeing_windows():
    w = [ba.WindowResult("ok", f, 600, 180, 0.005) for f in (700.0, 760.0)]
    r = ba.combine(w, max_ci_rel=0.05)
    assert r.birge > 1 and r.f_ci95[0] < 700 < 760 < r.f_ci95[1] * 1.05
    one = ba.combine([ba.WindowResult("ok", 720.0, 600, 180, 0.004)], 0.05)
    assert one.status == "ok" and abs(one.f - 720) < 1e-9
