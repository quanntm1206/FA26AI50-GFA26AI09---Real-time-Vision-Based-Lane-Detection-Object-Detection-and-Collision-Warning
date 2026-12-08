"""v12 D3: vanishing point of two ego-lane polylines (synthetic), gate, temporal tracker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from dtt.v12 import horizon as HZ

W, H = 1242, 375


def lane_through(vp, x_bottom, y_top=200, y_bot=374, n=20, noise=0.0, seed=0):
    """polyline (N,2) [x, y] of a straight line from (x_bottom, y_bot) towards the vanishing point vp = (x, y)."""
    rng = np.random.RandomState(seed)
    ys = np.linspace(y_bot, y_top, n)
    xs = x_bottom + (vp[0] - x_bottom) * (ys - y_bot) / (vp[1] - y_bot)
    return np.column_stack([xs + rng.normal(0, noise, n), ys])


def test_vp_from_two_lines_exact():
    vp = (640.0, 175.0)
    lanes = [lane_through(vp, 300), lane_through(vp, 980)]
    r = HZ.vp_row(lanes, W, H)
    assert r["ok"]
    assert abs(r["y_vp"] - vp[1]) < 1e-6 and abs(r["x_vp"] - vp[0]) < 1e-6


def test_vp_with_noise_and_extra_lane():
    vp = (600.0, 160.0)
    lanes = [lane_through(vp, 250, noise=1.0, seed=1), lane_through(vp, 950, noise=1.0, seed=2), lane_through(vp, 1500, noise=1.0, seed=3)]
    r = HZ.vp_row(lanes, W, H)
    assert r["ok"] and abs(r["y_vp"] - vp[1]) < 6.0  # extra far-right lane is not the ego right lane


def test_gate_missing_side_and_band():
    vp = (640.0, 175.0)
    assert HZ.vp_row([lane_through(vp, 300)], W, H)["reason"] == "missing_side"
    assert HZ.vp_row([], W, H)["reason"] == "no_lanes"
    low = (640.0, 60.0)  # vanishing point far above the sane band
    r = HZ.vp_row([lane_through(low, 300, y_top=150), lane_through(low, 980, y_top=150)], W, H)
    assert not r["ok"] and r["reason"] == "vp_band"


def test_camera_bias_and_tracker():
    assert HZ.camera_bias([180.0, 182.0, np.nan], [175.0, 175.0, 175.0]) == 6.0
    t = HZ.HorizonTracker(window=3, max_age=2)
    out = [t.update(v) for v in [100.0, 110.0, 120.0, None, None, None]]
    assert out[:3] == [100.0, 105.0, 110.0]
    assert out[3] == 110.0 and out[4] == 110.0 and np.isnan(out[5])  # held for max_age frames, then fallback
    assert abs(t.fallback_rate - 1 / 6) < 1e-9
