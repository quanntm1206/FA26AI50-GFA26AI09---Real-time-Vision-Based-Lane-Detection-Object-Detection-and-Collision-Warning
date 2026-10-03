"""Ported from do_marking_v6_20261003/test_marking_v6.py (H1, Lane RV3). Focused tests for marking v6 (C10/C11 veto). Run: python -m pytest -q test_marking_v6.py"""
import numpy as np

from adas_baselines.lane.rv2 import c10
V = c10.V
XS = V.XS
OFFS_W = np.round(np.arange(-0.75, 0.75 + 1e-9, 0.03), 3)
C4 = {"k": 3, "t_min": 6, "rho": 0.5, "double_frac": 0.2, "o_solid": 0.6, "g_solid": 1.6, "g_broken": 0.8}
RNG = np.random.default_rng(1)


def _wide(bg=140.0, noise=3.0):
    return (bg + RNG.normal(0, noise, (len(XS), len(OFFS_W)))).astype(np.float32)


def _paint(g, rows, value=230.0, off=0.0, width=0.12):
    for i, x in enumerate(XS):
        if rows(x):
            g[i, np.abs(OFFS_W - off) <= width / 2 + 1e-9] = value


def test_paint_fraction_solid_near_one():
    g = _wide(); _paint(g, lambda x: True)
    assert c10.paint_fraction(g, 25.0, C4) > 0.95


def test_paint_fraction_sparse_dash_low():
    g = _wide(); _paint(g, lambda x: 15.0 <= x <= 16.2)                # one ~1 m dash in 20 m (Town11 sparse yellow)
    f = c10.paint_fraction(g, 25.0, C4)
    assert f is not None and f < 0.2


def test_paint_fraction_only_counts_observed_rows():
    g = _wide(); _paint(g, lambda x: x <= 12.0)
    assert c10.paint_fraction(g, 12.0, C4) > 0.95
    assert c10.paint_fraction(g, float("nan"), C4) is None


def test_veto_turns_sparse_cnn_solid_into_rule_type():
    g = _wide(); _paint(g, lambda x: (x % 12.0) < 1.2)                 # sparse but periodic -> rule says broken
    f = c10.paint_fraction(g, 25.0, C4)
    r = V.frame_decision_c2(g, np.zeros_like(g, bool), "ok", 25.0, C4, track=True)
    assert f < 0.4 and r["type"] == "broken"
