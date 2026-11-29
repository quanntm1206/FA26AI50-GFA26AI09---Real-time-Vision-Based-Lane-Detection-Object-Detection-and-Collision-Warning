"""Ported from dv_bdd_marking_20261003/test_bdd_marking.py (H1, Lane RV3). Focused tests for the BDD100K sampler geometry. Run: python -m pytest -q test_bdd_marking.py"""
import numpy as np

from adas_baselines.lane.rv2 import bdd_marking as B

H, W = 720, 1280


def _line(u_bottom, slope, y0=400, y1=719):
    ys = np.linspace(y0, y1, 30)
    return np.stack([u_bottom + slope * (ys - 719), ys], 1)


def test_dense_cubic_passes_through_endpoints():
    poly = {"vertices": [[0, 0], [10, 0], [20, 10], [30, 30]], "types": "LCCC"}
    d = B.dense(poly)
    assert np.allclose(d[0], [0, 0]) and np.allclose(d[-1], [30, 30])


def test_edge_pair_is_merged_to_centre():
    a = {"pts": _line(400, -1.0), "style": "solid", "type": "single white"}
    b = {"pts": _line(420, -1.02), "style": "solid", "type": "single white"}
    out = B.merge_edges([a, b], H)
    assert len(out) == 1 and abs(out[0]["pts"][-1, 0] - 410) < 3


def test_different_styles_not_merged():
    a = {"pts": _line(400, -1.0), "style": "solid", "type": "single white"}
    b = {"pts": _line(420, -1.0), "style": "dashed", "type": "single white"}
    assert len(B.merge_edges([a, b], H)) == 2


def test_camera_height_from_lane_width():
    # vanishing row 360; lines u = 640 +- k*(y - 360): slopes -k and +k -> h = 3.6 / (2k)
    k = 1.2
    ys = np.linspace(420, 719, 40)
    left = {"pts": np.stack([640 - k * (ys - 360), ys], 1), "style": "solid", "type": "single white"}
    right = {"pts": np.stack([640 + k * (ys - 360), ys], 1), "style": "dashed", "type": "single white"}
    g = B.ego_geometry([left, right], W, H)
    assert g is not None and abs(g["y_vp"] - 360) < 1 and abs(g["h"] - 3.6 / (2 * k)) < 1e-3


def test_strip_rows_and_lateral_scale():
    k = 1.2
    ys = np.linspace(420, 719, 40)
    pts = np.stack([640 - k * (ys - 360), ys], 1)
    gray = np.zeros((H, W), np.uint8); hsv = np.zeros((H, W, 3), np.uint8)
    g, yl, xo, U, V, ok = B.strip(gray, hsv, pts, 360.0, 1.5, 1000.0)
    i = int(np.argmin(np.abs(B.XS - 10.0)))
    assert abs(V[i, 0] - (360 + 1000 * 1.5 / 10.0)) < 1e-6                 # row of X = 10 m
    j0, j1 = int(np.argmin(np.abs(B.OFFS))), int(np.argmin(np.abs(B.OFFS - 0.6)))
    assert abs((U[i, j1] - U[i, j0]) - 0.6 * (V[i, 0] - 360) / 1.5) < 1e-6  # 0.6 m lateral at that depth
    assert xo[0] >= 5.0 and np.isnan(g).sum() < g.size


def test_gt_mapping_excludes_dashed_double():
    assert B.gt_of({"style": "dashed", "type": "double yellow"}) is None
    assert B.gt_of({"style": "solid", "type": "double yellow"}) == {"type": "solid", "multiplicity": "double", "color": "yellow", "raw": "solid double yellow"}
    assert B.gt_of({"style": "dashed", "type": "single white"})["type"] == "broken"
