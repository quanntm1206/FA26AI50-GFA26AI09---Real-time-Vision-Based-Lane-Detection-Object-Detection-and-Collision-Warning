"""Run: python -m pytest tests/test_residual_svr.py  (needs sklearn: use the venv_paper python; skipped elsewhere)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("sklearn")
from dtt.audit import assert_no_test_day
from dtt.config import load_config
from dtt.residual_svr import FEATURES, ResidualSVR, export_numpy, n_features, predict_numpy, select_candidate

CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Cyclist", "Tram"]
G = {"Car": (1.5, 0.3), "Pedestrian": (1.7, 0.0)}


def synthetic_boxes(n=600, seed=0):
    """Boxes of two classes at known distances; the box height follows Z = f*H/h * (1 + residual(w/h))."""
    rng = np.random.RandomState(seed)
    cls = rng.choice(["Car", "Pedestrian"], n)
    z = rng.uniform(5, 60, n)
    fx = fy = 700.0
    ratio = np.where(cls == "Car", rng.uniform(0.8, 2.5, n), rng.uniform(0.3, 0.5, n))                 # w/h
    H = np.where(cls == "Car", 1.5, 1.7)
    resid = 0.15 * np.tanh(2 * (ratio - 1.0))                                                          # known residual of the anchor
    z_g = z / np.exp(resid)                                                                           # anchor error is a function of w/h
    h = fy * H / (z_g - np.where(cls == "Car", 0.3, 0.0))
    w = ratio * h
    b = pd.DataFrame(dict(x1=600 - w / 2, x2=600 + w / 2, y1=200.0, y2=200.0 + h, fx=fx, fy=fy, cx=620.0, cy=180.0, img_w=1242.0, img_h=375.0, cls=cls))
    return b, z


def abs_rel(p, z):
    return float(np.mean(np.abs(p - z) / z))


def test_all_feature_sets_run_without_nan():
    b, z = synthetic_boxes()
    for name in FEATURES:
        m = ResidualSVR(name, G, CLASSES, C=10, epsilon=1.0 if name[0] == "P" else 0.05).fit(b, z)
        p = m.predict(b)
        assert np.isfinite(p).all() and (p > 0).all()
        assert m._xa(b)[0].shape[1] == n_features(name, len(CLASSES))


def test_s1_reduces_error_of_the_anchor():
    b, z = synthetic_boxes()
    tr, te = b.iloc[:400], b.iloc[400:]
    m = ResidualSVR("S1", G, CLASSES, C=10, epsilon=0.01).fit(tr, z[:400])
    anchor = m._xa(te)[1]
    assert abs_rel(m.predict(te), z[400:]) < 0.5 * abs_rel(anchor, z[400:])


def test_numpy_parity_with_sklearn():
    b, z = synthetic_boxes()
    for name in ["P0", "S3"]:
        m = ResidualSVR(name, G, CLASSES, C=10, epsilon=0.05 if name[0] == "S" else 1.0).fit(b, z)
        assert np.max(np.abs(m.predict(b) - m.predict_numpy(b, export_numpy(m)))) < 1e-6
        X = m._xa(b)[0]
        assert np.max(np.abs(m.svr.predict((X - m.mean) / m.scale) - predict_numpy(export_numpy(m), X))) < 1e-6


def test_assert_no_test_day():
    cfg = load_config()
    assert_no_test_day(pd.DataFrame(dict(split=["train", "val"], day=["D1", "D2"])), cfg)
    with pytest.raises(AssertionError):
        assert_no_test_day(pd.DataFrame(dict(split=["train", "test"], day=["D1", "D3"])), cfg)
    with pytest.raises(AssertionError):
        assert_no_test_day(pd.DataFrame(dict(split=["train"], day=["D3"])), cfg)


def test_select_candidate_rule():
    nf = {"P0": 6, "P1": 4, "S1": 3, "S2": 9, "S3": 11}
    assert select_candidate({"P0": 0.080, "P1": 0.0803, "S1": 0.0900, "S2": 0.0850, "S3": 0.0900}, nf, 0.0005) == "P1"   # P1 within margin, fewer features
    assert select_candidate({"P0": 0.080, "P1": 0.0900, "S1": 0.0900, "S2": 0.0850, "S3": 0.0900}, nf, 0.0005) == "P0"
