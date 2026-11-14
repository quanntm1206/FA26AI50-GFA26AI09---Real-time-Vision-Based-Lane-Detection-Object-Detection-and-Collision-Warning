"""v12 T3: KLT scale on a synthetic zoomed image pair (known scale), robust estimator with outliers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
import numpy as np

from dtt.v12 import klt_scale as KS


def textured(h=400, w=600, seed=0):
    rng = np.random.RandomState(seed)
    img = (rng.rand(h // 4, w // 4) * 255).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (3, 3), 0)


def zoom(img, s, center):
    M = cv2.getRotationMatrix2D(center, 0.0, s)  # pure scale about `center`
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC)


def test_klt_scale_recovers_zoom():
    g0 = textured()
    box = (200.0, 120.0, 400.0, 300.0)
    for s in (1.03, 1.08, 0.95):
        g1 = zoom(g0, s, (300.0, 210.0))
        o = KS.klt_scale(g0, g1, box)
        assert o["ok"], o
        assert abs(np.exp(o["logs"]) - s) < 0.004, (s, np.exp(o["logs"]))
        assert abs(KS.logtau_of(o) + np.log(s)) < 0.004  # logtau = ln(Z_t/Z_{t-k}) = -ln(scale)
        assert o["n_inl"] >= KS.DEFAULT["min_pts"] and o["sd"] < 0.01


def test_robust_log_scale_rejects_outliers():
    rng = np.random.RandomState(1)
    p0 = rng.rand(40, 2) * 100
    c = p0.mean(0)
    p1 = c + 1.05 * (p0 - c)
    p1[:6] += rng.rand(6, 2) * 40 - 20  # 15 % wrong tracks
    o = KS.robust_log_scale(p0, p1)
    assert o["ok"] and abs(np.exp(o["logs"]) - 1.05) < 0.01


def test_too_few_points_not_ok():
    g = textured()
    o = KS.klt_scale(g, g, (10.0, 10.0, 20.0, 20.0))  # box below min_box_px
    assert not o["ok"]
    assert not KS.robust_log_scale(np.zeros((3, 2)), np.zeros((3, 2)))["ok"]
