"""v8 body-type helpers: metrics, temperature scaling, crop preprocessing (no model download)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.vtype.data import MEAN, STD  # noqa: E402
from dtt.vtype.model import (
    confusion,
    ece,
    fit_temperature,
    macro_f1,
    preprocess_crops,
    softmax,
)  # noqa: E402


def test_macro_f1_and_confusion():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    f1, per = macro_f1(y, p, 3)
    assert per == [0.5, 0.8, 2 / 3]
    assert abs(f1 - np.mean(per)) < 1e-12
    assert confusion(y, p, 3) == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    n, k = 4000, 5
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += 1.0
    hot = logits * 4  # over-confident
    T = fit_temperature(hot, y)
    assert 2.5 < T < 6
    assert ece(softmax(hot / T), y) < ece(softmax(hot), y)


def test_preprocess_matches_normalisation():
    c = np.full((40, 30, 3), 128, np.uint8)
    x = preprocess_crops([c, c[:10, :10]], 64)
    assert x.shape == (2, 3, 64, 64) and x.dtype == np.float32
    exp = (128 / 255 - np.array(MEAN)) / np.array(STD)
    np.testing.assert_allclose(x[0, :, 5, 5], exp, rtol=1e-5)
