"""Unit tests for Metric3D preprocess/postprocess and DenseBoxMedian registration (no network / hub)."""
from __future__ import annotations

import math

import numpy as np
import torch

from geodepth.depth.base import REGISTRY, build_method
from geodepth.perception.metric3d import Metric3D, postprocess, preprocess


def test_preprocess_kitti_like_exact_geometry():
    rgb = np.zeros((375, 1242, 3), np.uint8)
    fx, fy, cx, cy = 707.0493, 707.0493, 604.0814, 180.5066
    chw, pad, scaled, scale = preprocess(rgb, fx, fy, cx, cy, (616, 1064))
    assert math.isclose(scale, min(616 / 375, 1064 / 1242))
    assert chw.shape == (3, 616, 1064)
    assert pad == (147, 148, 0, 0)
    assert all(math.isclose(a, b * scale) for a, b in zip(scaled, (fx, fy, cx, cy)))
    # padded border was PAD_VALUE → normalised to 0 on channel 0 at a pad pixel
    assert chw[0, 0, 0] == 0.0
    assert (123.675 - 123.675) / 58.395 == 0.0


def test_postprocess_constant_canonical_and_clip():
    pad = (147, 148, 0, 0)
    pred = np.full((616, 1064), 10.0, np.float32)
    out = postprocess(pred, pad, (375, 1242), fx_scaled=500.0)
    assert out.shape == (375, 1242)
    assert np.allclose(out, 10.0 * 500.0 / 1000.0)
    huge = np.full((616, 1064), 1e6, np.float32)
    clipped = postprocess(huge, pad, (40, 60), fx_scaled=1000.0)
    assert clipped.max() == 300.0
    assert clipped.dtype == np.float32


class _FakeMetric3D:
    def inference(self, batch):
        return torch.full((1, 1, 616, 1064), 10.0), None, {}


def test_metric3d_call_uses_injected_model(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("torch.hub.load must not be called")

    monkeypatch.setattr(torch.hub, "load", boom)
    m = Metric3D(model=_FakeMetric3D(), device="cpu")
    bgr = np.zeros((375, 1242, 3), np.uint8)
    out = m(bgr, 707.0493, 707.0493, 604.0814, 180.5066)
    assert out.shape == (375, 1242)
    # canonical 10 * (fx*scale)/1000
    scale = min(616 / 375, 1064 / 1242)
    expected = 10.0 * (707.0493 * scale) / 1000.0
    assert np.allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_dense_box_median_resolves_via_build_method(tmp_path):
    assert "dense_box_median" in REGISTRY
    m = build_method({"method": "dense_box_median", "cache_run": str(tmp_path), "core_frac": 0.5})
    assert m.__class__.__name__ == "DenseBoxMedian"
    # legacy name still works
    m2 = build_method({"method": "dav2_box_median", "cache_run": str(tmp_path)})
    assert type(m2) is type(m)
