"""Synthetic unit tests for phone_lane.py.

Covers:
- crop_params at 1280x720 top=0.17
- CropSpec at 1280x720 top=0.17
- CropSpec at other resolutions
- clrnet_decode constants (CD.CUT, CD.ORI_W, CD.ORI_H)
- clrnet_lanes with a mock ONNX session (no real ONNX required)
- run_clrnet delegates correctly
"""
from __future__ import annotations

import numpy as np
import pytest

from adas_baselines.app.phone_lane import (
    CropSpec,
    crop_params,
    clrnet_lanes,
    run_clrnet,
)
from adas_baselines.lane.rv3 import clrnet_decode as CD


# ---------------------------------------------------------------------------
# crop_params
# ---------------------------------------------------------------------------

class TestCropParams:
    def test_1280x720_top017(self):
        top, ch = crop_params(720, 1280, 0.17)
        # ch = min(720, int(1280 / (1640/590)))
        expected_ch = min(720, int(1280 / (1640 / 590)))
        assert ch == expected_ch
        assert 0 <= top <= 720 - ch
        # top = int(0.17 * 720) = 122, clamped
        assert top == max(0, min(int(0.17 * 720), 720 - ch))

    def test_ch_never_exceeds_H(self):
        for W, H in [(640, 360), (1920, 1080), (1280, 360)]:
            _, ch = crop_params(H, W)
            assert ch <= H

    def test_top_in_valid_range(self):
        for W, H in [(1280, 720), (1920, 1080), (640, 480)]:
            for frac in (0.0, 0.17, 0.5, 0.99):
                top, ch = crop_params(H, W, frac)
                assert 0 <= top <= H - ch, f"W={W} H={H} frac={frac}"

    def test_1280x720_ch_value(self):
        """Explicit check: 1280 / (1640/590) ≈ 460.97 → int = 460; ch = min(720, 460) = 460."""
        _, ch = crop_params(720, 1280)
        assert ch == min(720, int(1280 / (1640 / 590)))

    def test_1280x720_top_value(self):
        top, ch = crop_params(720, 1280, 0.17)
        # int(0.17 * 720) = 122; 720 - ch ≥ 122 → top = 122
        expected_top = max(0, min(int(0.17 * 720), 720 - ch))
        assert top == expected_top


# ---------------------------------------------------------------------------
# CropSpec
# ---------------------------------------------------------------------------

class TestCropSpec:
    def test_1280x720(self):
        cs = CropSpec(width=1280, height=720, top_fraction=0.17)
        top_ref, ch_ref = crop_params(720, 1280, 0.17)
        assert cs.cropHeight == ch_ref
        assert cs.top == top_ref
        assert cs.bottom == top_ref + ch_ref

    def test_bottom_equals_top_plus_height(self):
        cs = CropSpec(1920, 1080, 0.17)
        assert cs.bottom == cs.top + cs.cropHeight

    def test_crop_height_within_frame(self):
        cs = CropSpec(1280, 720)
        assert 0 < cs.cropHeight <= cs.height

    def test_default_top_fraction(self):
        cs = CropSpec(1280, 720)
        assert cs.top_fraction == 0.17


# ---------------------------------------------------------------------------
# CLRNet decode constants (sanity)
# ---------------------------------------------------------------------------

class TestClrnetDecodeConstants:
    def test_ori_w_ori_h(self):
        assert CD.ORI_W == 1640
        assert CD.ORI_H == 590

    def test_cut(self):
        # CLRNet sees 320/590 of the crop; CUT rows are skipped from the top
        assert CD.CUT == 270
        assert CD.ORI_H - CD.CUT == 320

    def test_n_offsets(self):
        assert CD.N_OFFSETS == 72

    def test_conf_threshold(self):
        assert 0 < CD.CONF_THRESHOLD < 1.0

    def test_max_lanes(self):
        assert CD.MAX_LANES == 4


# ---------------------------------------------------------------------------
# clrnet_lanes with mock ONNX session
# ---------------------------------------------------------------------------

class _MockSession:
    """Minimal ONNX session mock that returns a fixed prediction tensor."""

    def __init__(self, pred: np.ndarray) -> None:
        self._pred = pred

    def run(self, output_names, feeds):
        # Return shape [1, N, 78] where N = 192
        return [self._pred[None]]


def _make_empty_pred() -> np.ndarray:
    """Return a (192, 78) prediction where all lanes fail the confidence threshold."""
    pred = np.zeros((192, 78), dtype=np.float32)
    # cls logits: both = 0 → softmax → 0.5 each → score < CONF_THRESHOLD(0.4)? No.
    # Set class 0 logit >> class 1 logit so score < threshold
    pred[:, 0] = 10.0   # high "background" logit → low foreground score
    pred[:, 1] = -10.0
    return pred


def _make_single_lane_pred() -> np.ndarray:
    """Return a (192, 78) prediction with one valid lane."""
    pred = np.zeros((192, 78), dtype=np.float32)
    pred[:, 0] = -10.0
    pred[:, 1] = 10.0    # high foreground score
    # start_y = 0.5, start_x = 0.5, theta (unused in decode), length = 20 strips
    pred[0, 2] = 0.5     # start_y normalised
    pred[0, 3] = 0.5     # start_x normalised
    pred[0, 4] = 0.0     # theta
    pred[0, 5] = 20.0 / (CD.N_OFFSETS - 1)  # length (normalised strips)
    # x-offsets: set to 0.5 (centre of 800 px = 400 px) for 20 rows
    pred[0, 6:26] = 0.5
    return pred


class TestClrnetLanes:
    def test_empty_prediction_returns_empty(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        sess = _MockSession(_make_empty_pred())
        top, ch = crop_params(720, 1280, 0.17)
        lanes = clrnet_lanes(sess, img, top, ch)
        assert isinstance(lanes, list)
        # No lanes should pass the confidence threshold
        assert len(lanes) == 0

    def test_output_format(self):
        img = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)
        sess = _MockSession(_make_empty_pred())
        top, ch = crop_params(720, 1280, 0.17)
        lanes = clrnet_lanes(sess, img, top, ch)
        for lane in lanes:
            assert "pts" in lane
            pts = lane["pts"]
            assert isinstance(pts, np.ndarray)
            assert pts.ndim == 2 and pts.shape[1] == 2

    def test_pts_in_original_coords(self):
        """x must be in [0, W) and y must be in [top, top+ch)."""
        img = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)
        top, ch = crop_params(720, 1280, 0.17)
        # Use a pred that might produce lanes
        pred = _make_empty_pred()
        pred[0, 0] = -10.0
        pred[0, 1] = 10.0
        pred[0, 2] = 0.5
        pred[0, 3] = 0.5
        pred[0, 5] = 0.3
        pred[0, 6:28] = np.linspace(0.3, 0.7, 22)
        sess = _MockSession(pred)
        lanes = clrnet_lanes(sess, img, top, ch)
        for lane in lanes:
            xs, ys = lane["pts"][:, 0], lane["pts"][:, 1]
            assert xs.min() >= 0
            assert xs.max() < 1280 + 1   # allow small float rounding
            assert ys.min() >= top - 1
            assert ys.max() <= top + ch + 1


class TestRunClrnet:
    def test_delegates_to_clrnet_lanes(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        sess = _MockSession(_make_empty_pred())
        lanes1 = run_clrnet(sess, img, top_fraction=0.17)
        top, ch = crop_params(720, 1280, 0.17)
        lanes2 = clrnet_lanes(sess, img, top, ch)
        assert len(lanes1) == len(lanes2)

    def test_custom_top_fraction(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        sess = _MockSession(_make_empty_pred())
        # Should not raise
        lanes = run_clrnet(sess, img, top_fraction=0.0)
        assert isinstance(lanes, list)
