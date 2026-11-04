import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_p = Path(__file__).resolve().parents[2] / "scripts" / "lane" / "clrnet_variants.py"
_spec = importlib.util.spec_from_file_location("clrnet_variants", _p)
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

IMG_W, IMG_H, R = 800, 320, 72
DY = IMG_H / (R - 1) * 2


def _line_iou(pred, target, img_w, length=15):
    # CLRNet line_iou (aligned), reference
    ovr = torch.min(pred + length, target + length) - torch.max(pred - length, target - length)
    union = torch.max(pred + length, target + length) - torch.min(pred - length, target - length)
    inv = (target < 0) | (target >= img_w)
    ovr[inv] = 0
    union[inv] = 0
    return ovr.sum(-1) / (union.sum(-1) + 1e-9)


def test_identical_lanes_iou_one():
    x = torch.linspace(100, 600, R)[None]
    assert torch.allclose(cv.lane_iou(x, x.clone(), IMG_W), torch.ones(1), atol=1e-6)


def test_vertical_lane_equals_line_iou():
    t = torch.full((1, R), 400.0)
    p = t + 7.0
    assert torch.allclose(cv.lane_iou(p, t, IMG_W), _line_iou(p, t, IMG_W), atol=1e-6)


def test_tilted_lane_width_scales_with_secant():
    slope = 5.0  # px per row
    x = (200 + slope * torch.arange(R, dtype=torch.float32))[None]
    w = cv._widths(x, IMG_H, 15, detach=True)
    dx = 2 * slope
    assert torch.allclose(w[0, 1:-1], torch.full((R - 2,), 15 * math.sqrt(dx * dx + DY * DY) / DY), atol=1e-4)
    # same horizontal offset hurts a tilted lane less than with the fixed-width LineIoU
    t = x.clone()
    p = t + 20.0
    assert cv.lane_iou(p, t, 1e9) > _line_iou(p, t, 1e9)


def test_pairwise_shape_and_invalid_rows():
    p = torch.rand(5, R) * 700
    t = torch.rand(3, R) * 700
    t[0, :10] = -1e5
    iou = cv.lane_iou(p, t, IMG_W, aligned=False)
    assert iou.shape == (5, 3)
    assert torch.isfinite(iou).all()


def test_rfs_repeat_factor():
    assert cv.rfs_repeat(10.0, 5.92) == 2
    assert cv.rfs_repeat(1.0, 5.92) == 1
