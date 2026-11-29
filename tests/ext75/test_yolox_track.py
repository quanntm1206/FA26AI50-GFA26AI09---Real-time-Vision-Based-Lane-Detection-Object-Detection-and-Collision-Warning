"""amendment 75 yolox_track decode / nms / letterbox. Synthetic only (no model)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
import yolox_track as yt  # noqa: E402

N = sum((yt.IN_H // s) * (yt.IN_W // s) for s in yt.STRIDES)


def test_decode_one_cell_stride8():
    out = np.zeros((N, 85), np.float32)
    gw = yt.IN_W // 8
    k = 10 * gw + 20                       # grid y 10, x 20 of stride 8
    out[k, :4] = [0.5, 0.5, np.log(4.0), np.log(2.0)]
    out[k, 4] = 0.9
    out[k, 5 + 2] = 0.8                    # class 2 = car
    d = yt.decode(out)
    assert d.shape == (1, 6)
    cx, cy = (0.5 + 20) * 8, (0.5 + 10) * 8
    assert np.allclose(d[0, :4], [cx - 16, cy - 8, cx + 16, cy + 8])
    assert d[0, 5] == 2 and abs(d[0, 4] - 0.8) < 1e-6


def test_decode_thresholds():
    out = np.zeros((N, 85), np.float32)
    out[0, 4], out[0, 5] = 0.39, 0.9       # objectness below 0.4
    out[1, 4], out[1, 5] = 0.9, 0.19       # class score below 0.2
    assert len(yt.decode(out)) == 0


def test_nms_keeps_best_per_class():
    d = np.array([[0, 0, 10, 10, 0.9, 2], [1, 1, 10, 10, 0.8, 2], [1, 1, 10, 10, 0.7, 0]], np.float32)
    k = yt.nms(d)
    assert len(k) == 2 and sorted(np.round(k[:, 4].astype(float), 2).tolist()) == [0.7, 0.9]


def test_letterbox_centres_wide_image():
    img = np.full((375, 1242, 3), 255, np.uint8)
    canvas, s, px, py = yt.letterbox(img)
    assert canvas.shape == (480, 640, 3) and px == 0 and py > 0
    assert abs(s - 640 / 1242) < 1e-9 and canvas[0, 0].sum() == 0 and canvas[240, 320].sum() > 0
