"""Synthetic decode parity with Android YoloDecode.kt logic."""

from __future__ import annotations

import numpy as np

from adas_baselines.app.phone_yolo import (
    DetBox,
    box_iou,
    decode_and_nms,
    letterbox_meta,
    letterbox_nchw,
    nms_per_class,
)


def test_letterbox_meta_matches_kotlin_integers():
    # src 200x100, input 320
    # scale = min(320/200, 320/100) = 1.6
    # newW = int(200*1.6)=320, newH=int(100*1.6)=160
    # padX=0, padY=(320-160)/2=80
    meta = letterbox_meta(200, 100, 320)
    assert meta.scale == 1.6
    assert meta.pad_x == 0.0
    assert meta.pad_y == 80.0
    assert meta.src_w == 200 and meta.src_h == 100


def test_letterbox_meta_odd_pad_float():
    # 321 input, 200x200 -> scale=321/200=1.605, new=321, pad=0
    meta = letterbox_meta(100, 50, 101)
    # scale = min(101/100, 101/50) = 1.01
    assert abs(meta.scale - 1.01) < 1e-6
    new_w = int(100 * meta.scale)  # 101
    new_h = int(50 * meta.scale)  # 50
    assert abs(meta.pad_x - (101 - new_w) / 2.0) < 1e-6
    assert abs(meta.pad_y - (101 - new_h) / 2.0) < 1e-6


def test_decode_single_box_maps_like_kotlin():
    """Hand-computed expected values from YoloDecode.decodeAndNms."""
    meta = letterbox_meta(200, 100, 320)
    # scale=1.6, padX=0, padY=80
    num_classes = 2
    num_anchors = 2
    channels = 4 + num_classes
    out = np.zeros(channels * num_anchors, dtype=np.float32)
    # anchor 0: cx=160, cy=160, w=40, h=40, scores [0.1, 0.9]
    i = 0
    out[0 * num_anchors + i] = 160.0
    out[1 * num_anchors + i] = 160.0
    out[2 * num_anchors + i] = 40.0
    out[3 * num_anchors + i] = 40.0
    out[4 * num_anchors + i] = 0.1
    out[5 * num_anchors + i] = 0.9
    # anchor 1: below conf
    i = 1
    out[0 * num_anchors + i] = 10.0
    out[1 * num_anchors + i] = 10.0
    out[2 * num_anchors + i] = 5.0
    out[3 * num_anchors + i] = 5.0
    out[4 * num_anchors + i] = 0.05
    out[5 * num_anchors + i] = 0.05

    boxes = decode_and_nms(out, num_classes, ["a", "b"], meta, conf_thresh=0.30, iou_thresh=0.50)
    assert len(boxes) == 1
    b = boxes[0]
    # x1 = (160 - 20 - 0) / 1.6 = 87.5
    # y1 = (160 - 20 - 80) / 1.6 = 37.5
    # x2 = (160 + 20 - 0) / 1.6 = 112.5
    # y2 = (160 + 20 - 80) / 1.6 = 62.5
    assert b.class_id == 1
    assert b.class_name == "b"
    assert abs(b.score - 0.9) < 1e-5
    assert abs(b.x1 - 87.5) < 1e-4
    assert abs(b.y1 - 37.5) < 1e-4
    assert abs(b.x2 - 112.5) < 1e-4
    assert abs(b.y2 - 62.5) < 1e-4


def test_nms_per_class_suppresses_overlap():
    a = DetBox(0, 0, 10, 10, 0.9, 0, "a")
    b = DetBox(1, 1, 11, 11, 0.8, 0, "a")  # high IoU with a
    c = DetBox(50, 50, 60, 60, 0.7, 0, "a")
    d = DetBox(0, 0, 10, 10, 0.95, 1, "b")  # other class, kept
    kept = nms_per_class([a, b, c, d], iou_thresh=0.50)
    ids_scores = {(k.class_id, round(k.score, 2)) for k in kept}
    assert (0, 0.9) in ids_scores
    assert (0, 0.7) in ids_scores
    assert (0, 0.8) not in ids_scores
    assert (1, 0.95) in ids_scores
    assert box_iou(a, b) >= 0.50


def test_letterbox_nchw_shape_and_pad():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[10, 20] = (255, 128, 64)
    meta = letterbox_meta(200, 100, 320)
    tensor = letterbox_nchw(img, meta)
    assert tensor.shape == (1, 3, 320, 320)
    # pad fill
    assert abs(float(tensor[0, 0, 0, 0]) - 114 / 255.0) < 1e-5
