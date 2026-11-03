"""CPU / numpy re-implementation of the official CLRNet-R18 CULane decoder (clr_head.get_lanes + CUDA lane NMS +
predictions_to_pred), for the phone port (LaneMarking 2) and as its golden reference.

Input: ONNX "predictions" [192, 78] = [cls logit 0, cls logit 1, start_y, start_x, theta, length, 72 x-offsets (normalised)].
Output: lanes as (N, 2) arrays of (x, y) in the ORIGINAL CULane-frame pixels (ori_w x ori_h), bottom -> top, at the 72
prior rows (official code then resamples with a cubic spline at an 8-px grid; we keep the anchor points - the parity
test compares at the 8-px rows by linear interpolation, tolerance 1 px).
"""
from __future__ import annotations

import numpy as np

N_OFFSETS = 72
N_STRIPS = N_OFFSETS - 1
IMG_W = 800
CONF_THRESHOLD = 0.4
NMS_THRES = 50.0
MAX_LANES = 4
ORI_W, ORI_H, CUT = 1640, 590, 270
PRIOR_YS = np.linspace(1, 0, N_OFFSETS)


def _iou_close(a: np.ndarray, b: np.ndarray, thr: float) -> bool:
    """CUDA devIoU on NMS rows [c0, c1, start_y, start_x, length_strips, 72 offsets_px] (float32 maths like the kernel)."""
    start_a = int(np.float32(a[2]) * N_STRIPS + np.float32(0.5))
    start_b = int(np.float32(b[2]) * N_STRIPS + np.float32(0.5))
    start = max(start_a, start_b)
    end_a = int(start_a + a[4] - 1 + 0.5 - (1 if (a[4] - 1) < 0 else 0))
    end_b = int(start_b + b[4] - 1 + 0.5 - (1 if (b[4] - 1) < 0 else 0))
    end = min(end_a, end_b, N_OFFSETS - 1)
    if end < start:
        return False
    dist = float(np.abs(a[5 + start:5 + end + 1] - b[5 + start:5 + end + 1]).astype(np.float32).sum(dtype=np.float32))
    return dist < thr * (end - start + 1)


def nms(rows: np.ndarray, scores: np.ndarray, thr: float = NMS_THRES, top_k: int = MAX_LANES) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    keep, removed = [], np.zeros(len(order), bool)
    for ii, i in enumerate(order):
        if removed[ii]:
            continue
        keep.append(int(i))
        if len(keep) == top_k:
            break
        for jj in range(ii + 1, len(order)):
            if not removed[jj] and _iou_close(rows[i], rows[order[jj]], thr):
                removed[jj] = True
    return keep


def decode(pred: np.ndarray, img_w: int = IMG_W) -> list[np.ndarray]:
    """img_w = network input width of the export (800 deployed, 640 for E5 L-a); lane NMS works in its pixels."""
    pred = np.asarray(pred, np.float32)
    logits = pred[:, :2].astype(np.float64)
    e = np.exp(logits - logits.max(1, keepdims=True))
    scores = (e[:, 1] / e.sum(1)).astype(np.float32)
    keep = scores >= CONF_THRESHOLD
    p, s = pred[keep], scores[keep]
    if len(p) == 0:
        return []
    rows = np.concatenate([p[:, :4], p[:, 5:]], 1).copy()
    rows[:, 4] = rows[:, 4] * N_STRIPS
    rows[:, 5:] = rows[:, 5:] * (img_w - 1)
    kept = p[nms(rows, s)].copy()
    kept[:, 5] = np.round(kept[:, 5] * N_STRIPS)
    lanes = []
    for lane in kept:
        xs = lane[6:].astype(np.float64).copy()
        start = min(max(0, int(round(float(lane[2]) * N_STRIPS))), N_STRIPS)
        length = int(round(float(lane[5])))
        end = min(start + length - 1, N_OFFSETS - 1)
        head = xs[:start]
        inr = ((head >= 0.0) & (head <= 1.0))[::-1].cumprod()[::-1].astype(bool)
        xs[end + 1:] = -2
        head[~inr] = -2
        xs[:start] = head
        ok = xs >= 0
        lx, ly = xs[ok][::-1], PRIOR_YS[ok][::-1]
        ly = (ly * (ORI_H - CUT) + CUT) / ORI_H
        if len(lx) <= 1:
            continue
        lanes.append(np.stack([lx * ORI_W, ly * ORI_H], 1))         # official writer: x_norm * ori_w, y_norm * ori_h
    return lanes


def at_rows(lane: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Linear interpolation of x at rows ys (NaN outside the lane's y range)."""
    o = np.argsort(lane[:, 1])
    y, x = lane[o, 1], lane[o, 0]
    out = np.interp(ys, y, x)
    out[(ys < y[0]) | (ys > y[-1])] = np.nan
    return out
