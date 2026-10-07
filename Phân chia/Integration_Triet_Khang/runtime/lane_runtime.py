"""Portable lane runtime: CLRNet-R18 ONNX primary + UFLD-R18 ONNX fallback.

No torch / CLRNet package / compiled CUDA ops at runtime — numpy + onnxruntime only.
Decoder steps cite the official CLRNet sources they mirror.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# CULane / CLRNet frozen hyper-parameters (config.py of clrnet_confirm_seed17).
CLRNET_NUM_POINTS = 72
CLRNET_N_STRIPS = CLRNET_NUM_POINTS - 1  # 71
CLRNET_NET_W = 800
CLRNET_NET_H = 320
CLRNET_ORI_W = 1640
CLRNET_ORI_H = 590
CLRNET_CUT_HEIGHT = 270
CLRNET_CONF_THRESHOLD = 0.4
CLRNET_NMS_THRES = 50
CLRNET_MAX_LANES = 4
CLRNET_NUM_PRIORS = 192
CLRNET_PRED_DIM = 78  # 2 cls + start_y/start_x/theta/length + 72 offsets

UFLD_INPUT_W = 800
UFLD_INPUT_H = 288
UFLD_GRIDING = 200
UFLD_NUM_LANES = 4
# Official CULane row anchors used by UFLD (demo_video.decode_ufld_logits / export _load_ufld).
CULANE_ROW_ANCHORS = (
    121, 131, 141, 151, 161, 171, 181, 191, 201, 211, 221, 231, 241, 251, 261, 271, 281, 291,
)

ONNX_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# ort.preload_dlls() once per process (CUDA/cuDNN DLLs from onnxruntime-gpu extras).
_ORT_DLLS_PRELOADED = False


def _preload_ort_dlls(ort: Any) -> None:
    global _ORT_DLLS_PRELOADED
    if _ORT_DLLS_PRELOADED:
        return
    _ORT_DLLS_PRELOADED = True
    if not hasattr(ort, "preload_dlls"):
        return
    try:
        ort.preload_dlls()
    except Exception as exc:  # noqa: BLE001 — log and continue; session may still work on CPU
        print(f"lane runtime: ort.preload_dlls failed: {exc}", file=sys.stderr)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax_axis1(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _pure_lane_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    overlap: float,
    top_k: int,
) -> tuple[np.ndarray, int]:
    """Numpy port of CLRNet CUDA NMS (clrnet/ops/csrc/nms_kernel.cu via ops/nms.py).

    Same algorithm as scripts/run_lane_model_predictions.py::pure_lane_nms.
    Expects boxes [N,77] after the transforms in CLRHead.get_lanes.
    """
    if boxes.ndim != 2 or boxes.shape[1] != 77 or scores.shape != (boxes.shape[0],):
        raise ValueError("CLRNet NMS expects boxes shaped [N,77] and scores shaped [N]")
    order = np.argsort(-scores, kind="stable")
    suppressed = np.zeros(len(order), dtype=bool)
    keep: list[int] = []
    for order_position, source_index in enumerate(order):
        if suppressed[order_position]:
            continue
        keep.append(int(source_index))
        if len(keep) == top_k:
            break
        current = boxes[source_index]
        start_current = int(current[2] * CLRNET_N_STRIPS + 0.5)
        end_current = min(
            int(start_current + current[4] - 1 + 0.5 - int((current[4] - 1) < 0)),
            CLRNET_N_STRIPS,
        )
        for candidate_position in range(order_position + 1, len(order)):
            if suppressed[candidate_position]:
                continue
            candidate_index = int(order[candidate_position])
            candidate = boxes[candidate_index]
            start_candidate = int(candidate[2] * CLRNET_N_STRIPS + 0.5)
            end_candidate = min(
                int(start_candidate + candidate[4] - 1 + 0.5 - int((candidate[4] - 1) < 0)),
                CLRNET_N_STRIPS,
            )
            start = max(start_current, start_candidate)
            end = min(end_current, end_candidate)
            if end < start:
                continue
            distance = np.abs(
                current[5 + start : 5 + end + 1] - candidate[5 + start : 5 + end + 1]
            ).sum()
            if distance < overlap * (end - start + 1):
                suppressed[candidate_position] = True
    padded = np.zeros(len(order), dtype=np.int64)
    padded[: len(keep)] = keep
    return padded, len(keep)


def _fitpack_interpolating_knots(x: np.ndarray, k: int) -> np.ndarray:
    """Knot vector FITPACK uses for an interpolating spline of degree k with s=0."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    t = np.empty(n + k + 1, dtype=np.float64)
    t[: k + 1] = x[0]
    t[n:] = x[-1]
    n_interior = n - k - 1
    if n_interior > 0:
        if k % 2 == 1:
            start = (k + 1) // 2
            t[k + 1 : n] = x[start : start + n_interior]
        else:
            start = k // 2
            for i in range(n_interior):
                t[k + 1 + i] = 0.5 * (x[start + i] + x[start + i + 1])
    return t


def _bspline_find_span(x: float, t: np.ndarray, k: int, n_coef: int) -> int:
    if x >= t[n_coef]:
        return n_coef - 1
    if x <= t[k]:
        return k
    low, high = k, n_coef
    while high - low > 1:
        mid = (low + high) // 2
        if x < t[mid]:
            high = mid
        else:
            low = mid
    return low


def _bspline_basis_funs(span: int, x: float, k: int, t: np.ndarray) -> np.ndarray:
    """Piegl/Tiller A2.2: non-zero basis values N_{span-k .. span, k}(x)."""
    N = np.zeros(k + 1, dtype=np.float64)
    left = np.zeros(k + 1, dtype=np.float64)
    right = np.zeros(k + 1, dtype=np.float64)
    N[0] = 1.0
    for j in range(1, k + 1):
        left[j] = x - t[span + 1 - j]
        right[j] = t[span + j] - x
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if denom == 0.0 else N[r] / denom
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


def _bspline_collocation_matrix(x: np.ndarray, t: np.ndarray, k: int) -> np.ndarray:
    n = len(x)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        span = _bspline_find_span(float(x[i]), t, k, n)
        N = _bspline_basis_funs(span, float(x[i]), k, t)
        for j in range(k + 1):
            A[i, span - k + j] = N[j]
    return A


def _bspline_deboor(c: np.ndarray, t: np.ndarray, k: int, x: float) -> float:
    n = len(c)
    span = _bspline_find_span(x, t, k, n)
    d = np.array([c[span - k + j] for j in range(k + 1)], dtype=np.float64)
    for r in range(1, k + 1):
        for j in range(k, r - 1, -1):
            i = span - k + j
            den = t[i + k + 1 - r] - t[i]
            alpha = 0.0 if den == 0.0 else (x - t[i]) / den
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
    return float(d[k])


def _interpolate_lane_xs(ys: np.ndarray, xs: np.ndarray, query_ys: np.ndarray) -> np.ndarray:
    """Match scipy InterpolatedUnivariateSpline(ys, xs, k=min(3, n-1)) (FITPACK, s=0).

    Degree k = min(3, n-1): not-a-knot cubic (k=3), interpolating quadratic B-spline (k=2),
    or linear (k=1). Extrapolation uses the end polynomial pieces.
    """
    ys = np.asarray(ys, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    query_ys = np.asarray(query_ys, dtype=np.float64)
    order = np.argsort(ys)
    ys, xs = ys[order], xs[order]
    keep = np.ones(len(ys), dtype=bool)
    if len(ys) > 1:
        keep[1:] = np.diff(ys) > 1e-12
    ys, xs = ys[keep], xs[keep]
    n = len(ys)
    k = min(3, n - 1)
    if k <= 0:
        return np.full_like(query_ys, xs[0] if n else np.nan)
    t = _fitpack_interpolating_knots(ys, k)
    A = _bspline_collocation_matrix(ys, t, k)
    c = np.linalg.solve(A, xs)
    return np.array([_bspline_deboor(c, t, k, float(q)) for q in query_ys], dtype=np.float64)


def _predictions_to_lanes(
    predictions: np.ndarray,
    img_w: int,
    img_h: int,
    crop_top: int,
) -> tuple[list[np.ndarray], list[int]]:
    """Mirror CLRHead.predictions_to_pred + sample_clrnet_culane_lane.

    predictions_to_pred: clrnet/models/heads/clr_head.py
    Lane spline: clrnet/utils/lane.py::Lane
    8-pixel writer grid: scripts/export_quan_lane_onnx.py::sample_clrnet_culane_lane

    Returns (lanes, kept_row_indices) where kept_row_indices indexes into predictions.
    """
    prior_ys = np.linspace(1.0, 0.0, CLRNET_NUM_POINTS, dtype=np.float64)
    lanes: list[np.ndarray] = []
    kept_row_indices: list[int] = []
    for row_i, lane in enumerate(predictions):
        lane = np.asarray(lane, dtype=np.float64)
        lane_xs = lane[6:].copy()
        start = min(max(0, int(round(float(lane[2]) * CLRNET_N_STRIPS))), CLRNET_N_STRIPS)
        length = int(round(float(lane[5])))
        end = min(start + length - 1, len(prior_ys) - 1)
        prefix = lane_xs[:start]
        valid_prefix = (prefix >= 0.0) & (prefix <= 1.0)
        mask = ~(valid_prefix[::-1].cumprod()[::-1].astype(bool))
        lane_xs[end + 1 :] = -2
        lane_xs[:start][mask] = -2
        ys = prior_ys[lane_xs >= 0]
        xs = lane_xs[lane_xs >= 0]
        xs = xs[::-1].astype(np.float64)
        ys = ys[::-1].astype(np.float64)
        ys = (ys * (img_h - crop_top) + crop_top) / float(img_h)
        if len(xs) <= 1:
            continue
        sample_ys = np.arange(int(crop_top), int(img_h), 8, dtype=np.float64)
        normalized_ys = sample_ys / float(img_h)
        min_y = float(ys.min()) - 0.01
        max_y = float(ys.max()) + 0.01
        normalized_xs = _interpolate_lane_xs(ys, xs, normalized_ys)
        normalized_xs = np.asarray(normalized_xs, dtype=np.float64)
        normalized_xs[(normalized_ys < min_y) | (normalized_ys > max_y)] = -2.0
        valid = (normalized_xs >= 0.0) & (normalized_xs < 1.0)
        points = np.column_stack((normalized_xs[valid] * float(img_w), sample_ys[valid]))
        points = points[::-1].copy()
        if len(points) >= 2:
            lanes.append(points)
            kept_row_indices.append(row_i)
    return lanes, kept_row_indices


def _filter_and_nms(pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CLRHead.get_lanes confidence filter + NMS; returns (kept_predictions, kept_scores)."""
    scores = _softmax_axis1(pred[:, :2])[:, 1]
    keep_inds = scores >= CLRNET_CONF_THRESHOLD
    predictions = pred[keep_inds]
    scores = scores[keep_inds]
    if predictions.shape[0] == 0:
        return predictions, scores
    nms_predictions = np.concatenate([predictions[:, :4], predictions[:, 5:]], axis=-1).copy()
    nms_predictions[:, 4] = nms_predictions[:, 4] * CLRNET_N_STRIPS
    nms_predictions[:, 5:] = nms_predictions[:, 5:] * (CLRNET_NET_W - 1)
    keep, num_to_keep = _pure_lane_nms(
        nms_predictions,
        scores.astype(np.float64),
        overlap=CLRNET_NMS_THRES,
        top_k=CLRNET_MAX_LANES,
    )
    keep = keep[:num_to_keep]
    predictions = predictions[keep].copy()
    scores = scores[keep]
    if predictions.shape[0] == 0:
        return predictions, scores
    predictions[:, 5] = np.round(predictions[:, 5] * CLRNET_N_STRIPS)
    return predictions, scores


def decode_clrnet(
    pred: np.ndarray,
    img_w: int,
    img_h: int,
    crop_top: int,
) -> list[np.ndarray]:
    """Numpy port of official CLRNet post-process.

    Steps (each cites the official function it mirrors):
      1. Softmax on cls logits + confidence filter — CLRHead.get_lanes
         (clrnet/models/heads/clr_head.py)
      2. Drop theta, scale length/offsets, lane NMS — CLRHead.get_lanes +
         clrnet.ops.nms (CUDA kernel; numpy twin = _pure_lane_nms)
      3. Round length*n_strips; predictions_to_pred — CLRHead.predictions_to_pred
         + clrnet.utils.lane.Lane (spline sample)
      4. CULane 8-pixel writer grid — sample_clrnet_culane_lane in
         scripts/export_quan_lane_onnx.py

    Returns lanes as Nx2 float arrays in ORIGINAL image pixels (same convention
    as decoded_lanes.json).
    """
    pred = np.asarray(pred, dtype=np.float64)
    if pred.ndim == 3:
        if pred.shape[0] != 1:
            raise ValueError(f"CLRNet pred batch must be 1, got {pred.shape}")
        pred = pred[0]
    if pred.shape != (CLRNET_NUM_PRIORS, CLRNET_PRED_DIM):
        raise ValueError(
            f"CLRNet pred must be [{CLRNET_NUM_PRIORS},{CLRNET_PRED_DIM}], got {pred.shape}"
        )
    if img_w <= 0 or img_h <= 0:
        raise ValueError("img_w/img_h must be positive")
    crop_top = int(crop_top)
    if crop_top < 0 or crop_top >= img_h:
        raise ValueError("crop_top out of range")

    predictions, _scores = _filter_and_nms(pred)
    if predictions.shape[0] == 0:
        return []
    lanes, _kept = _predictions_to_lanes(predictions, img_w, img_h, crop_top)
    return lanes


def decode_clrnet_with_scores(
    pred: np.ndarray,
    img_w: int,
    img_h: int,
    crop_top: int,
) -> tuple[list[np.ndarray], list[float]]:
    """Like decode_clrnet but also returns per-lane softmax confidences (post-NMS order)."""
    pred = np.asarray(pred, dtype=np.float64)
    if pred.ndim == 3:
        pred = pred[0]
    predictions, scores = _filter_and_nms(pred)
    if predictions.shape[0] == 0:
        return [], []
    lanes, kept_row_indices = _predictions_to_lanes(predictions, img_w, img_h, crop_top)
    return lanes, [float(scores[i]) for i in kept_row_indices]


def decode_ufld_logits(
    logits: np.ndarray, *, width: int, height: int
) -> tuple[list[np.ndarray], list[float]]:
    """Port of src/adas_baselines/lane/demo_video.py::decode_ufld_logits (+ per-lane confidence)."""
    raw = np.asarray(logits)
    if raw.ndim == 3:
        raw = raw[None, ...]
    if raw.shape != (1, UFLD_GRIDING + 1, len(CULANE_ROW_ANCHORS), UFLD_NUM_LANES):
        raise ValueError(f"UFLD logits must be [1,201,18,4], got {raw.shape}")
    if width <= 0 or height <= 0:
        raise ValueError("invalid source dimensions")
    raw = raw[0, :, ::-1, :].astype(np.float64)
    scores = raw[:-1] - raw[:-1].max(axis=0, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=0, keepdims=True)
    positions = np.sum(probs * np.arange(1, UFLD_GRIDING + 1)[:, None, None], axis=0)
    positions[np.argmax(raw, axis=0) == UFLD_GRIDING] = 0
    conf_grid = probs.max(axis=0)
    col_step = (UFLD_INPUT_W - 1) / (UFLD_GRIDING - 1)
    lanes: list[np.ndarray] = []
    confidences: list[float] = []
    for slot in range(UFLD_NUM_LANES):
        if np.count_nonzero(positions[:, slot]) <= 2:
            continue
        points = []
        confs = []
        for row, location in enumerate(positions[:, slot]):
            if location <= 0:
                continue
            x_ref = location * col_step * CLRNET_ORI_W / float(UFLD_INPUT_W) - 1.0
            y_ref = float(CLRNET_ORI_H - row * 20 - 1)
            x = float(np.clip(x_ref / CLRNET_ORI_W * width, 0, width - 1))
            y = float(np.clip(y_ref / CLRNET_ORI_H * height, 0, height - 1))
            points.append((x, y))
            confs.append(float(conf_grid[row, slot]))
        if len(points) >= 2:
            lanes.append(np.asarray(points, dtype=np.float64))
            confidences.append(float(np.mean(confs)))
    return lanes, confidences


def clrnet_crop_top(img_h: int) -> int:
    """CULane cut_height=270 on 590px; scale for other heights: round(H * 270 / 590)."""
    if img_h == CLRNET_ORI_H:
        return CLRNET_CUT_HEIGHT
    return int(round(img_h * CLRNET_CUT_HEIGHT / CLRNET_ORI_H))


def assign_ego_sides(lanes: list[np.ndarray], img_w: int) -> list[str]:
    """ego_left = largest bottom-x < centre; ego_right = smallest bottom-x >= centre."""
    if not lanes:
        return []
    centre = img_w / 2.0
    bottom_x: list[float] = []
    for lane in lanes:
        pts = np.asarray(lane, dtype=np.float64)
        bottom_x.append(float(pts[np.argmax(pts[:, 1]), 0]))
    left_idx = None
    right_idx = None
    left_x = -float("inf")
    right_x = float("inf")
    for i, x in enumerate(bottom_x):
        if x < centre and x > left_x:
            left_x = x
            left_idx = i
        if x >= centre and x < right_x:
            right_x = x
            right_idx = i
    sides = ["other"] * len(lanes)
    if left_idx is not None:
        sides[left_idx] = "ego_left"
    if right_idx is not None:
        sides[right_idx] = "ego_right"
    return sides


def _domain_note(img_w: int, img_h: int, crop_top: int | None) -> str:
    base = (
        "Validated on CULane only (CLRNet-R18 / UFLD-R18 ONNX validation F1). "
        "Not validated on this team's real video."
    )
    if crop_top is None:
        return base + " UFLD has no top crop."
    if img_h == CLRNET_ORI_H and crop_top == CLRNET_CUT_HEIGHT:
        return base + f" CLRNet crop_top_px={crop_top} (CULane native)."
    return (
        base
        + f" Non-CULane resolution {img_w}x{img_h}: "
        + f"CLRNet crop_top = round(H * 270 / 590) = {crop_top}."
    )


class _OnnxLaneBase:
    role: str
    model_id: str

    def __init__(self, onnx_path: Path, expected_sha256: str, role: str, model_id: str) -> None:
        import onnxruntime as ort

        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(onnx_path)
        actual = _sha256_file(onnx_path)
        if actual != expected_sha256:
            raise ValueError(
                f"ONNX sha256 mismatch for {model_id}: expected {expected_sha256}, got {actual}"
            )
        self.onnx_path = onnx_path
        self.onnx_sha256 = actual
        self.role = role
        self.model_id = model_id
        _preload_ort_dlls(ort)
        self.session = ort.InferenceSession(str(onnx_path), providers=list(ONNX_PROVIDERS))
        providers = self.session.get_providers()
        if not providers:
            raise RuntimeError("onnxruntime session has no providers")
        self.provider = providers[0]
        available = []
        if hasattr(ort, "get_available_providers"):
            available = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in available and self.provider != "CUDAExecutionProvider":
            print(
                f"lane runtime: CUDA EP requested but session runs on {self.provider}",
                file=sys.stderr,
            )
        self.input_name = self.session.get_inputs()[0].name

    def infer_lanes(
        self, bgr: np.ndarray
    ) -> tuple[list[np.ndarray], list[float | None], dict[str, float], int | None]:
        raise NotImplementedError


class ClrnetLane(_OnnxLaneBase):
    def __init__(
        self, onnx_path: Path, expected_sha256: str, role: str = "desktop_accuracy"
    ) -> None:
        super().__init__(onnx_path, expected_sha256, role=role, model_id="clrnet-r18")
        inp = self.session.get_inputs()[0]
        if list(inp.shape) != [1, 3, CLRNET_NET_H, CLRNET_NET_W]:
            raise ValueError(f"unexpected CLRNet input shape {inp.shape}")

    def preprocess(self, bgr: np.ndarray, crop_top: int) -> np.ndarray:
        # lane_roles: BGR top crop; resize; float/255; NCHW
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("expected HxWx3 BGR image")
        h, _w = bgr.shape[:2]
        if crop_top >= h:
            raise ValueError("crop_top >= image height")
        cropped = bgr[crop_top:, :, :]
        resized = cv2.resize(cropped, (CLRNET_NET_W, CLRNET_NET_H), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    def infer_lanes(
        self, bgr: np.ndarray
    ) -> tuple[list[np.ndarray], list[float | None], dict[str, float], int | None]:
        h, w = bgr.shape[:2]
        crop_top = clrnet_crop_top(h)
        t0 = time.perf_counter()
        tensor = self.preprocess(bgr, crop_top)
        t1 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: tensor})
        t2 = time.perf_counter()
        lanes, scores = decode_clrnet_with_scores(outputs[0], w, h, crop_top)
        t3 = time.perf_counter()
        timing = {
            "preprocess": (t1 - t0) * 1000.0,
            "inference": (t2 - t1) * 1000.0,
            "postprocess": (t3 - t2) * 1000.0,
        }
        return lanes, [float(s) for s in scores], timing, crop_top


class UfldLane(_OnnxLaneBase):
    def __init__(self, onnx_path: Path, expected_sha256: str, role: str = "fallback") -> None:
        super().__init__(onnx_path, expected_sha256, role=role, model_id="ufld-r18")
        inp = self.session.get_inputs()[0]
        if list(inp.shape) != [1, 3, UFLD_INPUT_H, UFLD_INPUT_W]:
            raise ValueError(f"unexpected UFLD input shape {inp.shape}")

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        # lane_roles: RGB resize 800x288; float/255; ImageNet mean/std; NCHW
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("expected HxWx3 BGR image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (UFLD_INPUT_W, UFLD_INPUT_H), interpolation=cv2.INTER_LINEAR)
        array = resized.astype(np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
        array = (array - mean) / std
        return np.ascontiguousarray(array.transpose(2, 0, 1)[None])

    def infer_lanes(
        self, bgr: np.ndarray
    ) -> tuple[list[np.ndarray], list[float | None], dict[str, float], int | None]:
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        tensor = self.preprocess(bgr)
        t1 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: tensor})
        t2 = time.perf_counter()
        lanes, scores = decode_ufld_logits(outputs[0], width=w, height=h)
        t3 = time.perf_counter()
        timing = {
            "preprocess": (t1 - t0) * 1000.0,
            "inference": (t2 - t1) * 1000.0,
            "postprocess": (t3 - t2) * 1000.0,
        }
        return lanes, [float(s) for s in scores], timing, None


def _resolve_onnx(role_spec: dict[str, Any], onnx_dir: Path | None) -> Path | None:
    recorded = Path(str(role_spec.get("onnx", "")))
    if recorded.is_file():
        return recorded
    if onnx_dir is not None:
        candidate = Path(onnx_dir) / f"{role_spec['model_id']}.onnx"
        if candidate.is_file():
            return candidate
    return None


def _try_build(
    cls: type, role_spec: dict[str, Any], role: str, onnx_dir: Path | None
) -> tuple[Any | None, str | None]:
    path = _resolve_onnx(role_spec, onnx_dir)
    if path is None:
        return None, f"{role_spec['model_id']} ONNX not found at recorded path or onnx_dir"
    try:
        return cls(path, str(role_spec["onnx_sha256"]), role=role), None
    except Exception as exc:  # noqa: BLE001 — fallback_policy: any session/sha failure
        return None, f"{role_spec['model_id']} unavailable: {exc}"


class LaneRuntime:
    def __init__(
        self,
        backend: _OnnxLaneBase | None,
        *,
        fallback_reason: str | None,
        roles: dict[str, Any],
    ) -> None:
        self.backend = backend
        self.fallback_reason = fallback_reason
        self.roles = roles
        self._frame_index = 0
        self.sequence_id = "seq"

    @classmethod
    def from_roles(
        cls, roles_json: str | Path, onnx_dir: str | Path | None = None
    ) -> "LaneRuntime":
        path = Path(roles_json)
        roles = json.loads(path.read_text(encoding="utf-8"))
        onnx_dir_p = Path(onnx_dir) if onnx_dir is not None else None
        desktop = roles["roles"]["desktop_accuracy"]
        fallback = roles["roles"]["fallback"]
        primary, primary_err = _try_build(ClrnetLane, desktop, "desktop_accuracy", onnx_dir_p)
        if primary is not None:
            return cls(primary, fallback_reason=None, roles=roles)
        # fallback_policy: use UFLD when CLRNet cannot create a valid session (or sha wrong)
        fb, fb_err = _try_build(UfldLane, fallback, "fallback", onnx_dir_p)
        reason = primary_err or "CLRNet unavailable"
        if fb is not None:
            return cls(fb, fallback_reason=reason, roles=roles)
        return cls(None, fallback_reason=f"{reason}; {fb_err}", roles=roles)

    def infer(
        self,
        bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        timestamp_ns: int | None = None,
    ) -> dict[str, Any]:
        if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
            raise ValueError("bgr must be an HxWx3 ndarray")
        h, w = bgr.shape[:2]
        if frame_id is None:
            frame_id = f"{self.sequence_id}_{self._frame_index:06d}"
        if timestamp_ns is None:
            timestamp_ns = int(self._frame_index * 1e9 / 10.0)
        self._frame_index += 1

        if self.backend is None:
            return {
                "schema": "lane-frame-v1",
                "frame_id": frame_id,
                "timestamp_ns": int(timestamp_ns),
                "image_wh": [int(w), int(h)],
                "model": {
                    "model_id": "clrnet-r18",
                    "role": "desktop_accuracy",
                    "onnx_sha256": "0" * 64,
                    "provider": "none",
                    "fallback_reason": self.fallback_reason,
                },
                "status": "model_unavailable",
                "lanes": [],
                "domain_note": _domain_note(w, h, None),
                "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0},
            }

        lanes, confidences, timing, crop_top = self.backend.infer_lanes(bgr)
        sides = assign_ego_sides(lanes, w)
        lane_records = []
        for i, (pts, side, conf) in enumerate(zip(lanes, sides, confidences)):
            lane_records.append(
                {
                    "lane_index": i,
                    "ego_side": side,
                    "confidence": None if conf is None else float(conf),
                    "points_px": [
                        [float(x), float(y)] for x, y in np.asarray(pts, dtype=np.float64)
                    ],
                }
            )
        status = "ok" if lane_records else "no_lanes"
        return {
            "schema": "lane-frame-v1",
            "frame_id": frame_id,
            "timestamp_ns": int(timestamp_ns),
            "image_wh": [int(w), int(h)],
            "model": {
                "model_id": self.backend.model_id,
                "role": self.backend.role,
                "onnx_sha256": self.backend.onnx_sha256,
                "provider": self.backend.provider,
                "fallback_reason": self.fallback_reason,
            },
            "status": status,
            "lanes": lane_records,
            "domain_note": _domain_note(
                w, h, crop_top if isinstance(self.backend, ClrnetLane) else None
            ),
            "timing_ms": {
                "preprocess": float(timing["preprocess"]),
                "inference": float(timing["inference"]),
                "postprocess": float(timing["postprocess"]),
            },
        }


def _iter_image_paths(directory: Path) -> list[Path]:
    paths = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(paths, key=lambda p: p.name)


def _run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Portable CLRNet/UFLD lane runtime -> lane_frames.jsonl"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="Directory of *.jpg/*.png")
    src.add_argument("--video", type=Path, help="Video file (cv2.VideoCapture)")
    parser.add_argument("--roles", type=Path, required=True, help="Path to lane_roles.json")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL (must not exist)")
    parser.add_argument("--onnx-dir", type=Path, default=None)
    parser.add_argument(
        "--fps", type=float, default=10.0, help="Timestamp fps when not using video PTS"
    )
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        print(f"refusing to overwrite existing --out: {out_path}", file=sys.stderr)
        return 2

    runtime = LaneRuntime.from_roles(args.roles, onnx_dir=args.onnx_dir)
    records: list[dict[str, Any]] = []

    if args.images is not None:
        images = _iter_image_paths(Path(args.images))
        if not images:
            print(f"no images in {args.images}", file=sys.stderr)
            return 2
        runtime.sequence_id = Path(args.images).name
        for index, image_path in enumerate(images):
            if args.max_frames is not None and index >= args.max_frames:
                break
            try:
                raw = np.fromfile(str(image_path), dtype=np.uint8)
            except OSError as exc:
                print(f"failed to read {image_path}: {exc}", file=sys.stderr)
                return 2
            if raw.size == 0:
                print(f"failed to read {image_path}: empty file", file=sys.stderr)
                return 2
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"failed to read {image_path}: undecodable", file=sys.stderr)
                return 2
            frame_id = f"{runtime.sequence_id}_{index:06d}"
            ts = int(index * 1e9 / float(args.fps))
            records.append(runtime.infer(bgr, frame_id=frame_id, timestamp_ns=ts))
    else:
        video_path = Path(args.video)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"cannot open video {video_path}", file=sys.stderr)
            return 2
        runtime.sequence_id = video_path.stem
        index = 0
        prev_ts = -1
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        try:
            while True:
                if args.max_frames is not None and index >= args.max_frames:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > 0:
                    ts = int(pos_msec * 1e6)
                elif video_fps > 0:
                    ts = int(index * 1e9 / video_fps)
                else:
                    ts = int(index * 1e9 / float(args.fps))
                if index > 0 and ts <= prev_ts:
                    ts = prev_ts + 1
                prev_ts = ts
                frame_id = f"{runtime.sequence_id}_{index:06d}"
                records.append(runtime.infer(bgr, frame_id=frame_id, timestamp_ns=ts))
                index += 1
        finally:
            cap.release()
        if not records:
            print(f"no frames decoded from {video_path}", file=sys.stderr)
            return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} frames -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
