"""Phone YOLOv8 decode path — numpy replica of Android YoloDetector / YoloDecode.

Matches:
  apps/android/.../YoloDetector.kt (letterbox pad 114, RGB/255, NCHW)
  apps/android/.../YoloDecode.kt (cxcywh + per-class NMS, map back to source)

Offline research replica only — not a safety system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

PAD_VALUE = 114
DEFAULT_INPUT_SIZE = 320
DEFAULT_CONF = 0.30
DEFAULT_IOU = 0.50
CURVE_CONF = 0.001  # COCO-style PR curve threshold used by the validation scripts


@dataclass(frozen=True, slots=True)
class LetterboxMeta:
    input_size: int
    scale: float
    pad_x: float
    pad_y: float
    src_w: int
    src_h: int


@dataclass(frozen=True, slots=True)
class DetBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


def letterbox_meta(src_w: int, src_h: int, input_size: int = DEFAULT_INPUT_SIZE) -> LetterboxMeta:
    """Kotlin YoloDecode.letterboxMeta — scale = min(side ratios), pads centred (float)."""
    if src_w <= 0 or src_h <= 0 or input_size <= 0:
        raise ValueError("src_w, src_h, input_size must be positive")
    scale = min(float(input_size) / float(src_w), float(input_size) / float(src_h))
    new_w = int(src_w * scale)  # Kotlin Float.toInt truncates toward zero
    new_h = int(src_h * scale)
    pad_x = (input_size - new_w) / 2.0
    pad_y = (input_size - new_h) / 2.0
    return LetterboxMeta(input_size, float(scale), float(pad_x), float(pad_y), int(src_w), int(src_h))


def letterbox_nchw(
    image_rgb: np.ndarray,
    meta: LetterboxMeta | None = None,
    *,
    pad_value: int = PAD_VALUE,
) -> np.ndarray:
    """Letterbox RGB uint8 HxWx3 -> float32 NCHW [0,1], pad filled with pad_value/255.

    Uses nearest-neighbour resize (pure numpy) so decode unit tests stay dep-free.
    Eval scripts may replace this with OpenCV INTER_LINEAR for production runs.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be HxWx3")
    src_h, src_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if meta is None:
        meta = letterbox_meta(src_w, src_h)
    if meta.src_w != src_w or meta.src_h != src_h:
        raise ValueError("LetterboxMeta does not match image size")

    size = meta.input_size
    new_w = max(1, int(src_w * meta.scale))
    new_h = max(1, int(src_h * meta.scale))
    # nearest indices (matches Bitmap.createScaledBitmap filter=true only approximately;
    # decode mapping uses meta floats, which are what Kotlin parity cares about)
    ys = (np.arange(new_h) * src_h) // new_h
    xs = (np.arange(new_w) * src_w) // new_w
    scaled = image_rgb[ys][:, xs]

    pad = float(pad_value) / 255.0
    out = np.full((3, size, size), pad, dtype=np.float32)
    pad_x = int(meta.pad_x)  # Kotlin: meta.padX.toInt()
    pad_y = int(meta.pad_y)
    y1, y2 = pad_y, pad_y + new_h
    x1, x2 = pad_x, pad_x + new_w
    # clip if rounding pushes past canvas
    y2 = min(y2, size)
    x2 = min(x2, size)
    sh = y2 - pad_y
    sw = x2 - pad_x
    rgb = scaled[:sh, :sw].astype(np.float32) / 255.0
    out[0, pad_y:y2, pad_x:x2] = rgb[:, :, 0]
    out[1, pad_y:y2, pad_x:x2] = rgb[:, :, 1]
    out[2, pad_y:y2, pad_x:x2] = rgb[:, :, 2]
    return out[None, ...]


def box_iou(a: DetBox, b: DetBox) -> float:
    """Kotlin YoloDecode.iou."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    uni = a.w * a.h + b.w * b.h - inter
    return 0.0 if uni <= 0.0 else float(inter / uni)


def box_ioa(det: DetBox, region: DetBox) -> float:
    """Intersection over area of *det* (DontCare ignore rule)."""
    ix1 = max(det.x1, region.x1)
    iy1 = max(det.y1, region.y1)
    ix2 = min(det.x2, region.x2)
    iy2 = min(det.y2, region.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area = det.w * det.h
    return 0.0 if area <= 0.0 else float(inter / area)


def nms_per_class(boxes: Sequence[DetBox], iou_thresh: float = DEFAULT_IOU) -> list[DetBox]:
    """Kotlin YoloDecode.nmsPerClass — greedy per-class, then sort by score desc."""
    out: list[DetBox] = []
    class_ids = {b.class_id for b in boxes}
    for cls in class_ids:
        group = sorted((b for b in boxes if b.class_id == cls), key=lambda b: b.score, reverse=True)
        kept: list[DetBox] = []
        for b in group:
            if all(box_iou(k, b) < iou_thresh for k in kept):
                kept.append(b)
        out.extend(kept)
    out.sort(key=lambda b: b.score, reverse=True)
    return out


def decode_and_nms(
    output: np.ndarray,
    num_classes: int,
    class_names: Sequence[str],
    meta: LetterboxMeta,
    *,
    conf_thresh: float = DEFAULT_CONF,
    iou_thresh: float = DEFAULT_IOU,
    num_anchors: int | None = None,
) -> list[DetBox]:
    """Kotlin YoloDecode.decodeAndNms.

    ``output`` layout: channel-major flat or shaped (1, 4+nc, N) / (4+nc, N).
    Channel order: cx, cy, w, h, class_0 .. class_{nc-1}.
    """
    flat = np.asarray(output, dtype=np.float32).reshape(-1)
    channels = 4 + num_classes
    if num_anchors is None:
        if flat.size % channels != 0:
            raise ValueError(f"bad yolo output size {flat.size} vs channels {channels}")
        num_anchors = flat.size // channels
    if flat.size != channels * num_anchors:
        raise ValueError(f"unexpected output size {flat.size} vs {channels * num_anchors}")

    candidates: list[DetBox] = []
    for i in range(num_anchors):
        best_cls = 0
        best_score = float(flat[(4 + 0) * num_anchors + i])
        for c in range(1, num_classes):
            s = float(flat[(4 + c) * num_anchors + i])
            if s > best_score:
                best_score = s
                best_cls = c
        if best_score < conf_thresh:
            continue
        cx = float(flat[0 * num_anchors + i])
        cy = float(flat[1 * num_anchors + i])
        w = float(flat[2 * num_anchors + i])
        h = float(flat[3 * num_anchors + i])
        x1 = (cx - w / 2.0 - meta.pad_x) / meta.scale
        y1 = (cy - h / 2.0 - meta.pad_y) / meta.scale
        x2 = (cx + w / 2.0 - meta.pad_x) / meta.scale
        y2 = (cy + h / 2.0 - meta.pad_y) / meta.scale
        x1 = min(max(x1, 0.0), float(meta.src_w))
        y1 = min(max(y1, 0.0), float(meta.src_h))
        x2 = min(max(x2, 0.0), float(meta.src_w))
        y2 = min(max(y2, 0.0), float(meta.src_h))
        if x2 <= x1 or y2 <= y1:
            continue
        name = class_names[best_cls] if best_cls < len(class_names) else f"cls{best_cls}"
        candidates.append(DetBox(x1, y1, x2, y2, best_score, best_cls, name))
    return nms_per_class(candidates, iou_thresh)


def filter_dontcare(
    detections: Sequence[DetBox],
    dontcares: Sequence[DetBox],
    *,
    ioa_thresh: float = 0.5,
) -> list[DetBox]:
    """Drop detections whose IoA with any DontCare region is >= ioa_thresh."""
    if not dontcares:
        return list(detections)
    kept: list[DetBox] = []
    for det in detections:
        if any(box_ioa(det, dc) >= ioa_thresh for dc in dontcares):
            continue
        kept.append(det)
    return kept


# --- KITTI Tracking cross-domain class map (protocol object.cross_domain) ---

KITTI_TO_EVAL = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Pedestrian": "pedestrian",
    "Cyclist": "bicycle_rider",  # bicycle/rider
}
EVAL_CLASS_NAMES = ("car", "truck", "pedestrian", "bicycle_rider")
PRED_TO_EVAL = {
    "car": "car",
    "truck": "truck",
    "pedestrian": "pedestrian",
    "bicycle": "bicycle_rider",
    "rider": "bicycle_rider",
}


def map_kitti_type(kitti_type: str) -> str | None:
    return KITTI_TO_EVAL.get(kitti_type)


def map_pred_class_name(name: str) -> str | None:
    return PRED_TO_EVAL.get(name)


# --- COCO-style 101-point AP (numpy) ---

IOU_THRESHOLDS = tuple(np.round(np.arange(0.50, 1.00, 0.05), 2).tolist())  # 0.50:0.05:0.95


def _match_at_iou(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float,
) -> np.ndarray:
    """Greedy score-ordered matching; returns bool TP vector length = n_det."""
    n_det = len(det_boxes)
    tp = np.zeros(n_det, dtype=bool)
    if n_det == 0:
        return tp
    order = np.argsort(-det_scores)
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    for di in order:
        if len(gt_boxes) == 0:
            break
        ious = _pairwise_iou(det_boxes[di : di + 1], gt_boxes)[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not gt_taken[j]:
            tp[di] = True
            gt_taken[j] = True
    return tp


def _pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4) xyxy, b (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-16)


def _ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point interpolated AP."""
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        inds = np.where(mrec >= t)[0]
        ap += float(mpre[inds[0]]) if inds.size else 0.0
    return ap / 101.0


def ap_per_class_coco(
    pred_boxes: list[np.ndarray],
    pred_scores: list[np.ndarray],
    pred_cls: list[np.ndarray],
    gt_boxes: list[np.ndarray],
    gt_cls: list[np.ndarray],
    class_ids: Iterable[int],
    *,
    iou_thresholds: Sequence[float] = IOU_THRESHOLDS,
) -> dict[str, object]:
    """Per-image lists of arrays -> COCO AP50 / AP50-95 / per-class AP50-95.

    Each pred_*[i] / gt_*[i] is for image i. Boxes are xyxy float.
    """
    class_ids = list(class_ids)
    per_class_ap: dict[int, float] = {}
    per_class_ap50: dict[int, float] = {}
    for cid in class_ids:
        aps = []
        for iou_thr in iou_thresholds:
            # gather dets / gts for this class across images
            scores_all: list[float] = []
            tp_all: list[bool] = []
            n_gt = 0
            for pb, ps, pc, gb, gc in zip(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls):
                gt_m = gb[gc == cid] if len(gb) else np.zeros((0, 4))
                n_gt += len(gt_m)
                det_m = pc == cid
                if not np.any(det_m):
                    continue
                db = pb[det_m]
                ds = ps[det_m]
                tp = _match_at_iou(db, ds, gt_m, float(iou_thr))
                scores_all.extend(ds.tolist())
                tp_all.extend(tp.tolist())
            if n_gt == 0:
                aps.append(0.0)
                continue
            if not scores_all:
                aps.append(0.0)
                continue
            order = np.argsort(-np.asarray(scores_all))
            tp_arr = np.asarray(tp_all, dtype=np.float64)[order]
            fp_arr = 1.0 - tp_arr
            tp_cum = np.cumsum(tp_arr)
            fp_cum = np.cumsum(fp_arr)
            recall = tp_cum / n_gt
            precision = tp_cum / (tp_cum + fp_cum + 1e-16)
            aps.append(_ap_101(recall, precision))
        per_class_ap[cid] = float(np.mean(aps)) if aps else 0.0
        per_class_ap50[cid] = float(aps[0]) if aps else 0.0

    map50 = float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0
    map5095 = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0
    return {
        "mAP50": map50,
        "mAP50_95": map5095,
        "AP50_per_class": per_class_ap50,
        "AP50_95_per_class": per_class_ap,
        "iou_thresholds": list(iou_thresholds),
    }


def precision_recall_at_conf(
    pred_boxes: list[np.ndarray],
    pred_scores: list[np.ndarray],
    pred_cls: list[np.ndarray],
    gt_boxes: list[np.ndarray],
    gt_cls: list[np.ndarray],
    *,
    conf: float = DEFAULT_CONF,
    iou_thr: float = 0.50,
) -> dict[str, float]:
    """Micro P/R at a fixed operating point (app conf 0.30)."""
    tp = fp = fn = 0
    for pb, ps, pc, gb, gc in zip(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls):
        keep = ps >= conf
        pb, ps, pc = pb[keep], ps[keep], pc[keep]
        gt_taken = np.zeros(len(gb), dtype=bool)
        order = np.argsort(-ps) if len(ps) else np.array([], dtype=int)
        matched = 0
        for di in order:
            if len(gb) == 0:
                fp += 1
                continue
            same = gc == pc[di]
            if not np.any(same):
                fp += 1
                continue
            idxs = np.where(same)[0]
            ious = _pairwise_iou(pb[di : di + 1], gb[idxs])[0]
            j_local = int(np.argmax(ious))
            j = int(idxs[j_local])
            if ious[j_local] >= iou_thr and not gt_taken[j]:
                gt_taken[j] = True
                matched += 1
                tp += 1
            else:
                fp += 1
        fn += int((~gt_taken).sum()) if len(gb) else 0
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": float(p), "recall": float(r), "tp": tp, "fp": fp, "fn": fn, "conf": conf}


def evaluate_object_gates(
    results: dict,
    protocol_object: dict,
) -> dict:
    """Evaluate protocol object gates from merged validation results.

    Expected ``results`` keys (optional per gate):
      pc_models: {name: {mAP50_95: float, ...}}
      phone: {fp32: {mAP50: ...}, int8: {mAP50: ...}, gap_vs_pc960: ...}
    """
    recorded = protocol_object.get("pc_recorded") or {}
    gates: dict[str, object] = {}
    reproduce_ok = True
    any_reproduced = False
    pc_models = results.get("pc_models") or {}
    for name, rec in recorded.items():
        if name == "source" or not isinstance(rec, dict):
            continue
        got = pc_models.get(name) or {}
        ref = rec.get("mAP50_95")
        if ref is None:
            continue
        val = got.get("mAP50_95")
        if val is None:
            gates[f"reproduce_{name}"] = {
                "pass": None,
                "status": "not_evaluated",
                "recorded_mAP50_95": ref,
                "measured_mAP50_95": None,
                "tol": 0.01,
            }
            continue
        delta = abs(float(val) - float(ref))
        passed = delta <= 0.01
        any_reproduced = True
        gates[f"reproduce_{name}"] = {
            "pass": passed,
            "recorded_mAP50_95": ref,
            "measured_mAP50_95": val,
            "abs_delta": delta,
            "tol": 0.01,
        }
        reproduce_ok = reproduce_ok and passed
    if not any_reproduced:
        reproduce_ok = True  # nothing to fail yet
    gates["gate_reproduce"] = {
        "pass": reproduce_ok if any_reproduced else None,
        "rule": protocol_object.get("gate_reproduce"),
        "evaluated": any_reproduced,
    }

    phone = results.get("phone") or {}
    fp32 = (phone.get("fp32") or {}).get("mAP50")
    int8 = (phone.get("int8") or {}).get("mAP50")
    phone_pass = None
    if fp32 is not None and int8 is not None:
        phone_pass = float(int8) >= float(fp32) - 0.03
    gates["gate_phone"] = {
        "pass": phone_pass,
        "fp32_mAP50": fp32,
        "int8_mAP50": int8,
        "rule": protocol_object.get("gate_phone"),
        "gap_phone320_vs_pc960": phone.get("gap_vs_pc960"),
    }
    if phone_pass is False or (any_reproduced and not reproduce_ok):
        gates["overall"] = "NO-GO"
    elif phone_pass is True and (not any_reproduced or reproduce_ok):
        gates["overall"] = "GO"
    else:
        gates["overall"] = "INCOMPLETE"
    return gates


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac
