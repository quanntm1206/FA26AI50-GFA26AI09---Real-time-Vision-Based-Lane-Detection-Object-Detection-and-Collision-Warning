"""amendment 75: self-driving-ish (iwatake2222, Apache-2.0) YOLOX-nano 480x640 ONNX detector + Ultralytics ByteTrack, exposing the subset of
Ultralytics' model.track(...)[0] that pc_ttc_kitti.py reads (r.boxes.xyxy / id / conf / cls with .cpu().numpy(), model.names).

Port of image_processor/detection_engine.cpp (commit b9f72be): RGB input, ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225)
on [0, 1] (lines 87-92), kCropTypeExpand = keep the aspect ratio and pad (centred letterbox, black) (line 193), NCHW 1x3x480x640; decode per
grid stride 8 / 16 / 32: cx = (o0 + gx) * s, cy = (o1 + gy) * s, w = exp(o2) * s, h = exp(o3) * s (lines 161-166), box objectness >= 0.4 and
best class score >= 0.2 (detection_engine.h:58 defaults; the class score is used as the confidence, line 159), NMS IoU 0.5 (line 242).
COCO 80 class names. Tracking: ultralytics.trackers.byte_tracker.BYTETracker with the bytetrack.yaml defaults (as the other systems).
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

STRIDES = (8, 16, 32)
IN_H, IN_W = 480, 640
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
          "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
          "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
          "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
          "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
          "scissors", "teddy bear", "hair drier", "toothbrush"]


class _Dets:
    """Indexable detections for BYTETracker.update (conf, xywh, xyxy, cls arrays; results[mask] returns a subset)."""

    def __init__(self, d: np.ndarray):
        self.d = d
        self.conf, self.cls, self.xyxy = d[:, 4], d[:, 5], d[:, :4]
        self.xywh = (np.stack([(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2, d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]], 1)
                     if len(d) else np.zeros((0, 4)))

    def __len__(self):
        return len(self.d)

    def __getitem__(self, idx):
        return _Dets(self.d[idx])


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def letterbox(img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Centred keep-aspect resize into 480x640 with black bars; returns (canvas, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    s = min(IN_W / w, IN_H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas = np.zeros((IN_H, IN_W, 3), np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, s, px, py


def decode(out: np.ndarray, box_thr: float = 0.4, cls_thr: float = 0.2) -> np.ndarray:
    """out [N, 85] raw grid outputs -> rows [x1, y1, x2, y2, score, cls] in the 640x480 input frame."""
    rows, i = [], 0
    for s in STRIDES:
        gh, gw = IN_H // s, IN_W // s
        o = out[i:i + gh * gw]
        i += gh * gw
        gy, gx = np.divmod(np.arange(gh * gw), gw)
        obj = o[:, 4]
        cls = o[:, 5:].argmax(1)
        sc = o[np.arange(len(o)), 5 + cls]
        keep = (obj >= box_thr) & (sc >= cls_thr)
        if not keep.any():
            continue
        cx = (o[keep, 0] + gx[keep]) * s
        cy = (o[keep, 1] + gy[keep]) * s
        bw, bh = np.exp(o[keep, 2]) * s, np.exp(o[keep, 3]) * s
        rows.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, sc[keep], cls[keep]], 1))
    return np.concatenate(rows) if rows else np.zeros((0, 6), np.float32)


def nms(d: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """Class-wise NMS (BoundingBoxUtils::Nms keeps the higher score of same-class overlaps)."""
    keep = []
    for c in np.unique(d[:, 5]) if len(d) else []:
        idx = np.where(d[:, 5] == c)[0]
        idx = idx[np.argsort(-d[idx, 4])]
        while len(idx):
            k = idx[0]
            keep.append(k)
            xx1 = np.maximum(d[k, 0], d[idx[1:], 0])
            yy1 = np.maximum(d[k, 1], d[idx[1:], 1])
            xx2 = np.minimum(d[k, 2], d[idx[1:], 2])
            yy2 = np.minimum(d[k, 3], d[idx[1:], 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            area = (d[idx[1:], 2] - d[idx[1:], 0]) * (d[idx[1:], 3] - d[idx[1:], 1])
            ka = (d[k, 2] - d[k, 0]) * (d[k, 3] - d[k, 1])
            idx = idx[1:][inter / (ka + area - inter + 1e-9) <= iou]
    return d[keep] if keep else np.zeros((0, 6), np.float32)


class YoloxTrackModel:
    """Duck-typed stand-in for ultralytics.YOLO in pc_ttc_kitti.py (track / names / predictor)."""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import ROOT
        self.sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.names = dict(enumerate(COCO80))
        self._cfg = get_cfg(ROOT / "cfg" / "trackers" / "bytetrack.yaml")
        self.predictor = None
        self._tracker = None

    def _detect(self, img_bgr: np.ndarray) -> np.ndarray:
        canvas, s, px, py = letterbox(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        x = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        d = nms(decode(out))
        d[:, [0, 2]] = (d[:, [0, 2]] - px) / s
        d[:, [1, 3]] = (d[:, [1, 3]] - py) / s
        return d

    def track(self, img, persist=True, **_kw):
        from ultralytics.trackers.byte_tracker import BYTETracker
        if isinstance(img, str):
            img = cv2.imread(img)
        if self.predictor is None or self._tracker is None:     # pc_ttc_kitti resets model.predictor per sequence
            self._tracker = BYTETracker(self._cfg)          # ultralytics 8.4: BYTETracker(args), same defaults as model.track
            self.predictor = True
        tr = self._tracker.update(_Dets(self._detect(img)), img)
        if len(tr) == 0:
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=_Arr(np.zeros((0, 4))), id=None, conf=_Arr([]), cls=_Arr([])))]
        tr = np.asarray(tr)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=_Arr(tr[:, :4]), id=_Arr(tr[:, 4]), conf=_Arr(tr[:, 5]), cls=_Arr(tr[:, 6])))]
