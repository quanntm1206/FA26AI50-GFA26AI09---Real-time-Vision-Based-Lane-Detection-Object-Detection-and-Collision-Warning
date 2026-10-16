"""Attach yolov8s-seg masks to detect-model tracks (tracking_protocol_v2 masks).

MaskProvider loads the seg weights (sha-checked via vehicle_type_infer.resolve_weights) and
runs predict (never track) at protocol imgsz/conf/half. attach_masks is pure numpy: greedy
highest-IoU-first, same BDD label, one-to-one, polygon clipped to the detect box.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
TRACKING_PROTOCOL = json.loads((PKG / "protocol" / "tracking_protocol_v2.json").read_text(encoding="utf-8"))
MASK_INFER = TRACKING_PROTOCOL["masks"]["inference"]
DEFAULT_IOU_THR = 0.5


def box_iou_xyxy(a, b) -> float:
    a = np.asarray(a, dtype=float).reshape(4)
    b = np.asarray(b, dtype=float).reshape(4)
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ba = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / (aa + ba - inter + 1e-9))


def clip_polygon_to_box(poly, box) -> list[list[float]]:
    x1, y1, x2, y2 = (float(v) for v in box)
    return [[min(max(float(px), x1), x2), min(max(float(py), y1), y2)] for px, py in poly]


def attach_masks(dets: list[dict], seg: list[tuple], iou_thr: float = DEFAULT_IOU_THR) -> int:
    """Greedy highest-IoU-first association. Mutates dets in place. Returns number attached.

    seg entries: (label, box_xyxy, polygon_px). Same BDD label required; each det and each
    seg instance used at most once. Unmatched dets keep mask None / mask_source "none".
    """
    if not dets or not seg:
        return 0
    pairs: list[tuple[float, int, int]] = []
    for i, d in enumerate(dets):
        dbox = d.get("bbox_xyxy_px")
        if dbox is None:
            continue
        for j, item in enumerate(seg):
            label, sbox, _poly = item[0], item[1], item[2]
            if d.get("label") != label:
                continue
            iou = box_iou_xyxy(dbox, sbox)
            if iou >= float(iou_thr):
                pairs.append((iou, i, j))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_d: set[int] = set()
    used_s: set[int] = set()
    n = 0
    for _iou, i, j in pairs:
        if i in used_d or j in used_s:
            continue
        used_d.add(i)
        used_s.add(j)
        _label, _sbox, poly = seg[j]
        if poly is None or len(poly) < 3:
            continue
        dbox = dets[i]["bbox_xyxy_px"]
        pts = clip_polygon_to_box(poly, dbox)
        dets[i]["mask"] = {"format": "polygon_px", "polygons": [pts]}
        dets[i]["mask_source"] = "seg_model"
        n += 1
    return n


class MaskProvider:
    """Seg-model predict -> list[(label, box_xyxy, polygon_px)] per protocol v2 masks.inference."""

    def __init__(
        self,
        result_json: Path,
        device: str = "0",
        engine: Path | None = None,
        gpu_preprocess: bool = False,
    ):
        from vehicle_type_infer import load_yolo_weights

        path = Path(result_json)
        r = json.loads(path.read_text(encoding="utf-8"))
        model_id = r.get("model") or ""
        if not str(model_id).endswith("-seg"):
            raise SystemExit(f"--mask-result must be a *-seg result JSON, got model={model_id!r}")
        self.device = device
        self.model_id = str(model_id)
        self.weights_sha256 = r["best_pt"]["sha256"]
        self.imgsz = int(MASK_INFER["imgsz"])
        self.conf = float(MASK_INFER["conf"])
        self.half = bool(MASK_INFER["half"])
        self.gpu_preprocess = bool(gpu_preprocess)
        self._gpu_preprocess_installed = False
        model, _mid, _task, engine_meta = load_yolo_weights(
            path, r, engine=engine, protocol_imgsz=self.imgsz,
        )
        self.model = model
        self.engine_meta = engine_meta

    def meta(self) -> dict:
        out = {
            "model_id": self.model_id,
            "weights_sha256": self.weights_sha256,
            "imgsz": self.imgsz,
            "conf": self.conf,
        }
        if self.engine_meta is not None:
            out["engine_sha256"] = self.engine_meta["engine_sha256"]
            out["engine_built_on"] = self.engine_meta["engine_built_on"]
        return out

    def _maybe_install_gpu_preprocess(self) -> None:
        if not self.gpu_preprocess or self._gpu_preprocess_installed:
            return
        if getattr(self.model, "predictor", None) is None:
            return
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        if str(runtime) not in sys.path:
            sys.path.insert(0, str(runtime))
        from speedups import install_gpu_preprocess

        install_gpu_preprocess(self.model)
        self._gpu_preprocess_installed = True

    def predict(self, bgr: np.ndarray) -> list[tuple]:
        self._maybe_install_gpu_preprocess()
        t0 = time.perf_counter()
        res = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            half=self.half,
            device=self.device,
            verbose=False,
        )[0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self._maybe_install_gpu_preprocess()
        out: list[tuple] = []
        if res.boxes is None or not len(res.boxes):
            return out
        polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
        for box, k, poly in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), polys):
            if poly is None or len(poly) < 3:
                continue
            label = res.names[int(k)]
            pts = [[float(px), float(py)] for px, py in poly]
            out.append((label, [float(v) for v in box], pts))
        return out


def reject_mask_result_for_seg_detector(detector_model_id: str, mask_result: Path | None) -> None:
    if mask_result is None:
        return
    if str(detector_model_id).endswith("-seg"):
        raise SystemExit(
            "--mask-result is only allowed when the detector task is detect "
            f"(got seg detector {detector_model_id!r}; keep its own masks)"
        )
