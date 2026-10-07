"""Second-stage vehicle body-type classifier (handoff yolo11s-cls heads), returning full probability vectors.

Crop/inference settings mirror the handoff runtime (machine/vehicle_type_infer.py): 8 % box padding, imgsz 224.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HEADS = {
    "car": ["low", "minibus_van", "pickup", "tall"],
    "truck": ["articulated_truck", "pickup", "single_unit_truck", "work_van"],
}
RUNTIME_LABEL_MAP = {"articulated_truck": "heavy_truck", "single_unit_truck": "heavy_truck"}
CROP_PAD_FRAC = 0.08
IMGSZ = 224


def crop_box(image: np.ndarray, box, pad_frac: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    xa, ya = max(0, int(x1 - px)), max(0, int(y1 - py))
    xb, yb = min(w, int(x2 + px)), min(h, int(y2 + py))
    if xb <= xa or yb <= ya:
        return image[0:0, 0:0]
    return image[ya:yb, xa:xb]


class VehicleTypeClassifier:
    def __init__(self, weights: dict[str, Path], device: str = "cuda:0", min_box_height_px: float = 48) -> None:
        from ultralytics import YOLO

        self.models = {head: YOLO(str(path)) for head, path in weights.items()}
        for head, model in self.models.items():
            names = [model.names[i] for i in sorted(model.names)]
            if names != HEADS[head]:
                raise ValueError(f"{head} head class order {names} != {HEADS[head]}")
        self.device = device
        self.min_box_height_px = min_box_height_px

    def classify(self, image_bgr: np.ndarray, boxes, heads) -> list[dict[str, float] | None]:
        out: list[dict[str, float] | None] = [None] * len(boxes)
        for head, labels in HEADS.items():
            idx = [i for i, (b, hd) in enumerate(zip(boxes, heads))
                   if hd == head and (b[3] - b[1]) >= self.min_box_height_px]
            keep = [(i, c) for i in idx if (c := crop_box(image_bgr, boxes[i], CROP_PAD_FRAC)).size and min(c.shape[:2]) >= 8]
            if not keep:
                continue
            results = self.models[head]([c for _, c in keep], imgsz=IMGSZ, verbose=False, device=self.device)
            for (i, _), res in zip(keep, results):
                data = res.probs.data
                p = np.asarray(data.cpu() if hasattr(data, "cpu") else data, dtype=float).ravel()
                p = p / p.sum()
                out[i] = {lab: float(v) for lab, v in zip(labels, p)}
        return out

# handoff protocol/vehicle_type_inference_v1.json (frozen): applied by the runtime before a type reaches fusion
RUNTIME_MIN_BOX_HEIGHT_PX = 48
RUNTIME_MIN_CONFIDENCE = {"car": 0.7, "truck": 0.6}


def runtime_vehicle_type(probs: dict[str, float] | None, head: str | None, box_h: float, model_id: str = "") -> dict | None:
    """Top-1 label as the handoff runtime emits it (track_frame vehicle_type), or None when unsure."""
    if not probs or head not in RUNTIME_MIN_CONFIDENCE or box_h < RUNTIME_MIN_BOX_HEIGHT_PX:
        return None
    label = max(probs, key=probs.get)
    if probs[label] < RUNTIME_MIN_CONFIDENCE[head]:
        return None
    return {"label": RUNTIME_LABEL_MAP.get(label, label), "confidence": float(probs[label]), "model_id": model_id}
