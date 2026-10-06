"""Runtime vehicle body type for car/truck detections (VTC-01 v2) -> the optional `vehicle_type` field of track_frame_v1.

    vt = VehicleTypeClassifier(car_result=<result_yolo11s-cls-car_seed17.json>, truck_result=<..._truck_...json>, device="0")
    fields = vt.classify_frame(bgr_image, [(detector_label, [x1, y1, x2, y2]), ...])   # list of dict | None, same order

Rules (protocol/vehicle_type_protocol_v1.json + protocol/vehicle_type_inference_v1.json):
  * output_label_map merges head classes for the size prior (truck: single_unit_truck + articulated_truck -> heavy_truck)
  * a detection is classified ONLY by the head of its detector class (car -> car head, truck -> truck head); others -> None
  * boxes lower than min_box_height_px, or a top-1 confidence below min_confidence[head], -> None (fusion then uses the
    class-level size prior); None is an honest "unknown", never a guess
  * weights are verified against the best_pt.sha256 recorded in the result JSON before use
Crop = the training recipe (8 % margin, longer side <= 320 px).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
VTP = json.loads((PKG / "protocol" / "vehicle_type_protocol_v1.json").read_text(encoding="utf-8"))
THRESHOLDS_FILE = PKG / "protocol" / "vehicle_type_inference_v1.json"
HEAD_OF = {c: h for h, spec in VTP["heads"].items() for c in spec["applies_to_detector_classes"]}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_thresholds(path: Path = THRESHOLDS_FILE) -> dict:
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    if t.get("status") != "chosen":
        raise SystemExit(f"{path}: thresholds not chosen yet (status {t.get('status')})")
    return t


def decide(detector_label: str, box_h: float, top1: str, conf: float, thr: dict, model_id: str) -> dict | None:
    """Pure gating rule (unit-tested): the vehicle_type field for one detection, or None."""
    head = HEAD_OF.get(detector_label)
    if head is None or box_h < thr["min_box_height_px"] or conf < thr["min_confidence"][head]:
        return None
    if top1 not in VTP["heads"][head]["classes"]:
        raise ValueError(f"{top1!r} is not a {head} head class")
    label = thr.get("output_label_map", {}).get(head, {}).get(top1, top1)  # e.g. box truck / semi seen from behind -> heavy_truck
    return {"label": label, "confidence": round(float(conf), 4), "model_id": model_id}


def allowed_labels(head: str, thr: dict) -> set[str]:
    """Labels a head may emit at runtime: its classes after output_label_map."""
    m = thr.get("output_label_map", {}).get(head, {})
    return {m.get(c, c) for c in VTP["heads"][head]["classes"]}


def crop(img: np.ndarray, box) -> np.ndarray | None:
    import cv2
    x1, y1, x2, y2 = (float(v) for v in box)
    mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.08
    h, w = img.shape[:2]
    c = img[int(max(0, y1 - my)):int(min(h, y2 + my)), int(max(0, x1 - mx)):int(min(w, x2 + mx))]
    if c.size == 0 or min(c.shape[:2]) < 8:
        return None
    s = 320 / max(c.shape[:2])
    return cv2.resize(c, (round(c.shape[1] * s), round(c.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else c


def resolve_weights(result_json: Path, r: dict) -> Path:
    """best.pt at the path recorded in the result JSON, else '<model>_best.pt' next to the JSON (handoff packages);
    either way its sha256 must equal the recorded one."""
    for w in (Path(r["best_pt"]["path"]), Path(result_json).parent / f"{r['model']}_best.pt"):
        if w.is_file():
            if sha256(w) != r["best_pt"]["sha256"]:
                raise SystemExit(f"{w}: sha256 != {result_json} best_pt.sha256")
            return w
    raise SystemExit(f"best.pt for {r['model']} not found (recorded path or {r['model']}_best.pt next to {result_json})")


class VehicleTypeClassifier:
    def __init__(self, car_result: Path, truck_result: Path, device: str = "0", thresholds: Path = THRESHOLDS_FILE):
        from ultralytics import YOLO
        self.thr, self.device, self.models = load_thresholds(thresholds), device, {}
        for head, path in (("car", car_result), ("truck", truck_result)):
            r = json.loads(Path(path).read_text(encoding="utf-8"))
            if r.get("schema") != "vehicle-type-result-v2" or r.get("head") != head:
                raise SystemExit(f"{path}: not a vehicle-type-result-v2 {head} head")
            w = resolve_weights(Path(path), r)
            self.models[head] = (YOLO(str(w)), r["model"])

    def classify_frame(self, img: np.ndarray, dets: list[tuple[str, list[float]]]) -> list[dict | None]:
        out: list[dict | None] = [None] * len(dets)
        for head, (model, model_id) in self.models.items():
            idx, crops = [], []
            for i, (label, box) in enumerate(dets):
                if HEAD_OF.get(label) == head and box[3] - box[1] >= self.thr["min_box_height_px"]:
                    c = crop(img, box)
                    if c is not None:
                        idx.append(i)
                        crops.append(c)
            if not crops:
                continue
            for i, r in zip(idx, model.predict(crops, imgsz=VTP["train"]["imgsz"], device=self.device, verbose=False)):
                label, box = dets[i]
                out[i] = decide(label, box[3] - box[1], model.names[int(r.probs.top1)], float(r.probs.top1conf), self.thr, model_id)
        return out
