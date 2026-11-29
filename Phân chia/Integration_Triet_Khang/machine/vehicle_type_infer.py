"""Runtime vehicle body type for car/truck detections (VTC-01 v2) -> the optional `vehicle_type` field of track_frame_v1.

    vt = VehicleTypeClassifier(car_result=<result_yolo11s-cls-car_seed17.json>, truck_result=<..._truck_...json>, device="0")
    fields = vt.classify_frame(bgr_image, [(detector_label, [x1, y1, x2, y2]), ...])   # list of dict | None, same order

    # Track-level voting (default in export / runtimes via --vt-mode track):
    voter = VehicleTypeTrackVoter(vt)
    fields = voter.classify_frame(bgr_image, [(label, box, track_id), ...])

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


def resolve_engine(engine_path: Path, *, protocol_imgsz: int) -> dict:
    """Validate TensorRT engine + sidecar ``<engine>.json``; return manifest fields.

    Refuses if sidecar imgsz != protocol_imgsz (engines must be exported at protocol size).
    """
    engine_path = Path(engine_path)
    if not engine_path.is_file():
        raise SystemExit(f"engine not found: {engine_path}")
    sidecar_path = Path(str(engine_path) + ".json")
    if not sidecar_path.is_file():
        raise SystemExit(f"engine sidecar missing: {sidecar_path}")
    side = json.loads(sidecar_path.read_text(encoding="utf-8"))
    imgsz = int(side.get("imgsz", -1))
    if imgsz != int(protocol_imgsz):
        raise SystemExit(
            f"engine imgsz {imgsz} != protocol imgsz {protocol_imgsz} (sidecar {sidecar_path})"
        )
    return {
        "engine_sha256": sha256(engine_path),
        "engine_built_on": {
            "gpu": side.get("gpu_name"),
            "tensorrt": side.get("tensorrt_version"),
        },
        "engine_path": str(engine_path),
        "sidecar": side,
    }


def load_yolo_weights(result_json: Path, r: dict, *, engine: Path | None = None, protocol_imgsz: int = 960):
    """Load YOLO from .pt (sha-checked) or optional TensorRT .engine; still use result JSON for model_id/sha."""
    from ultralytics import YOLO

    model_id = r["model"]
    task = "segment" if str(model_id).endswith("-seg") else "detect"
    engine_meta = None
    if engine is not None:
        engine_meta = resolve_engine(Path(engine), protocol_imgsz=protocol_imgsz)
        model = YOLO(str(engine), task=task)
    else:
        weights = resolve_weights(result_json, r)
        model = YOLO(str(weights))
    return model, model_id, task, engine_meta


class VehicleTypeClassifier:
    def __init__(self, car_result: Path, truck_result: Path, device: str = "0", thresholds: Path = THRESHOLDS_FILE, half: bool = True):
        from ultralytics import YOLO
        self.thr, self.device, self.half, self.models = load_thresholds(thresholds), device, bool(half), {}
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
            for i, r in zip(idx, model.predict(crops, imgsz=VTP["train"]["imgsz"], device=self.device, half=self.half, verbose=False)):
                label, box = dets[i]
                out[i] = decide(label, box[3] - box[1], model.names[int(r.probs.top1)], float(r.probs.top1conf), self.thr, model_id)
        return out


class VehicleTypeTrackVoter:
    """Per-track aggregation of vehicle_type decisions (fail-closed; same field contract as per-frame)."""

    track_aware = True

    def __init__(
        self,
        classifier: VehicleTypeClassifier,
        *,
        classify_every: int = 5,
        stable_after: int = 3,
        forget_after: int = 60,
    ):
        self.classifier = classifier
        self.classify_every = int(classify_every)
        self.stable_after = int(stable_after)
        self.forget_after = int(forget_after)
        self._frame_i = 0
        self._tracks: dict[str, dict] = {}

    def reset(self) -> None:
        """Forget all per-track votes (used after runtime warm-up)."""
        self._frame_i = 0
        self._tracks.clear()

    def params(self) -> dict:
        return {
            "mode": "track",
            "classify_every": self.classify_every,
            "stable_after": self.stable_after,
            "forget_after": self.forget_after,
            "half": bool(getattr(self.classifier, "half", True)),
        }

    def _aggregate(self, st: dict) -> dict | None:
        decisions = st["decisions"]
        if not decisions:
            return None
        sums: dict[str, float] = {}
        confs: dict[str, list[float]] = {}
        for lab, conf in decisions:
            sums[lab] = sums.get(lab, 0.0) + float(conf)
            confs.setdefault(lab, []).append(float(conf))
        best = max(sums, key=sums.get)
        mean_conf = sum(confs[best]) / len(confs[best])
        return {"label": best, "confidence": round(mean_conf, 4), "model_id": st["model_id"]}

    def _maybe_stable(self, st: dict) -> None:
        if len(st["decisions"]) < self.stable_after:
            return
        recent = st["decisions"][-self.stable_after :]
        if len({lab for lab, _ in recent}) == 1:
            st["stable"] = True

    def classify_frame(
        self, img: np.ndarray, dets: list[tuple[str, list[float], str | None]]
    ) -> list[dict | None]:
        """dets = (detector_label, bbox_xyxy, track_id). track_id None -> per-frame decide (unchanged)."""
        self._frame_i += 1
        for tid in [t for t, st in self._tracks.items() if self._frame_i - st["last_seen"] > self.forget_after]:
            del self._tracks[tid]

        out: list[dict | None] = [None] * len(dets)
        no_tid_idx: list[int] = []
        no_tid_pairs: list[tuple[str, list[float]]] = []
        need_idx: list[int] = []
        need_pairs: list[tuple[str, list[float]]] = []

        for i, (label, box, tid) in enumerate(dets):
            if HEAD_OF.get(label) is None:
                continue
            if tid is None:
                no_tid_idx.append(i)
                no_tid_pairs.append((label, box))
                continue
            st = self._tracks.get(tid)
            if st is None:
                st = {
                    "detector_label": label,
                    "decisions": [],
                    "last_classify_at": None,
                    "appearances": 0,
                    "last_seen": self._frame_i,
                    "stable": False,
                    "model_id": None,
                }
                self._tracks[tid] = st
            st["last_seen"] = self._frame_i
            st["appearances"] += 1
            if st["detector_label"] != label:
                st["detector_label"] = label
                st["decisions"] = []
                st["stable"] = False
                st["last_classify_at"] = None
                st["model_id"] = None
            should = False
            if not st["stable"]:
                if st["last_classify_at"] is None:
                    should = True
                elif st["appearances"] - st["last_classify_at"] >= self.classify_every:
                    should = True
            if should:
                need_idx.append(i)
                need_pairs.append((label, box))

        if need_pairs:
            fields = self.classifier.classify_frame(img, need_pairs)
            for i, f in zip(need_idx, fields):
                tid = dets[i][2]
                assert tid is not None
                st = self._tracks[tid]
                st["last_classify_at"] = st["appearances"]
                if f is not None:
                    st["decisions"].append((f["label"], float(f["confidence"])))
                    st["model_id"] = f["model_id"]
                    self._maybe_stable(st)

        if no_tid_pairs:
            for i, f in zip(no_tid_idx, self.classifier.classify_frame(img, no_tid_pairs)):
                out[i] = f

        for i, (label, box, tid) in enumerate(dets):
            if tid is None or HEAD_OF.get(label) is None:
                continue
            out[i] = self._aggregate(self._tracks[tid])
        return out

