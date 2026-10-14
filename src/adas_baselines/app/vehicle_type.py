"""Phone vehicle-type classifier replica (crop_v1 + ONNX heads + track voter + height prior).

Bit-compatible with Android VehicleTypeClassifier / VehicleTypeTrackVoter / estimateWithType
(E11 / phone_vehicle_type_protocol_v1). Offline research replica — not a safety system.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    from geodepth.depth.residual import EDGE_PX as _EDGE_PX
except ImportError:  # unit tests / no geodepth on path
    _EDGE_PX = 2.0

EDGE_PX = float(_EDGE_PX)

HEAD_OF = {"car": "car", "truck": "truck"}
HEAD_CLASSES: dict[str, list[str]] = {
    "car": ["low", "minibus_van", "pickup", "tall"],
    "truck": ["articulated_truck", "pickup", "single_unit_truck", "work_van"],
}
TYPE_LABELS_FOR_CLASS = {
    "car": {"low", "tall", "pickup", "minibus_van"},
    "truck": {"work_van", "heavy_truck"},
}
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "min_box_height_px": 48,
    "min_confidence": {"car": 0.7, "truck": 0.6},
    "output_label_map": {
        "truck": {
            "single_unit_truck": "heavy_truck",
            "articulated_truck": "heavy_truck",
        }
    },
}
IMGSZ = 224
MARGIN = 0.08
MIN_CROP_SIDE = 8
SOFTMAX_SUM_TOL = 1e-3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thresholds_from_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "min_box_height_px": int(manifest.get("min_box_height_px", DEFAULT_THRESHOLDS["min_box_height_px"])),
        "min_confidence": dict(manifest.get("min_confidence") or DEFAULT_THRESHOLDS["min_confidence"]),
        "output_label_map": dict(manifest.get("output_label_map") or DEFAULT_THRESHOLDS["output_label_map"]),
    }


def decide(
    detector_label: str,
    box_h: float,
    top1: str,
    conf: float,
    thr: Mapping[str, Any] | None = None,
    model_id: str = "vehicle_type",
) -> dict[str, Any] | None:
    """Pure gating rule matching Integration vehicle_type_infer.decide."""
    thr = thr or DEFAULT_THRESHOLDS
    head = HEAD_OF.get(detector_label)
    if head is None or box_h < float(thr["min_box_height_px"]) or conf < float(thr["min_confidence"][head]):
        return None
    classes = HEAD_CLASSES[head]
    if top1 not in classes:
        raise ValueError(f"{top1!r} is not a {head} head class")
    label = thr.get("output_label_map", {}).get(head, {}).get(top1, top1)
    return {"label": label, "confidence": round(float(conf), 4), "model_id": model_id}


def touches_edge(box: Sequence[float], image_wh: Sequence[float], edge_px: float = EDGE_PX) -> bool:
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = float(image_wh[0]), float(image_wh[1])
    return x1 <= edge_px or y1 <= edge_px or x2 >= w - edge_px or y2 >= h - edge_px


def bilinear_resize(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Bilinear resize with half-pixel centres; no antialias. src = (dst+0.5)/scale - 0.5."""
    if new_w < 1 or new_h < 1:
        raise ValueError("new size must be positive")
    src = np.asarray(img)
    h, w = src.shape[:2]
    if (w, h) == (new_w, new_h):
        return src.copy()
    scale_x = new_w / float(w)
    scale_y = new_h / float(h)
    dst_x = np.arange(new_w, dtype=np.float64)
    dst_y = np.arange(new_h, dtype=np.float64)
    src_x = (dst_x + 0.5) / scale_x - 0.5
    src_y = (dst_y + 0.5) / scale_y - 0.5
    src_x = np.clip(src_x, 0.0, w - 1.0)
    src_y = np.clip(src_y, 0.0, h - 1.0)

    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = src_x - x0
    wy = src_y - y0

    src_f = src.astype(np.float64, copy=False)
    yy0, xx0 = np.meshgrid(y0, x0, indexing="ij")
    yy1, xx1 = np.meshgrid(y1, x1, indexing="ij")
    yy0b, xx1b = np.meshgrid(y0, x1, indexing="ij")
    yy1b, xx0b = np.meshgrid(y1, x0, indexing="ij")
    wxe = wx[None, :]
    wye = wy[:, None]
    Ia = src_f[yy0, xx0]
    Ib = src_f[yy0b, xx1b]
    Ic = src_f[yy1b, xx0b]
    Id = src_f[yy1, xx1]
    if src_f.ndim == 2:
        out = (
            Ia * (1.0 - wxe) * (1.0 - wye)
            + Ib * wxe * (1.0 - wye)
            + Ic * (1.0 - wxe) * wye
            + Id * wxe * wye
        )
    else:
        wxe3 = wxe[..., None]
        wye3 = wye[..., None]
        out = (
            Ia * (1.0 - wxe3) * (1.0 - wye3)
            + Ib * wxe3 * (1.0 - wye3)
            + Ic * (1.0 - wxe3) * wye3
            + Id * wxe3 * wye3
        )
    if np.issubdtype(src.dtype, np.integer):
        return np.clip(np.rint(out), 0, 255).astype(src.dtype)
    return out.astype(src.dtype, copy=False)


def crop_v1(img_rgb: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    """Margin crop + shortest-side-224 resize + centre crop 224 (E11 A.2 / phone crop_v1)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    mx = MARGIN * (x2 - x1)
    my = MARGIN * (y2 - y1)
    h, w = img_rgb.shape[:2]
    # Python int() truncation of non-negative floats (floor for >=0)
    r0 = int(max(0.0, y1 - my))
    r1 = int(min(float(h), y2 + my))
    c0 = int(max(0.0, x1 - mx))
    c1 = int(min(float(w), x2 + mx))
    if r1 <= r0 or c1 <= c0:
        return None
    crop = img_rgb[r0:r1, c0:c1]
    ch, cw = crop.shape[:2]
    if crop.size == 0 or min(ch, cw) < MIN_CROP_SIDE:
        return None
    s = IMGSZ / float(min(cw, ch))
    new_w = int(round(cw * s))
    new_h = int(round(ch * s))
    # float resize (no uint8 rounding) — the Kotlin VehicleTypeCropV1 keeps float values too
    resized = bilinear_resize(crop.astype(np.float64), new_w, new_h)
    # centre crop 224x224
    off_x = int(math.floor((new_w - IMGSZ) / 2.0))
    off_y = int(math.floor((new_h - IMGSZ) / 2.0))
    return resized[off_y : off_y + IMGSZ, off_x : off_x + IMGSZ]


def preprocess_crop_v1(crop_rgb: np.ndarray) -> np.ndarray:
    """RGB /255 NCHW float32."""
    arr = np.asarray(crop_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != IMGSZ or arr.shape[1] != IMGSZ:
        raise ValueError(f"expected {IMGSZ}x{IMGSZ}xC crop, got {arr.shape}")
    if arr.shape[2] == 3:
        chw = np.transpose(arr, (2, 0, 1))
    elif arr.shape[0] == 3:
        chw = arr
    else:
        raise ValueError(f"unexpected channel layout {arr.shape}")
    return (chw / 255.0).astype(np.float32)[None, ...]


def maybe_softmax(logits: np.ndarray) -> np.ndarray:
    """If ONNX already outputs probs (nonneg, sum≈1), leave them; else softmax."""
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    s = float(x.sum())
    if np.all(x >= -1e-6) and abs(s - 1.0) <= SOFTMAX_SUM_TOL:
        return (x / s).astype(np.float32) if s > 0 else x.astype(np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)


def height_prior_with_type(
    prior_json: Mapping[str, Any],
    cls: str,
    box: Sequence[float],
    image_wh: Sequence[float],
    vt: Mapping[str, Any] | tuple[str, float] | None,
    *,
    min_box_px: float = 48.0,
    edge_px: float = EDGE_PX,
) -> tuple[float, float, str]:
    """Geodepth FusionEngine._height_prior mixture; returns (mu, sigma, prior_key)."""
    classes = prior_json["classes"]
    if cls not in classes:
        raise KeyError(cls)
    cls_entry = classes[cls]
    if isinstance(vt, tuple):
        label, conf = vt[0], vt[1]
    elif isinstance(vt, Mapping):
        label, conf = vt.get("label"), vt.get("confidence")
    else:
        label, conf = None, None
    box_h = float(box[3]) - float(box[1])
    usable = (
        label in TYPE_LABELS_FOR_CLASS.get(cls, set())
        and label in (prior_json.get("vehicle_types") or {})
        and isinstance(conf, (int, float))
        and math.isfinite(float(conf))
        and 0.0 <= float(conf) <= 1.0
        and box_h >= float(min_box_px)
        and not touches_edge(box, image_wh, edge_px=edge_px)
    )
    if usable:
        t = prior_json["vehicle_types"][label]
        w = float(conf)
        mu = w * float(t["height_m"]) + (1.0 - w) * float(cls_entry["height_m"])
        second = w * (float(t["sigma_m"]) ** 2 + float(t["height_m"]) ** 2) + (1.0 - w) * (
            float(cls_entry["sigma_m"]) ** 2 + float(cls_entry["height_m"]) ** 2
        )
        return mu, math.sqrt(max(second - mu * mu, 1e-12)), f"vehicle_types.{label}"
    return float(cls_entry["height_m"]), float(cls_entry["sigma_m"]), f"classes.{cls}"


@dataclass
class VehicleTypeOnnx:
    """ONNX Runtime CPU sessions per head; crop_v1 + decide."""

    manifest: dict[str, Any]
    sessions: dict[str, Any]
    input_names: dict[str, str]
    classes: dict[str, list[str]]
    thr: dict[str, Any]
    model_ids: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_manifest(cls, manifest_path: Path, models_dir: Path | None = None) -> VehicleTypeOnnx:
        import onnxruntime as ort

        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        root = models_dir or path.parent
        thr = thresholds_from_manifest(manifest)
        sessions: dict[str, Any] = {}
        input_names: dict[str, str] = {}
        classes: dict[str, list[str]] = {}
        model_ids: dict[str, str] = {}
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        for head, spec in (manifest.get("heads") or {}).items():
            onnx_path = root / spec["file"]
            if "sha256" in spec and onnx_path.is_file():
                got = sha256_file(onnx_path)
                if got != spec["sha256"]:
                    raise SystemExit(f"{onnx_path}: sha256 {got} != manifest {spec['sha256']}")
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            sessions[head] = sess
            input_names[head] = sess.get_inputs()[0].name
            classes[head] = list(spec.get("classes") or HEAD_CLASSES[head])
            model_ids[head] = str(spec.get("model_id") or f"vt_{head}")
        return cls(manifest, sessions, input_names, classes, thr, model_ids)

    def infer_probs(self, head: str, crop_rgb: np.ndarray) -> tuple[str, float, np.ndarray]:
        tensor = preprocess_crop_v1(crop_rgb)
        raw = self.sessions[head].run(None, {self.input_names[head]: tensor})[0]
        probs = maybe_softmax(raw)
        names = self.classes[head]
        if len(probs) != len(names):
            raise ValueError(f"{head}: output dim {len(probs)} != n_classes {len(names)}")
        i = int(np.argmax(probs))
        return names[i], float(probs[i]), probs

    def classify_box(
        self,
        img_rgb: np.ndarray,
        box: Sequence[float],
        detector_label: str,
    ) -> dict[str, Any] | None:
        head = HEAD_OF.get(detector_label)
        if head is None or head not in self.sessions:
            return None
        box_h = float(box[3]) - float(box[1])
        if box_h < float(self.thr["min_box_height_px"]):
            return None
        crop = crop_v1(img_rgb, box)
        if crop is None:
            return None
        top1, conf, _ = self.infer_probs(head, crop)
        return decide(detector_label, box_h, top1, conf, self.thr, self.model_ids.get(head, f"vt_{head}"))


ClassifyFn = Callable[[np.ndarray, str, Sequence[float]], dict[str, Any] | None]


class TrackVoter:
    """Port of VehicleTypeTrackVoter (classify first, every 5, stop after 3 agreeing)."""

    track_aware = True

    def __init__(
        self,
        classify_fn: ClassifyFn | VehicleTypeOnnx,
        *,
        classify_every: int = 5,
        stable_after: int = 3,
        forget_after: int = 60,
    ) -> None:
        if isinstance(classify_fn, VehicleTypeOnnx):
            self._classify: ClassifyFn = (
                lambda img, label, box: classify_fn.classify_box(img, box, label)
            )
        else:
            self._classify = classify_fn
        self.classify_every = int(classify_every)
        self.stable_after = int(stable_after)
        self.forget_after = int(forget_after)
        self._frame_i = 0
        self._tracks: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self._frame_i = 0
        self._tracks.clear()

    def _aggregate(self, st: dict[str, Any]) -> dict[str, Any] | None:
        decisions = st["decisions"]
        if not decisions:
            return None
        sums: dict[str, float] = {}
        confs: dict[str, list[float]] = {}
        for lab, conf in decisions:
            sums[lab] = sums.get(lab, 0.0) + float(conf)
            confs.setdefault(lab, []).append(float(conf))
        best = max(sums, key=sums.get)  # type: ignore[arg-type]
        mean_conf = sum(confs[best]) / len(confs[best])
        return {"label": best, "confidence": round(mean_conf, 4), "model_id": st["model_id"]}

    def _maybe_stable(self, st: dict[str, Any]) -> None:
        if len(st["decisions"]) < self.stable_after:
            return
        recent = st["decisions"][-self.stable_after :]
        if len({lab for lab, _ in recent}) == 1:
            st["stable"] = True

    def classify_frame(
        self,
        img: np.ndarray,
        dets: list[tuple[str, Sequence[float], str | None]],
    ) -> list[dict[str, Any] | None]:
        self._frame_i += 1
        for tid in [t for t, st in self._tracks.items() if self._frame_i - st["last_seen"] > self.forget_after]:
            del self._tracks[tid]

        out: list[dict[str, Any] | None] = [None] * len(dets)
        for i, (label, box, tid) in enumerate(dets):
            if HEAD_OF.get(label) is None:
                continue
            if tid is None:
                out[i] = self._classify(img, label, box)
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
                f = self._classify(img, label, box)
                st["last_classify_at"] = st["appearances"]
                if f is not None:
                    st["decisions"].append((f["label"], float(f["confidence"])))
                    st["model_id"] = f["model_id"]
                    self._maybe_stable(st)
            out[i] = self._aggregate(st)
        return out
