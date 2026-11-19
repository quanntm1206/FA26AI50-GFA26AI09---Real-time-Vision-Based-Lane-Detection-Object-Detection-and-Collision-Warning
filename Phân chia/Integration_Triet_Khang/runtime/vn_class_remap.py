"""Fixed VN class remap for one frame. Thresholds are not tunable."""
from __future__ import annotations

_TWO_WHEEL = ("motorcycle", "bicycle")


def _containment(inner: list, outer: list) -> float:
    """Fraction of ``inner`` area that lies inside ``outer``."""
    ix = max(0.0, min(float(inner[2]), float(outer[2])) - max(float(inner[0]), float(outer[0])))
    iy = max(0.0, min(float(inner[3]), float(outer[3])) - max(float(inner[1]), float(outer[1])))
    area = max(1e-9, (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1])))
    return (ix * iy) / area


def vn_class_remap(dets: list[dict], *, bicycle_to_motorcycle: bool = True) -> tuple[list[dict], dict]:
    """Return remapped detections for one frame and the two counters.

    1. A ``pedestrian`` whose box area is >= 50% inside some original ``motorcycle`` or
       ``bicycle`` box of this same frame becomes ``rider``.
    2. When ``bicycle_to_motorcycle`` is true (the default), a ``bicycle`` whose height
       (y2 - y1) is >= 40 px becomes ``motorcycle``. False keeps the bicycle label
       (rider-only: step 1 still sees the original bicycle boxes).

    Step 1 reads labels and boxes from the input, before step 2. Every other field is
    kept. Changed detections gain ``remapped_from``. The input list is not mutated.
    """
    original = [dict(d) for d in dets]
    two_wheel = [list(d["xyxy"]) for d in original if d.get("label") in _TWO_WHEEL]
    n_rider = 0
    n_moto = 0
    out: list[dict] = []
    for src in original:
        det = dict(src)
        xyxy = list(det.get("xyxy") or [0, 0, 0, 0])
        label = det.get("label")
        if label == "pedestrian" and any(_containment(xyxy, box) >= 0.5 for box in two_wheel):
            det["label"] = "rider"
            det["remapped_from"] = "pedestrian"
            n_rider += 1
        elif bicycle_to_motorcycle and label == "bicycle" and float(xyxy[3]) - float(xyxy[1]) >= 40.0:
            det["label"] = "motorcycle"
            det["remapped_from"] = "bicycle"
            n_moto += 1
        out.append(det)
    return out, {"pedestrian_to_rider": n_rider, "bicycle_to_motorcycle": n_moto}
