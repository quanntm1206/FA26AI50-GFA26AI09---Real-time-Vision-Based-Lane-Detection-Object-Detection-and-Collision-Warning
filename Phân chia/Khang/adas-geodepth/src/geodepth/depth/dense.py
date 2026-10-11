"""Dense-depth baseline: median metric depth inside the (core of the) 2D box, read from a cached depth map."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import REGISTRY, register


def box_depth_median(depth: np.ndarray, box_xyxy, image_wh, core_frac: float) -> float:
    """Median of valid depth in the central `core_frac` of the box, after scaling the box to the depth-map size."""
    dh, dw = depth.shape[:2]
    sx, sy = dw / float(image_wh[0]), dh / float(image_wh[1])
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * core_frac / 2, (y2 - y1) * core_frac / 2
    xa, xb = int(np.floor((cx - hw) * sx)), int(np.ceil((cx + hw) * sx))
    ya, yb = int(np.floor((cy - hh) * sy)), int(np.ceil((cy + hh) * sy))
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, dw), min(yb, dh)
    if xb <= xa or yb <= ya:
        return float("nan")
    patch = depth[ya:yb, xa:xb].astype(np.float64)
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else float("nan")


@register("dav2_box_median")
class DenseBoxMedian:
    def __init__(self, cache_run: str, core_frac: float = 0.5, rel_sigma: float = 0.2) -> None:
        self.cache = Path(cache_run)
        self.core_frac, self.rel_sigma = core_frac, rel_sigma
        meta = self.cache / "meta.json"
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}

    def fit(self, rows):
        pass

    def predict(self, rows):
        z = np.full(len(rows), np.nan)
        current_id, current = None, None  # keep one depth map in memory
        for i, r in enumerate(rows):
            if r["sample_id"] != current_id:
                current_id = r["sample_id"]
                p = self.cache / f"{current_id}.npy"
                current = np.load(p) if p.exists() else None
            if current is not None:
                z[i] = box_depth_median(current, r["bbox_xyxy"], (r["img_w"], r["img_h"]), self.core_frac)
        return z, z * self.rel_sigma

    def state(self):
        return {"cache": self.cache.name, "core_frac": self.core_frac, **self.meta}


REGISTRY["dense_box_median"] = DenseBoxMedian
