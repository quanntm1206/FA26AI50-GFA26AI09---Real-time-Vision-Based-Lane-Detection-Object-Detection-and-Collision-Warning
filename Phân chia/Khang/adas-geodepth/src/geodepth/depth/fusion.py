"""Method C: inverse-variance fusion of a primary range estimate with the ground-contact ray and dense depth."""
from __future__ import annotations

import math

import numpy as np

from .base import build_method, register
from .residual import EDGE_PX

GROUND_SIGMA_PX = 5.0  # contact-point error incl. pitch slack (no IMU)


def inverse_variance(zs, sigmas, *, disagreement_sigma: float = 3.0):
    cues = [(z, s) for z, s in zip(zs, sigmas) if np.isfinite(z) and np.isfinite(s) and z > 0 and s > 0]
    if not cues:
        return math.nan, math.nan, "NO_CUE"
    for i, (za, sa) in enumerate(cues):
        for zb, sb in cues[i + 1:]:
            if abs(za - zb) > disagreement_sigma * math.hypot(sa, sb):
                z, s = min(cues, key=lambda c: c[1])
                return z, s, "CUE_DISAGREEMENT_3SIGMA"
    w = sum(1 / s**2 for _, s in cues)
    return sum(z / s**2 for z, s in cues) / w, math.sqrt(1 / w), "OK"


def ground_contact_z(row, camera_height_m: float = 1.65, sigma_px: float = GROUND_SIGMA_PX):
    """Flat-road ray through the box bottom: Z = fy * H_cam / (y2 - cy); sigma grows ~Z^2 with pixel error."""
    dv = row["bbox_xyxy"][3] - row["cy"]
    if dv <= 1.0:
        return math.nan, math.nan
    z = row["fy"] * camera_height_m / dv
    return z, z * z * sigma_px / (row["fy"] * camera_height_m)


def touches_edge(row) -> bool:
    """Observable truncation proxy: the box touches the image border (bottom edge then is not the ground contact)."""
    x1, y1, x2, y2 = row["bbox_xyxy"]
    return x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= row["img_w"] - EDGE_PX or y2 >= row["img_h"] - EDGE_PX


@register("c_fusion")
class FusedRange:
    def __init__(self, primary: dict, use_ground: bool = True, dense: dict | None = None,
                 camera_height_m: float = 1.65) -> None:
        self.primary = build_method(primary)
        self.dense = build_method(dense) if dense else None
        self.use_ground, self.camera_height_m = use_ground, camera_height_m
        self.reasons: list[str] = []

    def fit(self, rows):
        self.primary.fit(rows)
        if self.dense:
            self.dense.fit(rows)

    def predict(self, rows):
        zp, sp = self.primary.predict(rows)
        nan = np.full(len(rows), np.nan)
        zd, sd = self.dense.predict(rows) if self.dense else (nan, nan)
        z, s, self.reasons = np.full(len(rows), np.nan), np.full(len(rows), np.nan), []
        for i, r in enumerate(rows):
            if self.use_ground and not touches_edge(r):
                zg, sg = ground_contact_z(r, self.camera_height_m)
            else:
                zg, sg = math.nan, math.nan
            z[i], s[i], why = inverse_variance([zp[i], zg, zd[i]], [sp[i], sg, sd[i]])
            self.reasons.append(why)
        return z, s

    def state(self):
        return {"primary": self.primary.state(), "use_ground": self.use_ground, "dense": bool(self.dense),
                "reasons": {k: self.reasons.count(k) for k in set(self.reasons)}}
