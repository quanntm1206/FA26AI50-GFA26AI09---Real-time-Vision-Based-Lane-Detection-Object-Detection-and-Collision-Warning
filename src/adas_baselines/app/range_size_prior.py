"""Python port of Android RangeSizePrior (phone size-prior range estimator).

Matches:
  apps/android/.../proto/RangeSizePrior.kt

Offline research replica only — not a safety system.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

REF_FY = 2663.16
REF_WIDTH = 4000.0

_ALIASES = {
    "pedestrian": "person",
    "rider": "person",
}


@dataclass(frozen=True, slots=True)
class ClassSizePrior:
    height_m: float
    sigma_m: float


@dataclass(frozen=True, slots=True)
class RangeEstimate:
    range_m: float
    sigma_m: float


class RangeSizePrior:
    def __init__(self, classes: Mapping[str, ClassSizePrior]) -> None:
        if not classes:
            raise ValueError("size prior classes empty after parse")
        self._classes = dict(classes)

    @classmethod
    def from_json(cls, text: str) -> RangeSizePrior:
        root = json.loads(text)
        return cls.from_dict(root)

    @classmethod
    def from_dict(cls, root: Mapping[str, Any]) -> RangeSizePrior:
        raw = root.get("classes") or {}
        classes: dict[str, ClassSizePrior] = {}
        for name, o in raw.items():
            if not isinstance(o, Mapping):
                continue
            height = o.get("height_m")
            sigma = o.get("sigma_m")
            if height is None or sigma is None:
                continue
            try:
                h = float(height)
                s = float(sigma)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(h) or not math.isfinite(s) or h <= 0.0 or s <= 0.0:
                continue
            classes[str(name)] = ClassSizePrior(h, s)
        return cls(classes)

    @classmethod
    def from_path(cls, path: Any) -> RangeSizePrior:
        from pathlib import Path

        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def fy_for_frame_width(frame_width: int, override_fy: float | None = None) -> float:
        if override_fy is not None and override_fy > 0.0:
            return float(override_fy)
        return REF_FY * (float(frame_width) / REF_WIDTH)

    def prior_for(self, class_name: str) -> ClassSizePrior | None:
        key = _ALIASES.get(class_name, class_name)
        return self._classes.get(key) or self._classes.get(class_name)

    def estimate(
        self,
        class_name: str,
        box_height_px: float,
        fy: float,
        bumper_offset_m: float = 1.6,
    ) -> RangeEstimate | None:
        if box_height_px <= 1.0:
            return None
        prior = self.prior_for(class_name)
        if prior is None:
            return None
        range_cam = float(fy) * prior.height_m / float(box_height_px)
        range_m = max(0.0, range_cam - float(bumper_offset_m))
        sigma = range_cam * math.sqrt(
            (prior.sigma_m / prior.height_m) ** 2 + (2.0 / float(box_height_px)) ** 2
        )
        return RangeEstimate(range_m, sigma)
