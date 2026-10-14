"""Python port of Android RangeSizePrior (phone size-prior range estimator).

Matches:
  apps/android/.../proto/RangeSizePrior.kt

Offline research replica only — not a safety system.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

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
    def __init__(
        self,
        classes: Mapping[str, ClassSizePrior],
        vehicle_types: Mapping[str, ClassSizePrior] | None = None,
        *,
        prior_json: Mapping[str, Any] | None = None,
    ) -> None:
        if not classes:
            raise ValueError("size prior classes empty after parse")
        self._classes = dict(classes)
        self._vehicle_types = dict(vehicle_types or {})
        self._prior_json = dict(prior_json) if prior_json is not None else None

    @classmethod
    def from_json(cls, text: str) -> RangeSizePrior:
        root = json.loads(text)
        return cls.from_dict(root)

    @staticmethod
    def _parse_size_map(raw: Any) -> dict[str, ClassSizePrior]:
        out: dict[str, ClassSizePrior] = {}
        if not isinstance(raw, Mapping):
            return out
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
            out[str(name)] = ClassSizePrior(h, s)
        return out

    @classmethod
    def from_dict(cls, root: Mapping[str, Any]) -> RangeSizePrior:
        classes = cls._parse_size_map(root.get("classes") or {})
        vehicle_types = cls._parse_size_map(root.get("vehicle_types") or {})
        return cls(classes, vehicle_types, prior_json=root)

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

    def estimate_with_type(
        self,
        class_name: str,
        box_height_px: float,
        fy: float,
        vehicle_type: tuple[str, float] | Mapping[str, Any] | None = None,
        bumper_offset_m: float = 1.6,
        *,
        box_xyxy: Sequence[float] | None = None,
        image_wh: Sequence[float] | None = None,
        min_box_height_px: float = 48.0,
    ) -> RangeEstimate | None:
        """E11 estimateWithType: geodepth height-prior mixture then similar-triangles range."""
        if box_height_px <= 1.0:
            return None
        key = _ALIASES.get(class_name, class_name)
        if self.prior_for(key) is None:
            return None
        if box_xyxy is None:
            # synthetic / no geometry: treat as non-edge box of given height
            box_xyxy = [10.0, 10.0, 10.0 + max(box_height_px, 1.0), 10.0 + float(box_height_px)]
        if image_wh is None:
            image_wh = (10000.0, 10000.0)
        prior_json = self._prior_json
        if prior_json is None:
            prior_json = {
                "classes": {k: {"height_m": v.height_m, "sigma_m": v.sigma_m} for k, v in self._classes.items()},
                "vehicle_types": {
                    k: {"height_m": v.height_m, "sigma_m": v.sigma_m} for k, v in self._vehicle_types.items()
                },
            }
        from adas_baselines.app.vehicle_type import height_prior_with_type

        mu, sd, _ = height_prior_with_type(
            prior_json,
            key,
            box_xyxy,
            image_wh,
            vehicle_type,
            min_box_px=min_box_height_px,
        )
        range_cam = float(fy) * float(mu) / float(box_height_px)
        range_m = max(0.0, range_cam - float(bumper_offset_m))
        sigma = range_cam * math.sqrt((float(sd) / float(mu)) ** 2 + (2.0 / float(box_height_px)) ** 2)
        return RangeEstimate(range_m, sigma)
