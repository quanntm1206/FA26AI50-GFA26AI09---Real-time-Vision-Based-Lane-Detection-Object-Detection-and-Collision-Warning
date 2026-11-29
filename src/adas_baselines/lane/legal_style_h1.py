"""Research-only local-background H1 for lane marking appearance.

Thresholds were fixed from Town04 development diagnostics. This sidecar does
not modify frozen H0, lane geometry, APK warnings, or legal interpretation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import cv2
import numpy as np


SAMPLE_COUNT = 64
PATCH_RADIUS_PX = 2
BACKGROUND_OFFSET_PX = 10.0
PRESENT_LIGHTNESS_CONTRAST = 10.0
YELLOW_B_CONTRAST = 3.0
SOLID_MIN_OCCUPANCY = 0.65
DASHED_MIN_OCCUPANCY = 0.12
DASHED_MAX_OCCUPANCY = 0.48
DASHED_MIN_TRANSITIONS = 3
MIN_VALID_SAMPLE_RATIO = 0.65
MIN_PRESENT_SAMPLES = 8


@dataclass(frozen=True, slots=True)
class H1StyleResult:
    style: str
    color: str
    multiplicity: str
    reason: str | None
    valid_sample_count: int
    occupancy_ratio: float | None
    transition_count: int
    median_present_yellow_contrast: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _unknown(reason: str) -> H1StyleResult:
    return H1StyleResult("unknown", "unknown", "unknown", reason, 0, None, 0, None)


def _resample(points: Sequence[Sequence[float]]) -> np.ndarray | None:
    try:
        values = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        return None
    segments = np.linalg.norm(np.diff(values, axis=0), axis=1)
    total = float(segments.sum())
    if not math.isfinite(total) or total <= 1e-9:
        return None
    cumulative = np.concatenate(([0.0], np.cumsum(segments)))
    targets = np.linspace(0.0, total, SAMPLE_COUNT)
    return np.column_stack((np.interp(targets, cumulative, values[:, 0]),
                            np.interp(targets, cumulative, values[:, 1])))


def _patch_mean(lab: np.ndarray, x: float, y: float) -> np.ndarray | None:
    height, width = lab.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    r = PATCH_RADIUS_PX
    if xi - r < 0 or xi + r >= width or yi - r < 0 or yi + r >= height:
        return None
    return lab[yi-r:yi+r+1, xi-r:xi+r+1].mean(axis=(0, 1))


def classify_lane_style_h1(image: np.ndarray, points: Sequence[Sequence[float]] | None) -> H1StyleResult:
    """Return unknown when polyline, visibility or local contrast is insufficient.

    Single/double marking multiplicity is intentionally not inferred.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return _unknown("invalid_image")
    samples = _resample(points) if points is not None else None
    if samples is None:
        return _unknown("polyline_unavailable")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    contrast = []
    for i, (x, y) in enumerate(samples):
        a = samples[max(0, i - 2)]
        b = samples[min(SAMPLE_COUNT - 1, i + 2)]
        tangent = b - a
        length = float(np.linalg.norm(tangent))
        if length <= 1e-9:
            continue
        normal = np.array((-tangent[1], tangent[0])) / length
        center = _patch_mean(lab, x, y)
        first = _patch_mean(lab, x - BACKGROUND_OFFSET_PX * normal[0],
                            y - BACKGROUND_OFFSET_PX * normal[1])
        second = _patch_mean(lab, x + BACKGROUND_OFFSET_PX * normal[0],
                             y + BACKGROUND_OFFSET_PX * normal[1])
        if center is None or first is None or second is None:
            continue
        background = (first + second) / 2
        contrast.append((center[0] - background[0], center[2] - background[2]))
    valid = len(contrast)
    if valid < SAMPLE_COUNT * MIN_VALID_SAMPLE_RATIO:
        return H1StyleResult("unknown", "unknown", "unknown", "insufficient_visibility",
                             valid, None, 0, None)
    features = np.asarray(contrast, dtype=np.float64)
    present = features[:, 0] > PRESENT_LIGHTNESS_CONTRAST
    occupied = int(present.sum())
    occupancy = occupied / valid
    transitions = int(np.count_nonzero(np.diff(present.astype(np.int8))))
    if occupied < MIN_PRESENT_SAMPLES:
        return H1StyleResult("unknown", "unknown", "unknown", "insufficient_marking_contrast",
                             valid, round(occupancy, 6), transitions, None)
    yellow_contrast = float(np.median(features[present, 1]))
    color = "yellow" if yellow_contrast > YELLOW_B_CONTRAST else "white"
    if occupancy >= SOLID_MIN_OCCUPANCY:
        style, reason = "solid", None
    elif DASHED_MIN_OCCUPANCY <= occupancy <= DASHED_MAX_OCCUPANCY and transitions >= DASHED_MIN_TRANSITIONS:
        style, reason = "dashed", None
    else:
        style, reason = "unknown", "ambiguous_run_pattern"
    return H1StyleResult(style, color, "unknown", reason, valid,
                         round(occupancy, 6), transitions, round(yellow_contrast, 6))


__all__ = ["H1StyleResult", "classify_lane_style_h1"]
