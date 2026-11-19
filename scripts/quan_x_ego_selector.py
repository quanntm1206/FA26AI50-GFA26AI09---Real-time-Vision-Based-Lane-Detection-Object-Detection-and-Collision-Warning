"""X image-only ego-boundary candidates; no simulator oracle or warnings."""

from __future__ import annotations

import math

import numpy as np


def coordinates_in_original_image(points: np.ndarray, width: int, height: int) -> bool:
    array = np.asarray(points)
    return bool(array.ndim == 2 and array.shape[1] == 2 and len(array) >= 2
                and np.issubdtype(array.dtype, np.number)
                and np.isfinite(array).all()
                and (array[:, 0] >= 0).all() and (array[:, 0] < width).all()
                and (array[:, 1] >= 0).all() and (array[:, 1] < height).all())


def _anchor_x(points: np.ndarray, anchor_y: float) -> float | None:
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if y0 == y1:
            continue
        if min(y0, y1) <= anchor_y <= max(y0, y1):
            return float(x0 + (anchor_y - y0) * (x1 - x0) / (y1 - y0))
    return None


def select_nearest_center(candidates: list[dict], *, width: int, height: int,
                          anchor_y_fraction: float = .92,
                          ambiguity_margin_px: float = 20) -> dict:
    if (not isinstance(candidates, list) or width < 100 or height < 100
            or not 0 < anchor_y_fraction < 1 or ambiguity_margin_px <= 0):
        raise ValueError("invalid selector inputs")
    anchor_y = anchor_y_fraction * height
    center_x = width / 2
    sides: dict[str, list[tuple[float, int, float]]] = {"left": [], "right": []}
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict) or "pixel_points" not in candidate:
            continue
        points = np.asarray(candidate["pixel_points"])
        if not coordinates_in_original_image(points, width, height):
            continue
        x = _anchor_x(points, anchor_y)
        if x is None or not math.isfinite(x):
            continue
        if x < center_x:
            sides["left"].append((center_x - x, index, x))
        elif x > center_x:
            sides["right"].append((x - center_x, index, x))
    reasons = []
    anchors = {}
    indices = {}
    for side in ("left", "right"):
        options = sorted(sides[side])
        if not options:
            reasons.append("MISSING_" + side.upper())
            continue
        if len(options) > 1 and options[1][0] - options[0][0] < ambiguity_margin_px:
            reasons.append("AMBIGUOUS_" + side.upper())
            continue
        _, index, x = options[0]
        indices[side] = index
        anchors[side] = x
    return {"selected_indices": [indices["left"], indices["right"]]
            if not reasons else [], "anchor_x_px": anchors if not reasons else {},
            "reason_codes": reasons, "warning_enabled": False}


class CausalNearestCenter:
    """Reject discontinuous observations, never hallucinate a missing boundary."""

    def __init__(self, *, max_jump_px: float = 120, max_age_ns: int = 300_000_000):
        self.max_jump_px = max_jump_px
        self.max_age_ns = max_age_ns
        self.last_timestamp_ns: int | None = None
        self.last_anchor_x_px: dict[str, float] | None = None
        self.last_anchor_timestamp_ns: int | None = None

    def select(self, candidates: list[dict], *, timestamp_ns: int,
               width: int, height: int) -> dict:
        if type(timestamp_ns) is not int or timestamp_ns < 0:
            return {"selected_indices": [], "anchor_x_px": {},
                    "reason_codes": ["INVALID_TIMESTAMP"], "warning_enabled": False}
        if self.last_timestamp_ns is not None and timestamp_ns <= self.last_timestamp_ns:
            self.last_timestamp_ns = None
            self.last_anchor_x_px = None
            self.last_anchor_timestamp_ns = None
            return {"selected_indices": [], "anchor_x_px": {},
                    "reason_codes": ["NON_MONOTONIC_TIMESTAMP"], "warning_enabled": False}
        self.last_timestamp_ns = timestamp_ns
        current = select_nearest_center(candidates, width=width, height=height)
        if not current["selected_indices"]:
            return current
        if (self.last_anchor_x_px is not None
                and self.last_anchor_timestamp_ns is not None
                and timestamp_ns - self.last_anchor_timestamp_ns <= self.max_age_ns):
            reasons = [side.upper() + "_JUMP" for side in ("left", "right")
                       if abs(current["anchor_x_px"][side] - self.last_anchor_x_px[side])
                       > self.max_jump_px]
            if reasons:
                return {"selected_indices": [], "anchor_x_px": {},
                        "reason_codes": reasons, "warning_enabled": False}
        self.last_anchor_x_px = current["anchor_x_px"].copy()
        self.last_anchor_timestamp_ns = timestamp_ns
        return current
