"""Curve-aware, signed clearance from ego footprint corners to a lane boundary.

This is a CARLA geometry-evaluation helper, not a physical camera calibration
claim. Coordinates are ego x-forward, y-left, z-up. Boundary samples must be
ordered in the lane's forward direction.
"""

from __future__ import annotations

import math
from typing import Sequence


class CurveGeometryError(ValueError):
    """Invalid or insufficient local boundary geometry."""


def crossing_at_five_cm(intrusion_m: float, *, epsilon_m: float = 1e-6) -> bool:
    """Strict crossing: exactly 5 cm is a non-crossing boundary sample."""
    if not math.isfinite(intrusion_m) or not math.isfinite(epsilon_m) or epsilon_m < 0:
        raise CurveGeometryError("intrusion and epsilon must be finite; epsilon non-negative")
    return intrusion_m > 0.05 + epsilon_m


def _point(value: Sequence[float], label: str) -> tuple[float, float]:
    if len(value) < 2:
        raise CurveGeometryError(f"{label} requires x and y")
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise CurveGeometryError(f"{label} must be finite")
    return x, y


def footprint_clearance_to_boundary(
    boundary_points_xy_m: Sequence[Sequence[float]],
    footprint_points_xy_m: Sequence[Sequence[float]],
    *,
    side: str,
    maximum_segment_m: float = 3.0,
) -> float:
    """Minimum inward signed distance over footprint corners.

    Each corner uses its nearest local segment and that segment's tangent.
    A whole-curve straight-line fit is explicitly avoided. Out-of-coverage or
    topologically reversed polylines are rejected rather than extrapolated.
    """
    if side not in {"left", "right"}:
        raise CurveGeometryError("side must be left or right")
    if len(boundary_points_xy_m) < 2 or len(footprint_points_xy_m) < 3:
        raise CurveGeometryError("boundary requires >=2 points and footprint >=3 corners")
    boundary = tuple(_point(p, "boundary point") for p in boundary_points_xy_m)
    footprint = tuple(_point(p, "footprint point") for p in footprint_points_xy_m)
    segments = []
    reference = None
    for a, b in zip(boundary, boundary[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length <= 1e-9 or length > maximum_segment_m:
            raise CurveGeometryError("degenerate or discontinuous boundary segment")
        tangent = (dx / length, dy / length)
        if reference is None:
            reference = tangent
        elif tangent[0] * reference[0] + tangent[1] * reference[1] <= 0:
            raise CurveGeometryError("reversed or ambiguous boundary topology")
        segments.append((a, tangent, length))
    clearances = []
    for x, y in footprint:
        nearest = None
        for a, tangent, length in segments:
            along = (x - a[0]) * tangent[0] + (y - a[1]) * tangent[1]
            if not -1e-6 <= along <= length + 1e-6:
                continue
            cross = tangent[0] * (y - a[1]) - tangent[1] * (x - a[0])
            distance_sq = (x - a[0]) ** 2 + (y - a[1]) ** 2 - along ** 2
            candidate = (max(0.0, distance_sq), cross)
            if nearest is None or candidate[0] < nearest[0]:
                nearest = candidate
        if nearest is None:
            raise CurveGeometryError("footprint corner outside boundary coverage")
        signed = nearest[1] if side == "right" else -nearest[1]
        clearances.append(signed)
    return min(clearances)


__all__ = ["CurveGeometryError", "crossing_at_five_cm", "footprint_clearance_to_boundary"]
