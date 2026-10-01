"""Visibility-normalized CARLA paint diagnostic for frozen RGB lane outputs.

Only the *evaluator* reads CARLA RoadLine/map-conditioned side masks. Nothing
here supplies semantic/map/pose/depth to the predictors or claims physical GT.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def assess_lane(points: list, side_mask: np.ndarray, *, max_distance_px: float,
                min_visible_overlap_rows: int, min_paint_row_recall: float,
                min_conditional_alignment: float) -> dict[str, Any]:
    """Compare one lane only at rows where side paint is actually visible.

    No interpolation beyond the lane's observed y range. A dash gap is counted
    separately, not treated as a model miss or a verified prediction.
    """
    if (not isinstance(side_mask, np.ndarray) or side_mask.ndim != 2
            or side_mask.dtype != np.bool_ or max_distance_px <= 0
            or not math.isfinite(max_distance_px)
            or min_visible_overlap_rows <= 0
            or not 0 <= min_paint_row_recall <= 1
            or not 0 <= min_conditional_alignment <= 1):
        raise ValueError("invalid visible-paint assessment contract")
    height, width = side_mask.shape
    if not isinstance(points, (list, tuple)):
        raise ValueError("invalid point list")
    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid point array") from error
    if array.size and (array.ndim != 2 or array.shape[1] < 2
                       or not np.isfinite(array).all()):
        raise ValueError("invalid point geometry")
    if array.size and (np.any(array[:, 0] < 0) or np.any(array[:, 0] >= width)
                       or np.any(array[:, 1] < 0) or np.any(array[:, 1] >= height)):
        raise ValueError("point outside image")
    visible_ys = np.flatnonzero(np.any(side_mask, axis=1))
    paint_visible_rows = int(len(visible_ys))
    if len(array) < 2:
        return {"paint_visible_rows": paint_visible_rows,
                "prediction_covered_visible_rows": 0, "aligned_visible_rows": 0,
                "paint_row_recall": 0.0 if paint_visible_rows else None,
                "conditional_alignment": None, "extrapolation_gap_rows": 0,
                "matched": False,
                "reason_code": "TOO_FEW_POINTS" if paint_visible_rows else "NO_PAINT_REFERENCE"}
    xy = array[:, :2]
    order = np.argsort(xy[:, 1])
    ys, xs = xy[order, 1], xy[order, 0]
    if np.any(np.diff(ys) <= 0):
        raise ValueError("point y must be strictly increasing after sorting")
    span_start = int(math.ceil(float(ys[0])))
    span_end = int(math.floor(float(ys[-1])))
    span_rows = np.arange(span_start, span_end + 1, dtype=np.int32)
    overlap = visible_ys[(visible_ys >= span_start) & (visible_ys <= span_end)]
    aligned = 0
    if len(overlap):
        predicted_x = np.interp(overlap.astype(float), ys, xs)
        for row_y, x in zip(overlap, predicted_x):
            paint_x = np.flatnonzero(side_mask[int(row_y)])
            if len(paint_x) and float(np.min(np.abs(paint_x.astype(float) - x))) <= max_distance_px:
                aligned += 1
    covered = int(len(overlap))
    recall = aligned / paint_visible_rows if paint_visible_rows else None
    conditional = aligned / covered if covered else None
    gap_rows = int(len(span_rows) - covered)
    matched = (covered >= min_visible_overlap_rows and recall is not None
               and recall >= min_paint_row_recall and conditional is not None
               and conditional >= min_conditional_alignment)
    reason = (None if matched else "NO_PAINT_REFERENCE" if not paint_visible_rows else
              "INSUFFICIENT_VISIBLE_OVERLAP" if covered < min_visible_overlap_rows else
              "LOW_PAINT_ROW_RECALL" if recall < min_paint_row_recall else
              "LOW_CONDITIONAL_ALIGNMENT")
    return {"paint_visible_rows": paint_visible_rows,
            "prediction_covered_visible_rows": covered,
            "aligned_visible_rows": aligned,
            "paint_row_recall": recall,
            "conditional_alignment": conditional,
            "extrapolation_gap_rows": gap_rows,
            "matched": bool(matched), "reason_code": reason}


def classify_side(points: list, left_mask: np.ndarray, right_mask: np.ndarray,
                  *, max_distance_px: float, min_visible_overlap_rows: int,
                  min_paint_row_recall: float,
                  min_conditional_alignment: float) -> dict[str, Any]:
    if left_mask.shape != right_mask.shape:
        raise ValueError("side mask dimensions differ")
    kwargs = {"max_distance_px": max_distance_px,
              "min_visible_overlap_rows": min_visible_overlap_rows,
              "min_paint_row_recall": min_paint_row_recall,
              "min_conditional_alignment": min_conditional_alignment}
    left = assess_lane(points, left_mask, **kwargs)
    right = assess_lane(points, right_mask, **kwargs)
    if left["matched"] and right["matched"]:
        side, reason = "unknown", "AMBIGUOUS_BOTH_SIDES"
    elif left["matched"]:
        side, reason = "left", None
    elif right["matched"]:
        side, reason = "right", None
    else:
        side, reason = "unknown", "NO_UNAMBIGUOUS_VISIBLE_SIDE_MATCH"
    return {"matched_side": side, "reason_code": reason,
            "left": left, "right": right,
            "physical_ground_truth": False}
