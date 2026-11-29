"""Frozen RGB side-logit topology decoders; never use evaluator geometry."""

from __future__ import annotations

import cv2
import numpy as np


def _component_rows(labels: np.ndarray, probability: np.ndarray,
                    label: int, stat: np.ndarray) -> dict | None:
    x, y, width, height, area = (int(value) for value in stat)
    if area < 100 or height < 8:
        return None
    rows = []
    for yy in range(y, y + height):
        xs = np.flatnonzero(labels[yy, x:x + width] == label) + x
        if len(xs):
            rows.append((float(np.average(xs, weights=probability[yy, xs] + 1e-6)),
                         float(yy)))
    if len(rows) < 8:
        return None
    return {"rows": rows, "top": rows[0], "bottom": rows[-1],
            "area": area, "bbox": [x, y, width, height]}


def _side_components(probability: np.ndarray, threshold: float,
                     width: int, height: int) -> list[dict]:
    resized = cv2.resize(probability.astype(np.float32), (width, height),
                         interpolation=cv2.INTER_LINEAR)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (resized >= threshold).astype(np.uint8), 8)
    return [component for index in range(1, count)
            if (component := _component_rows(labels, resized, index, stats[index]))
            is not None]


def _join_rows(parts: list[dict], side: str, width: int,
               max_gap_rows: int) -> dict | None:
    rows_by_y: dict[int, list[float]] = {}
    support_intervals = []
    for part in parts:
        support_intervals.append([int(part["top"][1]), int(part["bottom"][1])])
        for x, y in part["rows"]:
            rows_by_y.setdefault(int(y), []).append(x)
    if len(rows_by_y) < 8:
        return None
    pixels = [[float(np.median(rows_by_y[y])), float(y)] for y in sorted(rows_by_y)]
    if any(not 0 <= x < width for x, _ in pixels):
        return None
    intervals = sorted(support_intervals)
    unsupported_gaps = [max(0, intervals[i + 1][0] - intervals[i][1] - 1)
                        for i in range(len(intervals)-1)]
    if any(gap > max_gap_rows for gap in unsupported_gaps):
        return None
    return {"pixel_points": pixels,
            "track_observations": len(rows_by_y),
            "observed_y_range": [pixels[0][1], pixels[-1][1]],
            "source_side": side,
            "visible_support_components": len(parts),
            "visible_support_intervals": intervals,
            "max_unsupported_gap_rows": max(unsupported_gaps, default=0),
            "numeric_ready": False, "warning_enabled": False}


def decode_proposals(probabilities: np.ndarray, *, method: str,
                     threshold: float = 0.5, max_gap_rows: int = 180,
                     width: int = 1640, height: int = 590) -> list[dict]:
    if (probabilities.shape != (3, 288, 800)
            or not np.isfinite(probabilities).all()
            or np.min(probabilities) < 0 or np.max(probabilities) > 1
            or method not in ("component_anchor", "component_link")
            or threshold != 0.5 or max_gap_rows != 180
            or width != 1640 or height != 590):
        raise ValueError("invalid AD probability/decoder protocol")
    candidates = []
    for side, channel in (("left", 1), ("right", 2)):
        components = _side_components(probabilities[channel], threshold,
                                      width, height)
        anchors = [part for part in components if part["bottom"][1] >= 500]
        if not anchors:
            continue
        seed = max(anchors, key=lambda part: (part["area"], part["bottom"][1]))
        chain = [seed]
        used = {id(seed)}
        if method == "component_link":
            for _ in range(4):
                current = chain[-1]
                top_x, top_y = current["top"]
                lower_x, lower_y = current["rows"][min(8, len(current["rows"])-1)]
                slope = ((top_x-lower_x)/(top_y-lower_y)
                         if abs(top_y-lower_y) >= 6 else 0.0)
                choices = []
                for part in components:
                    if id(part) in used:
                        continue
                    upper_x, upper_y = part["bottom"]
                    gap = top_y - upper_y
                    if not 4 <= gap <= max_gap_rows:
                        continue
                    predicted_x = top_x - slope*gap
                    residual = abs(upper_x-predicted_x)
                    if residual > max(45.0, 0.8*gap):
                        continue
                    choices.append((residual + 0.1*gap, -part["area"], part))
                if not choices:
                    break
                next_part = min(choices, key=lambda row: (row[0], row[1]))[2]
                chain.append(next_part)
                used.add(id(next_part))
        candidate = _join_rows(chain, side, width, max_gap_rows)
        if candidate is not None:
            candidates.append(candidate)
    return candidates
