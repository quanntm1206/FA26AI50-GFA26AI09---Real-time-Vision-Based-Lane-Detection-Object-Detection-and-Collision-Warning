"""RGB-probability-only component graph linker with visible-support fitting."""

from __future__ import annotations

import cv2
import numpy as np


def _component(prob: np.ndarray, labels: np.ndarray, index: int,
               stat: np.ndarray) -> dict | None:
    x, y, width, height, area = (int(v) for v in stat)
    if area < 90 or height < 9 or y + height < 280:
        return None
    rows = []
    for yy in range(y, y + height):
        xs = np.flatnonzero(labels[yy, x:x + width] == index) + x
        if len(xs):
            rows.append((float(np.average(xs, weights=prob[yy, xs] + 1e-6)), float(yy)))
    if len(rows) < 8:
        return None
    return {"points": rows, "top": rows[0], "bottom": rows[-1],
            "area": area, "bbox": [x, y, width, height]}


def decode_proposals(probability: np.ndarray, *, threshold: float = .7,
                     width: int = 1640, height: int = 590,
                     max_gap_rows: int = 180,
                     curvature_penalty: float = 0.5,
                     spline_degree: int = 2) -> list[dict]:
    if (probability.ndim != 2 or not np.isfinite(probability).all()
            or np.min(probability) < 0 or np.max(probability) > 1
            or not 0 < threshold < 1 or width <= 0 or height <= 0
            or max_gap_rows not in (120, 180, 240)
            or curvature_penalty not in (0.5, 1.0)
            or spline_degree not in (2, 3)):
        raise ValueError("invalid AA probability/decoder config")
    prob = cv2.resize(probability.astype(np.float32), (width, height),
                      interpolation=cv2.INTER_LINEAR)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (prob >= threshold).astype(np.uint8), 8)
    components = [part for index in range(1, count)
                  if (part := _component(prob, labels, index, stats[index])) is not None]
    seeds = [part for part in components if part["bottom"][1] >= height - 18]
    candidates = []
    for side in ("left", "right"):
        middle = width / 2
        seed_choices = [part for part in seeds
                        if (part["bottom"][0] < middle if side == "left"
                            else part["bottom"][0] >= middle)]
        if not seed_choices:
            continue
        seed = min(seed_choices, key=lambda part: abs(part["bottom"][0]-middle))
        chain = [seed]
        used = {id(seed)}
        for _ in range(4):
            top_x, top_y = chain[-1]["top"]
            points = chain[-1]["points"]
            lower_x, lower_y = points[min(len(points)-1, 8)]
            slope = ((top_x-lower_x)/(top_y-lower_y)
                     if abs(top_y-lower_y) >= 6 else 0.0)
            choices = []
            for part in components:
                if id(part) in used:
                    continue
                upper_x, upper_y = part["bottom"]
                gap = top_y-upper_y
                if gap < 4 or gap > max_gap_rows:
                    continue
                predicted_x = top_x-slope*gap
                residual = abs(upper_x-predicted_x)
                if residual > max(45, 0.8*gap):
                    continue
                if (upper_x < middle if side == "left" else upper_x >= middle) is False:
                    continue
                cost = residual + curvature_penalty*gap*0.15
                choices.append((cost, -part["area"], part))
            if not choices:
                break
            chosen = min(choices, key=lambda item: (item[0], item[1]))[2]
            chain.append(chosen)
            used.add(id(chosen))
        points = np.asarray([point for part in chain for point in part["points"]],
                            dtype=np.float64)
        ys = points[:, 1]
        if len(points) < 12 or np.ptp(ys) < 120:
            continue
        degree = min(spline_degree, len(points)-1)
        coefficients = np.polyfit(ys, points[:, 0], deg=degree)
        residual = np.abs(np.polyval(coefficients, ys)-points[:, 0])
        if float(np.median(residual)) > 24:
            continue
        keep = residual <= max(18.0, float(np.quantile(residual, .8)))
        if keep.sum() >= degree + 8:
            coefficients = np.polyfit(ys[keep], points[keep, 0], deg=degree)
        out_y = np.linspace(float(np.min(ys)), float(np.max(ys)), 18)
        out_x = np.polyval(coefficients, out_y)
        if np.any(out_x < 0) or np.any(out_x >= width):
            continue
        candidates.append({"pixel_points": [[float(x), float(y)]
                                            for x, y in zip(out_x, out_y)],
                           "track_observations": len(points),
                           "observed_y_range": [float(np.min(ys)), float(np.max(ys))],
                           "visible_support_components": len(chain),
                           "visible_support_rows": len(np.unique(ys))})
    return candidates
