"""RGB-mask-only RoadLine proposal decoder v2: bridge long dashed gaps."""

from __future__ import annotations

import cv2
import numpy as np


def _row_centers(probability: np.ndarray, binary: np.ndarray, y: int) -> list[float]:
    xs = np.flatnonzero(binary[y])
    if len(xs) == 0:
        return []
    ends = np.flatnonzero(np.diff(xs) > 4) + 1
    groups = np.split(xs, ends)
    return [float(np.average(group, weights=probability[y, group] + 1e-6))
            for group in groups if 1 <= len(group) <= 65]


def decode_proposals(probability: np.ndarray, *, threshold: float = .5,
                     width: int = 1640, height: int = 590) -> list[dict]:
    if (probability.ndim != 2 or not np.isfinite(probability).all()
            or np.min(probability) < 0 or np.max(probability) > 1
            or not 0 < threshold < 1 or width <= 0 or height <= 0):
        raise ValueError("invalid RoadLine probability/geometry")
    prob = cv2.resize(probability.astype(np.float32), (width, height),
                      interpolation=cv2.INTER_LINEAR)
    binary = prob >= threshold
    tracks: list[list[tuple[float, int]]] = []
    for y in range(height - 2, int(height * .24), -6):
        centers = _row_centers(prob, binary, y)
        if not centers:
            continue
        available = set(range(len(centers)))
        proposals = []
        for track_index, track in enumerate(tracks):
            last_x, last_y = track[-1]
            gap = last_y - y
            if gap <= 0 or gap > 240:
                continue
            if len(track) >= 2:
                prev_x, prev_y = track[-2]
                slope = (last_x - prev_x) / (last_y - prev_y)
                predicted_x = last_x - slope * gap
            else:
                predicted_x = last_x
            for center_index, x in enumerate(centers):
                distance = abs(x - predicted_x)
                if distance <= max(22.0, .30 * gap):
                    proposals.append((distance, track_index, center_index))
        used_tracks = set()
        for _, track_index, center_index in sorted(proposals):
            if track_index in used_tracks or center_index not in available:
                continue
            tracks[track_index].append((centers[center_index], y))
            used_tracks.add(track_index)
            available.remove(center_index)
        for center_index in sorted(available):
            tracks.append([(centers[center_index], y)])
    candidates = []
    for track in tracks:
        if len(track) < 8:
            continue
        samples = np.asarray(track, dtype=float)
        xs, ys = samples[:, 0], samples[:, 1]
        if ys.max() - ys.min() < 120:
            continue
        coefficients = np.polyfit(ys, xs, deg=2)
        fitted = np.polyval(coefficients, ys)
        residual = np.abs(fitted - xs)
        if np.median(residual) > 18:
            continue
        keep = residual <= max(15.0, float(np.quantile(residual, .8)))
        if keep.sum() >= 8:
            coefficients = np.polyfit(ys[keep], xs[keep], deg=2)
        y_out = np.linspace(float(ys.min()), float(ys.max()), 18)
        x_out = np.polyval(coefficients, y_out)
        if np.any(x_out < 0) or np.any(x_out >= width):
            continue  # fail closed; never clip out-of-image predictions
        points = [[float(x), float(y)] for x, y in zip(x_out, y_out)]
        candidates.append({"pixel_points": points, "track_observations": len(track),
                           "observed_y_range": [float(ys.min()), float(ys.max())]})
    candidates.sort(key=lambda c: (-c["track_observations"],
                                   c["pixel_points"][0][0]))
    unique = []
    for candidate in candidates:
        y0, y1 = candidate["observed_y_range"]
        duplicate = False
        for prior in unique:
            a, b = prior["observed_y_range"]
            overlap_lo, overlap_hi = max(y0, a), min(y1, b)
            if overlap_hi - overlap_lo < 60:
                continue
            yy = np.linspace(overlap_lo, overlap_hi, 5)
            px = np.interp(yy, [p[1] for p in prior["pixel_points"]],
                           [p[0] for p in prior["pixel_points"]])
            cx = np.interp(yy, [p[1] for p in candidate["pixel_points"]],
                           [p[0] for p in candidate["pixel_points"]])
            if float(np.median(np.abs(px-cx))) < 24:
                duplicate = True
                break
        if not duplicate:
            unique.append(candidate)
    return unique


def select_nearest_center(candidates: list[dict], *, width: int = 1640,
                          height: int = 590) -> list[int]:
    """Pure image-coordinate selector; no evaluator reference input."""
    anchor = height * .80
    middle = width / 2
    left = []
    right = []
    for index, candidate in enumerate(candidates):
        points = candidate["pixel_points"]
        ys = [p[1] for p in points]
        if ys[0] > anchor or ys[-1] < anchor:
            continue  # no anchor evidence; do not extrapolate
        x = float(np.interp(anchor, ys, [p[0] for p in points]))
        if x < middle:
            left.append((middle-x, index))
        else:
            right.append((x-middle, index))
    return sorted([min(group)[1] for group in (left, right) if group])
