"""Shared helpers of the amendment 57 label writers (carla_lane_gt.py, bdd_lane_labels.py).

Target = a73_pseudo_labels.py v2 rows. assign_slots / input_rows / app_crop / the CULane constants are imported from there; the
800x320 input crop (a73_pseudo_labels.main has it inline, no function) is `lane_input` here with the same recipe.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from a73_pseudo_labels import (  # noqa: E402,F401
    CUT, IN_H, IN_W, N_SLOTS, ORI_H, ORI_W, app_crop, assign_slots, input_rows,
)

CROP_TOP_FRAC = 0.17
SLOT_COLORS = ((0, 165, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255))   # BGR: outer-left, ego-left, ego-right, outer-right


def crop_geometry(w: int, h: int, top_frac: float = CROP_TOP_FRAC) -> tuple[int, int]:
    """(top, crop height) of the app CropSpec."""
    return app_crop(w, h, top_frac)


def full_to_culane(pts: np.ndarray, w: int, h: int, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    """Full-frame pixels (N, 2) -> CULane 1640x590 coordinates of the app crop; points outside the model rows [CUT, ORI_H] dropped."""
    top, ch = crop_geometry(w, h, top_frac)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    out = np.stack([p[:, 0] * ORI_W / w, (p[:, 1] - top) * ORI_H / ch], 1)
    return out[(out[:, 1] >= CUT) & (out[:, 1] <= ORI_H)]


def culane_to_full(pts: np.ndarray, w: int, h: int, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    top, ch = crop_geometry(w, h, top_frac)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.stack([p[:, 0] * w / ORI_W, top + p[:, 1] * ch / ORI_H], 1)


def lane_input(img: np.ndarray, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    """The app lane input: rows [input_rows, top + ch) of the full-width frame, INTER_LINEAR to 800x320 (a73_pseudo_labels recipe)."""
    import cv2
    h, w = img.shape[:2]
    top, ch = crop_geometry(w, h, top_frac)
    return cv2.resize(img[input_rows(top, ch):top + ch], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)


def slots_from_lanes(lanes_full: list[np.ndarray], w: int, h: int) -> list[np.ndarray | None]:
    """Full-frame lanes -> CULane coords -> 4 slots by assign_slots (lanes with < 2 points in the model rows are dropped)."""
    lanes = [full_to_culane(l, w, h) for l in lanes_full]
    return assign_slots([l for l in lanes if len(l) >= 2])


def write_image(path: Path, img: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def row_json(img_ref: str, session: str, video_ms: int, slots, source: str, val: bool = False, ignore=None, **extra) -> str:
    """ignore: optional [bool] * 4, a True slot is skipped by the training loss (a73_pseudo_labels v2 field); default none ignored."""
    row = {"img": img_ref, "session": session, "video_ms": int(video_ms), "val": bool(val), "source": source,
           "slots": [None if s is None else np.round(s, 2).tolist() for s in slots],
           "ignore": [False] * N_SLOTS if ignore is None else [bool(x) for x in ignore],
           "ignore_below_y": [None] * N_SLOTS, **extra}
    return json.dumps(row)


def draw_overlay(frame: np.ndarray, slots, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    """The 4 slots (CULane coords) drawn on the full frame + the crop / model-row bounds."""
    import cv2
    h, w = frame.shape[:2]
    out = frame.copy()
    top, ch = crop_geometry(w, h, top_frac)
    y0 = int(round(top + CUT * ch / ORI_H))
    cv2.rectangle(out, (0, top), (w - 1, top + ch), (200, 200, 200), 1)
    cv2.line(out, (0, y0), (w - 1, y0), (200, 200, 200), 1)
    for i, s in enumerate(slots):
        if s is None:
            continue
        pts = culane_to_full(s, w, h)
        pts = pts[np.argsort(pts[:, 1])]
        cv2.polylines(out, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, SLOT_COLORS[i], 2, cv2.LINE_AA)
        cv2.putText(out, str(i), (int(pts[-1, 0]), int(pts[-1, 1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, SLOT_COLORS[i], 2)
    return out
