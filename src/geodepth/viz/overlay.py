"""Draw the three modules on one frame: detection/track/vehicle type, lane, distance/TTC/warning."""
from __future__ import annotations

import cv2
import numpy as np

LEVEL_BGR = {"safe": (80, 200, 80), "caution": (0, 210, 255), "warning": (0, 0, 255), None: (200, 200, 200)}
LANE_BGR = {"ego_left": (255, 160, 0), "ego_right": (255, 160, 0)}
OTHER_LANE_BGR = (180, 120, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_H = 26


def _label(det: dict, risk: dict | None) -> str:
    vt = det.get("vehicle_type") or {}
    name = f"{det.get('label', det.get('broad_class'))}" + (f"/{vt['label']}" if vt.get("label") else "")
    text = f"#{det['track_id']} {name}"
    if risk:
        rng, sig = risk["temporal"].get("range_m"), risk["temporal"].get("sigma_m")
        if rng is not None:
            text += f" {rng:.1f}" + (f"+-{sig:.1f}" if sig is not None else "") + "m"
        ttc = risk["ttc"].get("ttc_seconds")
        if ttc is not None:
            text += f" TTC {ttc:.1f}s"
    return text


def draw_frame(image_bgr: np.ndarray, track_row: dict | None, lane_row: dict | None, risk_by_track: dict) -> np.ndarray:
    out = image_bgr.copy()
    if lane_row and lane_row.get("status") == "ok":
        for lane in lane_row.get("lanes", []):
            pts = np.asarray(lane["points_px"], np.int32).reshape(-1, 1, 2)
            colour = LANE_BGR.get(lane.get("ego_side"), OTHER_LANE_BGR)
            cv2.polylines(out, [pts], False, colour, 3 if lane.get("ego_side") in LANE_BGR else 1, cv2.LINE_AA)
    worst = "safe"
    for det in (track_row or {}).get("detections", []):
        risk = risk_by_track.get(str(det["track_id"]))
        level = risk["risk"]["level"] if risk else None
        if level == "warning" or (level == "caution" and worst == "safe"):
            worst = level
        colour = LEVEL_BGR[level]
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox_xyxy_px"])
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        text = _label(det, risk)
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.45, 1)
        ty = max(y1 - 4, th + 2)
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), (0, 0, 0), -1)
        cv2.putText(out, text, (x1 + 2, ty), FONT, 0.45, colour, 1, cv2.LINE_AA)
    lanes = (lane_row or {}).get("status", "no lane data")
    panel = f"{(track_row or {}).get('frame_id', '')} | tracks {len((track_row or {}).get('detections', []))} | lane {lanes} | max risk {worst}"
    cv2.rectangle(out, (0, 0), (out.shape[1], PANEL_H), (0, 0, 0), -1)
    cv2.putText(out, panel, (8, 18), FONT, 0.55, LEVEL_BGR[worst], 1, cv2.LINE_AA)
    return out
