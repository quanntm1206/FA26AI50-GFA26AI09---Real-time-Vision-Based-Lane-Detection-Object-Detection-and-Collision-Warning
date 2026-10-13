"""Overlay drawing for live dashboard video."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from adas_baselines.app.backends import FrameResult

_STATE_COLOR = {
    "SAFE": (40, 180, 40),
    "TOO_CLOSE": (40, 40, 220),
    "UNKNOWN": (120, 120, 120),
}


def _lane_points(lane: dict) -> list[tuple[int, int]]:
    pts = lane.get("points_xy_px") or lane.get("points_px") or lane.get("points") or []
    out = []
    for p in pts:
        try:
            out.append((int(float(p[0])), int(float(p[1]))))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def draw(bgr: np.ndarray, result: FrameResult, gap: dict, metrics: dict) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    lead_id = gap.get("lead_track_id")

    lane_row = result.lane_row or {}
    for lane in lane_row.get("lanes") or []:
        pts = _lane_points(lane)
        if len(pts) >= 2:
            cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, (80, 200, 255), 2, cv2.LINE_AA)

    for tr in result.track_rows or []:
        box = tr.get("bbox_xyxy_px") or tr.get("bbox")
        if not box or len(box) < 4:
            continue
        try:
            x1, y1, x2, y2 = [int(float(v)) for v in box[:4]]
        except (TypeError, ValueError):
            continue
        tid = tr.get("track_id")
        is_lead = lead_id is not None and str(tid) == str(lead_id)
        color = (0, 255, 255) if is_lead else (200, 200, 50)
        thick = 3 if is_lead else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        name = tr.get("label") or tr.get("broad_class") or tr.get("class") or "?"
        label = f"{name} #{tid}"
        if is_lead:
            rng = gap.get("range_m")
            sig = gap.get("range_sigma_m")
            ttc = gap.get("ttc_s")
            if rng is not None:
                if sig is not None:
                    label += f" {float(rng):.1f}+/-{float(sig):.1f} m"  # cv2.putText is ASCII-only
                else:
                    label += f" {float(rng):.1f} m"
            if ttc is not None:
                label += f" TTC {float(ttc):.1f}s"
        cv2.putText(img, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    state = str(gap.get("state") or "UNKNOWN")
    color = _STATE_COLOR.get(state, (0, 165, 255))
    bar_h = 36
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), color, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    speed = gap.get("speed_kmh")
    req = gap.get("required_gap_m")
    rng = gap.get("range_m")
    parts = [state]
    if speed is not None:
        parts.append(f"{float(speed):.0f} km/h")
    if req is not None:
        parts.append(f"req {float(req):.1f}m")
    if rng is not None:
        parts.append(f"rng {float(rng):.1f}m")
    cv2.putText(img, " | ".join(parts), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    gt = metrics.get("gt") or gap.get("gt")
    if gt:
        gt_gap = gt.get("gt_gap_m")
        gt_spd = gt.get("gt_speed_mps")
        gt_bits = []
        if gt_gap is not None:
            gt_bits.append(f"GT gap {float(gt_gap):.1f} m")
        if gt_spd is not None:
            gt_bits.append(f"GT speed {float(gt_spd) * 3.6:.0f} km/h")
        if gt_bits:
            cv2.putText(
                img,
                " / ".join(gt_bits),
                (8, bar_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 80),
                1,
                cv2.LINE_AA,
            )

    fps = metrics.get("fps_out")
    lat = ((metrics.get("server_e2e_latency_ms") or metrics.get("e2e_latency_ms") or {}).get("p50"))
    bl = []
    if fps is not None:
        bl.append(f"FPS {float(fps):.1f}")
    if lat is not None:
        bl.append(f"lat {float(lat):.0f}ms")
    if bl:
        cv2.putText(img, "  ".join(bl), (8, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        "Research prototype - not a safety system",
        (8, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return img
