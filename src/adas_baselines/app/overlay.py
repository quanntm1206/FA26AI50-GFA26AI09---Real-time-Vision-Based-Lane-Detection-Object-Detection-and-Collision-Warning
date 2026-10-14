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

_BANNER_EVENTS = frozenset([
    "NEAR_LEFT", "NEAR_RIGHT",
    "CROSSING_LEFT", "CROSSING_RIGHT",
    "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT",
    "VIOLATION_SOLID_LEFT", "VIOLATION_SOLID_RIGHT",
    "CROSSING_UNKNOWN_MARKING_LEFT", "CROSSING_UNKNOWN_MARKING_RIGHT",
])


def _lane_points(lane: dict) -> list[tuple[int, int]]:
    pts = lane.get("points_xy_px") or lane.get("points_px") or lane.get("points") or []
    out = []
    for p in pts:
        try:
            out.append((int(float(p[0])), int(float(p[1]))))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _dashed_polyline(
    img: np.ndarray,
    pts: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 2,
    on: float = 12.0,
    off: float = 8.0,
) -> None:
    """Draw dashed polyline along pts."""
    arr = np.asarray(pts, dtype=np.float32)
    n = len(arr)
    if n < 2:
        return
    in_dash = True
    remaining = on
    for i in range(n - 1):
        p0 = arr[i]
        p1 = arr[i + 1]
        d = p1 - p0
        seg_len = float(np.hypot(d[0], d[1]))
        if seg_len < 0.5:
            continue
        pos = 0.0
        while pos < seg_len - 0.5:
            take = min(remaining, seg_len - pos)
            if in_dash:
                pt0 = p0 + d * (pos / seg_len)
                pt1 = p0 + d * ((pos + take) / seg_len)
                cv2.line(
                    img,
                    (int(round(pt0[0])), int(round(pt0[1]))),
                    (int(round(pt1[0])), int(round(pt1[1]))),
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            pos += take
            remaining -= take
            if remaining <= 0.5:
                in_dash = not in_dash
                remaining = on if in_dash else off


def _double_polyline(
    img: np.ndarray,
    pts: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 2,
    offset: float = 4.0,
) -> None:
    """Draw two parallel polylines offset by *offset* pixels perpendicular to travel."""
    arr = np.asarray(pts, dtype=np.float32)
    n = len(arr)
    if n < 2:
        return
    for sign in (-1.0, 1.0):
        shifted = []
        for i in range(n):
            if i == 0:
                dv = arr[1] - arr[0]
            elif i == n - 1:
                dv = arr[-1] - arr[-2]
            else:
                dv = arr[i + 1] - arr[i - 1]
            seg_len = float(np.hypot(dv[0], dv[1]))
            if seg_len < 0.5:
                n_hat = np.array([0.0, 0.0], dtype=np.float32)
            else:
                n_hat = np.array([-dv[1], dv[0]], dtype=np.float32) / seg_len
            shifted.append(arr[i] + n_hat * (sign * offset))
        shifted_i = np.round(np.array(shifted)).astype(np.int32)
        cv2.polylines(img, [shifted_i], False, color, thickness, cv2.LINE_AA)


def _draw_ego_boundary(
    img: np.ndarray,
    pts: list[tuple[int, int]],
    marking: dict | None,
) -> None:
    """Draw an ego boundary with style from voted marking decision."""
    if len(pts) < 2:
        return
    if marking:
        mk_type = (marking.get("type") or "").lower()
        mk_color = (marking.get("color") or "").lower()
        mk_mult = (marking.get("multiplicity") or "single").lower()
    else:
        mk_type = ""
        mk_color = ""
        mk_mult = "single"

    if mk_color == "yellow":
        color: tuple[int, int, int] = (0, 200, 220)   # BGR approximation of yellow
    elif mk_type:
        color = (220, 220, 220)                         # white marking
    else:
        color = (130, 130, 130)                         # unknown → grey

    if mk_mult == "double" or mk_type in ("mixed",):
        _double_polyline(img, pts, color, thickness=2, offset=4)
    elif mk_type == "broken":
        _dashed_polyline(img, pts, color, thickness=2)
    elif mk_type == "solid":
        cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, color, 3, cv2.LINE_AA)
    else:
        # Unknown → grey dashed
        _dashed_polyline(img, pts, (120, 120, 120), thickness=2)


def draw(bgr: np.ndarray, result: FrameResult, gap: dict, metrics: dict) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    lead_id = gap.get("lead_track_id")

    lane_row = result.lane_row or {}
    lane_events_live = metrics.get("lane_events_live") or {}
    mk_left = lane_events_live.get("marking_left")
    mk_right = lane_events_live.get("marking_right")

    ego_idx = lane_events_live.get("ego_idx") or [None, None]
    for i, lane in enumerate(lane_row.get("lanes") or []):
        pts = _lane_points(lane)
        # ego boundaries = the lanes the marking/lane-events engine used (same source as the voted marking);
        # backend ego_side only when the engine has none
        if ego_idx[0] is not None or ego_idx[1] is not None:
            ego_side = "left" if i == ego_idx[0] else "right" if i == ego_idx[1] else ""
        else:
            ego_side = lane.get("ego_side") or ""
        if ego_side == "left":
            _draw_ego_boundary(img, pts, mk_left)
        elif ego_side == "right":
            _draw_ego_boundary(img, pts, mk_right)
        elif len(pts) >= 2:
            cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, (80, 200, 255), 1, cv2.LINE_AA)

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
                    label += f" {float(rng):.1f}+/-{float(sig):.1f} m"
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

    # Lane-event banner (1.5 s after event)
    banner_text = lane_events_live.get("banner_text")
    if banner_text:
        banner_h = 28
        baner_y0 = bar_h
        bov = img.copy()
        cv2.rectangle(bov, (0, baner_y0), (w, baner_y0 + banner_h), (30, 30, 180), -1)
        cv2.addWeighted(bov, 0.75, img, 0.25, 0, img)
        cv2.putText(
            img,
            str(banner_text),
            (8, baner_y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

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
