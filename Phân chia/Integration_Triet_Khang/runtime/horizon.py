"""Per-frame camera pitch offset from car box heights (Hoiem et al. 2006).

Estimates a pitch correction so flat-ground contact range matches size-based range.
Affects object contact projection only; lane / corridor geometry keep the static profile.
"""
from __future__ import annotations

import dataclasses
from collections import deque
from typing import Any

import numpy as np



class ObjectHorizon:
    def __init__(
        self,
        *,
        car_height_m: float = 1.5,
        min_cars: int = 2,
        min_conf: float = 0.5,
        min_box_h_px: float = 20.0,
        window: int = 10,
        search_deg: tuple[float, float] = (-5.0, 5.0),
        step_deg: float = 0.1,
    ) -> None:
        self.car_height_m = float(car_height_m)
        self.min_cars = int(min_cars)
        self.min_conf = float(min_conf)
        self.min_box_h_px = float(min_box_h_px)
        self.window = int(window)
        self.search_deg = (float(search_deg[0]), float(search_deg[1]))
        self.step_deg = float(step_deg)
        self._deque: deque[float] = deque(maxlen=self.window)

    def _offset(self) -> float:
        if not self._deque:
            return 0.0
        return float(np.median(np.asarray(self._deque, dtype=np.float64)))

    def corrected(self, profile: Any) -> Any:
        return dataclasses.replace(
            profile, camera_pitch_deg=float(profile.camera_pitch_deg) + self._offset()
        )

    def _select_cars(
        self, detections: list[dict]
    ) -> tuple[np.ndarray, np.ndarray] | None:
        uvs: list[list[float]] = []
        heights: list[float] = []
        for det in detections:
            if str(det.get("label") or "") != "car":
                continue
            if float(det.get("confidence") or 0.0) < self.min_conf:
                continue
            if det.get("truncated"):
                continue
            bbox = det.get("bbox_xyxy_px")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            box_h = float(bbox[3]) - float(bbox[1])
            if box_h < self.min_box_h_px:
                continue
            cp = det.get("contact_point_px")
            if not isinstance(cp, (list, tuple)) or len(cp) != 2:
                continue
            uvs.append([float(cp[0]), float(cp[1])])
            heights.append(box_h)
        if len(uvs) < self.min_cars:
            return None
        return np.asarray(uvs, dtype=np.float64), np.asarray(heights, dtype=np.float64)

    def _estimate_offset(self, uvs: np.ndarray, box_hs: np.ndarray, profile: Any) -> float:
        lo, hi = self.search_deg
        candidates = np.arange(lo, hi + 1e-9, self.step_deg, dtype=np.float64)
        range_size = float(profile.fy) * self.car_height_m / box_hs  # (N,)
        # All candidates in one numpy pass: same maths as project_points_to_ground_np / intrusion._rotation_matrix
        # (rotation rows 0 and 2 only: x-forward and z are all the contact range needs).
        roll = np.radians(float(profile.camera_roll_deg))
        yaw = np.radians(float(profile.camera_yaw_deg))
        pitch = np.radians(float(profile.camera_pitch_deg) + candidates)  # (C,)
        cr, sr, cy, sy = np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        base = np.stack(
            (np.ones(len(uvs)), -(uvs[:, 0] - profile.cx) / profile.fx, -(uvs[:, 1] - profile.cy) / profile.fy), axis=1
        )  # (N, 3)
        r0 = np.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), axis=1)  # (C, 3)
        r2 = np.stack((-sp, cp * sr, cp * cr), axis=1)  # (C, 3)
        dx = r0 @ base.T  # (C, N)
        dz = r2 @ base.T
        ok = dz < -1e-9
        scale = np.where(ok, -float(profile.camera_height_m) / np.where(ok, dz, -1.0), 0.0)
        x = float(profile.camera_offset_from_vehicle_center_m) + scale * dx
        range_contact = np.where(ok & (scale > 0) & (x > 0), x, 1e6)
        costs = np.median(np.abs(np.log(range_contact / range_size[None, :])), axis=1)
        return float(candidates[int(np.argmin(costs))])

    def update(self, detections: list[dict], profile: Any) -> dict:
        selected = self._select_cars(detections or [])
        updated = False
        if selected is not None:
            uvs, box_hs = selected
            est = self._estimate_offset(uvs, box_hs, profile)
            self._deque.append(est)
            updated = True
        offset = self._offset()
        return {
            "offset_deg": round(offset, 2),
            "n_window": len(self._deque),
            "updated": bool(updated),
            "source": "objects" if self._deque else "none",
        }
