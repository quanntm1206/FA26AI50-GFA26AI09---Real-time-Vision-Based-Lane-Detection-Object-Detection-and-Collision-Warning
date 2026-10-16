"""Opt-in scale-based forward-collision warning (E4 Kalman on ln(box height)).

Matches artifacts/t3_ttc_fcw_carla_20261016 score_ttc.lead + ttc_v2 KF/E4 streak,
with variable dt from frame timestamps (equals fixed 0.1 s at 10 Hz).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def lead(rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Same-lane / in-path risk row with smallest longitudinal range (score_ttc.lead)."""
    c = [
        r
        for r in (rows or [])
        if (
            (r.get("lane_relation") or {}).get("relation") == "SAME_LANE"
            or (r.get("risk") or {}).get("in_ego_path")
        )
        and (r.get("fused") or {}).get("range_longitudinal_m") is not None
    ]
    return min(c, key=lambda r: r["fused"]["range_longitudinal_m"]) if c else None


class FcwScale:
    """1-D constant-velocity Kalman on s = ln(box height px); warn on TTC streak."""

    def __init__(
        self,
        threshold_s: float = 3.5,
        debounce: int = 2,
        q: float = 0.5,
        r: float = 0.02,
    ) -> None:
        self.threshold_s = float(threshold_s)
        self.debounce = int(debounce)
        self.q = float(q)
        self.r = float(r)
        self._lead_id: str | None = None
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._prev_ts: int | None = None
        self._streak = 0

    def rule(self) -> dict[str, Any]:
        return {
            "threshold_s": self.threshold_s,
            "debounce": self.debounce,
            "q": self.q,
            "r": self.r,
        }

    def _reset_filter(self) -> None:
        self._x = None
        self._P = None
        self._prev_ts = None

    def _bbox_for(self, track_row: dict[str, Any] | None, tid: str) -> list[float] | None:
        for d in (track_row or {}).get("detections") or []:
            if d.get("track_id") is None:
                continue
            if str(d.get("track_id")) != tid:
                continue
            bb = d.get("bbox_xyxy_px")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                return [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
        return None

    def _kf_measure(self, z: float, dt: float | None) -> np.ndarray:
        r = self.r
        if self._x is None:
            self._x = np.array([z, 0.0], dtype=float)
            self._P = np.diag([r**2, 10.0**2])
            return self._x
        assert dt is not None and self._P is not None
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([[0.5 * dt**2], [dt]])
        Q = G @ G.T * self.q**2
        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q
        H = np.array([[1.0, 0.0]])
        S = H @ self._P @ H.T + r**2
        K = self._P @ H.T / S
        self._x = self._x + (K * (z - H @ self._x)).ravel()
        self._P = (np.eye(2) - K @ H) @ self._P
        return self._x

    def update(
        self,
        frame_id: Any,
        timestamp_ns: int,
        track_row: dict[str, Any] | None,
        risk_rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        ts = int(timestamp_ns)
        ld = lead(risk_rows)
        tid = str(ld["track_id"]) if ld is not None else None

        if tid != self._lead_id:
            self._reset_filter()
            self._lead_id = tid

        ttc: float | None = None
        if tid is not None:
            dt: float | None = None
            if self._prev_ts is not None:
                dt = (ts - int(self._prev_ts)) / 1e9
            # Advance time every update of the same lead (incl. missing-box frames)
            # so the next measurement uses inter-frame dt, matching fixed 0.1 s at 10 Hz.
            self._prev_ts = ts

            bb = self._bbox_for(track_row, tid)
            if bb is not None:
                z = math.log(max(bb[3] - bb[1], 2.0))
                x = self._kf_measure(z, dt)
                sdot = float(x[1])
                ttc = (1.0 / sdot) if sdot > 0.01 else None
        else:
            self._reset_filter()

        if ttc is not None and ttc < self.threshold_s:
            self._streak += 1
        else:
            self._streak = 0
        warning = self._streak >= self.debounce

        return {
            "schema": "fcw-scale-v1",
            "frame_id": frame_id,
            "timestamp_ns": ts,
            "lead_track_id": tid,
            "ttc_scale_s": ttc,
            "warning": bool(warning),
            "rule": self.rule(),
        }
