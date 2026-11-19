"""Opt-in scale-based forward-collision warning (E4 Kalman on ln(box height)).

Matches artifacts/t3_ttc_fcw_carla_20261016 score_ttc.lead + ttc_v2 KF/E4 streak,
with variable dt from frame timestamps (equals fixed 0.1 s at 10 Hz).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

_LEAD_SOURCES = frozenset({"lane", "lane+corridor", "lane+corridor-strict"})
_STRICT_OVERLAP_EGO = 0.5
_STRICT_LATERAL_M = 1.0


def lead(
    rows: list[dict[str, Any]] | None,
    corridor_bins: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Same-lane / in-path risk row with smallest longitudinal range (score_ttc.lead).

    When ``corridor_bins`` is not None, also accept rows whose lane relation is
    UNKNOWN/missing and ``risk.in_ego_path`` is None if their corridor bin is
    ``\"ego\"``. With ``corridor_bins=None`` behaviour matches the lane-only path.
    """
    if corridor_bins is None:
        c = [
            r
            for r in (rows or [])
            if (
                (r.get("lane_relation") or {}).get("relation") == "SAME_LANE"
                or (r.get("risk") or {}).get("in_ego_path")
            )
            and (r.get("fused") or {}).get("range_longitudinal_m") is not None
        ]
    else:
        c = [
            r
            for r in (rows or [])
            if (
                (r.get("lane_relation") or {}).get("relation") == "SAME_LANE"
                or (r.get("risk") or {}).get("in_ego_path")
                or (
                    (r.get("lane_relation") or {}).get("relation") in (None, "UNKNOWN")
                    and (r.get("risk") or {}).get("in_ego_path") is None
                    and corridor_bins.get(str(r.get("track_id"))) == "ego"
                )
            )
            and (r.get("fused") or {}).get("range_longitudinal_m") is not None
        ]
    return min(c, key=lambda r: r["fused"]["range_longitudinal_m"]) if c else None


def _lead_source_used(row: dict[str, Any] | None) -> str | None:
    if row is None:
        return None
    if (row.get("lane_relation") or {}).get("relation") == "SAME_LANE" or (
        row.get("risk") or {}
    ).get("in_ego_path"):
        return "lane"
    return "corridor"


def _assignment_is_strict_ego(assignment: dict[str, Any]) -> bool:
    if assignment.get("bin") != "ego":
        return False
    overlap = assignment.get("overlap_ego")
    lat = assignment.get("lateral_offset_from_center_m")
    if overlap is None or lat is None:
        return False
    return float(overlap) >= _STRICT_OVERLAP_EGO and abs(float(lat)) <= _STRICT_LATERAL_M


def _bins_from_assignments(
    assignments: dict[str, Any] | None,
    *,
    strict: bool,
) -> dict[str, str] | None:
    """Convert full corridor assignment dicts to bin map for ``lead``."""
    if assignments is None:
        return None
    out: dict[str, str] = {}
    for tid, a in assignments.items():
        if not isinstance(a, dict):
            continue
        b = a.get("bin")
        if b is None:
            continue
        tid_s = str(tid)
        if strict:
            if _assignment_is_strict_ego(a):
                out[tid_s] = "ego"
            else:
                out[tid_s] = str(b) if b != "ego" else "outside"
        else:
            out[tid_s] = str(b)
    return out


def _resolve_corridor_bins(
    lead_source: str,
    corridor_bins: dict[str, str] | None,
    corridor_assignments: dict[str, Any] | None,
) -> dict[str, str] | None:
    if lead_source == "lane":
        return None
    if lead_source == "lane+corridor":
        if corridor_assignments is not None:
            return _bins_from_assignments(corridor_assignments, strict=False)
        return corridor_bins
    # lane+corridor-strict
    if corridor_assignments is not None:
        return _bins_from_assignments(corridor_assignments, strict=True)
    return {}


class FcwScale:
    """1-D constant-velocity Kalman on s = ln(box height px); warn on TTC streak."""

    def __init__(
        self,
        threshold_s: float = 3.5,
        debounce: int = 2,
        q: float = 0.5,
        r: float = 0.02,
        lead_source: str = "lane",
    ) -> None:
        if lead_source not in _LEAD_SOURCES:
            raise ValueError(f"lead_source must be one of {sorted(_LEAD_SOURCES)}, got {lead_source!r}")
        self.threshold_s = float(threshold_s)
        self.debounce = int(debounce)
        self.q = float(q)
        self.r = float(r)
        self.lead_source = str(lead_source)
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
            "lead_source": self.lead_source,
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
        corridor_bins: dict[str, str] | None = None,
        corridor_assignments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = int(timestamp_ns)
        bins = _resolve_corridor_bins(self.lead_source, corridor_bins, corridor_assignments)
        ld = lead(risk_rows, bins)
        tid = str(ld["track_id"]) if ld is not None else None
        used = _lead_source_used(ld)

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
            "lead_source_used": used,
            "ttc_scale_s": ttc,
            "warning": bool(warning),
            "rule": self.rule(),
        }
