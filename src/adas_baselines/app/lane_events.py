"""Lane crossing / lane-change event engine for the crossing_v1 component.

Protocol reference: configs/validation/lane_events_protocol_v1.json
  components_fixed.crossing_v1

All numeric constants (vehicle width, margins, hold times, gate) are taken directly from the
protocol and must NOT be changed without a corresponding protocol amendment.

``load_camera_profile`` is ported from
  E:/wt_khang_proto/Phân chia/Integration_Triet_Khang/runtime/lane_ground.py
with an extension for .calibration.json pitch / yaw / height overrides as required by the
A73 per-session profile workflow.

---
lane_events_frame_v1 JSON schema
---------------------------------
{
  "timestamp_ns":  int,
  "left": {
    "margin_m":    float | null,
    "boundary_y":  float | null,    // lateral offset of tracked boundary at x=5m (m, vehicle y-left)
    "fit_n":       int | null       // points used for least-squares fit
  },
  "right": {
    "margin_m":    float | null,
    "boundary_y":  float | null,
    "fit_n":       int | null
  },
  "position_state": "CENTERED" | "NEAR_LEFT" | "NEAR_RIGHT" | "CROSSING_LEFT" | "CROSSING_RIGHT" | null,
  "events": [
    {
      "type":         "LANE_CHANGE_LEFT" | "LANE_CHANGE_RIGHT"
                    | "VIOLATION_SOLID_LEFT" | "VIOLATION_SOLID_RIGHT"
                    | "CROSSING_UNKNOWN_MARKING_LEFT" | "CROSSING_UNKNOWN_MARKING_RIGHT",
      "timestamp_ns": int,
      "severity":     "LANE_CHANGE" | "VIOLATION_SOLID" | "CROSSING_UNKNOWN_MARKING"
    }
  ]
}
---
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from adas_baselines.lane.intrusion import CameraProfile, _rotation_matrix

# ---------------------------------------------------------------------------
# Protocol constants – DO NOT TUNE
# ---------------------------------------------------------------------------

_VEHICLE_WIDTH_M: float = 1.80
_HALF_WIDTH_M: float = _VEHICLE_WIDTH_M / 2.0         # 0.90 m
_NEAR_MARGIN_M: float = 0.30                           # NEAR_LEFT/RIGHT threshold
_HOLD_NS: int = int(0.3e9)                             # 300 ms hold before reporting state
_LC_PERSIST_NS: int = int(0.5e9)                       # 500 ms sign-change persistence
_BOUNDARY_GATE_M: float = 1.0                          # lateral gate for boundary tracking
_FIT_X_MIN_M: float = 4.0                              # ground fit range
_FIT_X_MAX_M: float = 15.0
_FIT_MIN_POINTS: int = 3
_FIT_EVAL_X_M: float = 5.0                             # evaluation point


# ---------------------------------------------------------------------------
# Camera-profile loader (ported from Khang lane_ground.py)
# ---------------------------------------------------------------------------

_CAMERA_PROFILE_SCHEMA = "camera-profile-v1"
_PROFILE_FIELDS = (
    "camera_id",
    "image_width",
    "image_height",
    "fx",
    "fy",
    "cx",
    "cy",
    "distortion_coefficients",
    "camera_height_m",
    "camera_pitch_deg",
    "camera_yaw_deg",
    "camera_roll_deg",
    "camera_offset_from_vehicle_center_m",
    "calibration_method",
    "calibration_error",
)


def _profile_from_mapping(data: dict[str, Any]) -> CameraProfile:
    kw: dict[str, Any] = {}
    for key in _PROFILE_FIELDS:
        if key not in data:
            raise ValueError(f"camera profile missing field: {key}")
        kw[key] = data[key]
    kw["image_width"] = int(kw["image_width"])
    kw["image_height"] = int(kw["image_height"])
    for f in ("fx", "fy", "cx", "cy", "camera_height_m", "camera_pitch_deg",
              "camera_yaw_deg", "camera_roll_deg", "camera_offset_from_vehicle_center_m",
              "calibration_error"):
        kw[f] = float(kw[f])
    kw["distortion_coefficients"] = tuple(float(v) for v in kw["distortion_coefficients"])
    kw["calibration_method"] = str(kw["calibration_method"])
    kw["camera_id"] = str(kw["camera_id"])
    return CameraProfile(**kw)


def load_camera_profile(path: str | Path) -> CameraProfile:
    """Load a ``camera-profile-v1`` JSON and apply any sidecar overrides.

    The sidecar file ``<stem>.calibration.json`` (same directory) may supply:
    - ``camera_pitch_deg``: override the profile pitch
    - ``camera_yaw_deg``:   override the profile yaw
    - ``camera_height_m``:  override the camera height

    Args:
        path: path to the camera profile JSON.

    Returns:
        CameraProfile (dataclass from adas_baselines.lane.intrusion).
    """
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("camera profile must be a JSON object")
    profile = _profile_from_mapping(doc)

    side_path = p.with_name(p.stem + ".calibration.json")
    if side_path.is_file():
        side = json.loads(side_path.read_text(encoding="utf-8"))
        if isinstance(side, dict):
            overrides: dict[str, Any] = {}
            for field in ("camera_pitch_deg", "camera_yaw_deg", "camera_height_m"):
                if side.get(field) is not None:
                    overrides[field] = float(side[field])
            if overrides:
                d = profile.to_dict()
                d.update(overrides)
                d["distortion_coefficients"] = tuple(d["distortion_coefficients"])
                profile = CameraProfile(**d)
    return profile


# ---------------------------------------------------------------------------
# Ground projection (vectorised)
# ---------------------------------------------------------------------------

def _project_to_ground(
    points_px: np.ndarray,
    profile: CameraProfile,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised undistorted-pixel → ground (z=0, vehicle x-forward / y-left).

    Returns ``(xy, ok)`` where ``xy`` is (N, 2) float64 and ``ok`` is (N,) bool.
    Pixels whose ray does not intersect the ground in front of the camera are
    masked out (``ok=False``).
    """
    uv = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(uv).all(axis=1)
    uv_safe = np.where(ok[:, None], uv, 0.0)

    rot = np.asarray(_rotation_matrix(profile), dtype=np.float64)  # (3, 3)
    # camera ray in camera frame, then rotate to vehicle frame
    base = np.stack([
        np.ones(len(uv_safe)),
        -(uv_safe[:, 0] - profile.cx) / profile.fx,
        -(uv_safe[:, 1] - profile.cy) / profile.fy,
    ], axis=1)                                                       # (N, 3)
    d = base @ rot.T                                                  # (N, 3) vehicle dirs
    dz = d[:, 2]
    ok &= dz < -1e-9
    scale = np.where(ok, -profile.camera_height_m / np.where(ok, dz, -1.0), 0.0)
    ok &= scale > 0.0
    x_offset = profile.camera_offset_from_vehicle_center_m
    xy = np.stack([x_offset + scale * d[:, 0], scale * d[:, 1]], axis=1)
    return xy, ok


# ---------------------------------------------------------------------------
# Boundary fit
# ---------------------------------------------------------------------------

@dataclass
class BoundaryFit:
    """Least-squares y = a + b*x fit on boundary ground points in [4, 15] m."""
    y_at_5m: float     # lateral offset at x = 5 m (m, vehicle y-left convention)
    slope: float       # b (m/m)
    n_points: int

    def to_dict(self) -> dict:
        return asdict(self)


def fit_boundary(
    ground_points: Sequence[tuple[float, float]],
) -> BoundaryFit | None:
    """Fit y = a + b*x to ground points with x in [4, 15] m (>= 3 points required).

    Args:
        ground_points: sequence of (x, y) pairs in metres (vehicle frame).

    Returns:
        BoundaryFit or None if fewer than _FIT_MIN_POINTS points in range.
    """
    pts = [(float(x), float(y)) for x, y in ground_points
           if _FIT_X_MIN_M <= float(x) <= _FIT_X_MAX_M]
    if len(pts) < _FIT_MIN_POINTS:
        return None
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    # Least squares y = a + b*x
    A = np.stack([np.ones_like(xs), xs], axis=1)
    result = np.linalg.lstsq(A, ys, rcond=None)
    a, b = result[0]
    y_at_5m = float(a + b * _FIT_EVAL_X_M)
    return BoundaryFit(y_at_5m=y_at_5m, slope=float(b), n_points=len(pts))


# ---------------------------------------------------------------------------
# Boundary tracker (nearest y, gate 1.0 m)
# ---------------------------------------------------------------------------

class _BoundaryTracker:
    """Track a single boundary lateral offset across frames."""

    def __init__(self) -> None:
        self._y: float | None = None

    def update(self, candidate_y: float | None) -> float | None:
        """Update tracker with the new observation.

        If *candidate_y* is None or more than _BOUNDARY_GATE_M from the last
        tracked position, tracking is lost and None is returned.
        """
        if candidate_y is None or not math.isfinite(candidate_y):
            self._y = None
            return None
        if self._y is None or abs(candidate_y - self._y) <= _BOUNDARY_GATE_M:
            self._y = candidate_y
            return self._y
        # Outside gate – lose tracking
        self._y = None
        return None

    @property
    def tracked_y(self) -> float | None:
        return self._y


# ---------------------------------------------------------------------------
# Position-state hold filter
# ---------------------------------------------------------------------------

_STATES = ("CENTERED", "NEAR_LEFT", "NEAR_RIGHT", "CROSSING_LEFT", "CROSSING_RIGHT")


def _margin_to_raw_state(
    margin_left: float | None,
    margin_right: float | None,
) -> str | None:
    """Compute the instantaneous (unfiltered) position state from margins."""
    if margin_left is None and margin_right is None:
        return None
    # Determine which side is most constraining
    crossing_l = margin_left is not None and margin_left < 0
    crossing_r = margin_right is not None and margin_right < 0
    near_l = margin_left is not None and 0 <= margin_left < _NEAR_MARGIN_M
    near_r = margin_right is not None and 0 <= margin_right < _NEAR_MARGIN_M

    if crossing_l:
        return "CROSSING_LEFT"
    if crossing_r:
        return "CROSSING_RIGHT"
    if near_l:
        return "NEAR_LEFT"
    if near_r:
        return "NEAR_RIGHT"
    return "CENTERED"


class _HoldFilter:
    """Hold a state for _HOLD_NS before switching (suppresses flicker)."""

    def __init__(self) -> None:
        self._current: str | None = None
        self._candidate: str | None = None
        self._candidate_since_ns: int = 0

    def push(self, raw: str | None, t_ns: int) -> str | None:
        """Update with a new raw state at time *t_ns* (nanoseconds).

        Returns the held state to report.
        """
        if raw != self._candidate:
            self._candidate = raw
            self._candidate_since_ns = t_ns
        if raw == self._candidate and (t_ns - self._candidate_since_ns) >= _HOLD_NS:
            self._current = raw
        return self._current


# ---------------------------------------------------------------------------
# Lane-change sign-change detector (0.5 s persistence)
# ---------------------------------------------------------------------------

class _LaneChangeDetector:
    """Detect a sign change in the tracked boundary y-offset persisting 0.5 s.

    For left boundary: positive → negative means LANE_CHANGE_LEFT.
    For right boundary: negative → positive means LANE_CHANGE_RIGHT.
    """

    def __init__(self, side: str) -> None:
        assert side in ("left", "right"), side
        self._side = side
        self._sign_before: int | None = None   # last sign before a potential change
        self._new_sign: int | None = None       # current candidate new sign
        self._change_start_ns: int = 0
        self._event_emitted_at_ns: int | None = None  # avoid duplicate events

    def push(self, y: float | None, t_ns: int) -> bool:
        """Return True exactly once when a sign change persists >= _LC_PERSIST_NS.

        The event time is the first frame after the sign change began.
        """
        if y is None or not math.isfinite(y) or y == 0.0:
            return False

        sign = 1 if y > 0 else -1

        # Initialise
        if self._sign_before is None:
            self._sign_before = sign
            return False

        if sign == self._sign_before:
            # Back to original sign – reset
            self._new_sign = None
            self._event_emitted_at_ns = None
            return False

        # Sign has changed
        if self._new_sign != sign:
            self._new_sign = sign
            self._change_start_ns = t_ns
            self._event_emitted_at_ns = None

        elapsed = t_ns - self._change_start_ns
        if elapsed >= _LC_PERSIST_NS and self._event_emitted_at_ns is None:
            self._event_emitted_at_ns = t_ns
            self._sign_before = sign  # accept new sign as baseline
            return True

        return False


# ---------------------------------------------------------------------------
# Event dataclasses
# ---------------------------------------------------------------------------

@dataclass
class LaneEvent:
    """A single lane-crossing or lane-change event."""
    type: str          # LANE_CHANGE_LEFT | LANE_CHANGE_RIGHT | VIOLATION_SOLID_LEFT | …
    timestamp_ns: int
    severity: str      # LANE_CHANGE | VIOLATION_SOLID | CROSSING_UNKNOWN_MARKING

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SideState:
    margin_m: float | None
    boundary_y: float | None
    fit_n: int | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameLaneEvents:
    """Output of LaneEventEngine.update for a single frame."""
    timestamp_ns: int
    left: SideState
    right: SideState
    position_state: str | None
    events: list[LaneEvent]

    def to_dict(self) -> dict:
        return {
            "timestamp_ns": self.timestamp_ns,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "position_state": self.position_state,
            "events": [e.to_dict() for e in self.events],
        }


# ---------------------------------------------------------------------------
# Severity helper
# ---------------------------------------------------------------------------

def _event_severity_and_type(
    side: str,
    voted_marking: str | None,
    voted_multiplicity: str | None,
) -> tuple[str, str]:
    """Return (event_type, severity) for a lane-change event.

    severity:
        solid or double  → VIOLATION_SOLID
        broken           → LANE_CHANGE
        unknown          → CROSSING_UNKNOWN_MARKING
    """
    direction = "LEFT" if side == "left" else "RIGHT"
    if voted_marking in ("solid", "mixed") or voted_multiplicity == "double":
        sev = "VIOLATION_SOLID"
        etype = f"VIOLATION_SOLID_{direction}"
    elif voted_marking == "broken":
        sev = "LANE_CHANGE"
        etype = f"LANE_CHANGE_{direction}"
    else:
        sev = "CROSSING_UNKNOWN_MARKING"
        etype = f"CROSSING_UNKNOWN_MARKING_{direction}"
    return etype, sev


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class LaneEventEngine:
    """Per-frame lane-event engine implementing crossing_v1.

    Args:
        profile: CameraProfile used to project lane boundary pixels to ground.

    Call ``update`` once per frame with the latest detector / marker outputs.
    """

    def __init__(self, profile: CameraProfile) -> None:
        self._profile = profile
        self._trackers = {"left": _BoundaryTracker(), "right": _BoundaryTracker()}
        self._hold = _HoldFilter()
        self._lc_detectors = {
            "left": _LaneChangeDetector("left"),
            "right": _LaneChangeDetector("right"),
        }

    def update(
        self,
        t_ns: int,
        lanes: list[dict],
        ego_left_idx: int,
        ego_right_idx: int,
        marking_left: Any | None,
        marking_right: Any | None,
    ) -> FrameLaneEvents:
        """Process one frame.

        Args:
            t_ns:           frame timestamp in nanoseconds.
            lanes:          list of ``{"pts": ndarray}`` lane dicts.
            ego_left_idx:   index of the left ego boundary in *lanes*.
            ego_right_idx:  index of the right ego boundary in *lanes*.
            marking_left:   voted MarkDecision (or duck-type with .type / .multiplicity)
                            for the left boundary; None if unavailable.
            marking_right:  same for right.

        Returns:
            FrameLaneEvents with margins, position state, and any new events.
        """
        profile = self._profile
        side_states: dict[str, SideState] = {}
        margin_vals: dict[str, float | None] = {}

        for side, idx in (("left", ego_left_idx), ("right", ego_right_idx)):
            pts_px = np.asarray(lanes[idx]["pts"], dtype=np.float64) if 0 <= idx < len(lanes) else None
            fit: BoundaryFit | None = None

            if pts_px is not None and len(pts_px) >= 2:
                xy, ok = _project_to_ground(pts_px, profile)
                gpts = [(float(xy[i, 0]), float(xy[i, 1])) for i in range(len(xy)) if ok[i]]
                fit = fit_boundary(gpts)

            y_tracked = self._trackers[side].update(fit.y_at_5m if fit else None)

            if y_tracked is not None:
                margin = (y_tracked - _HALF_WIDTH_M) if side == "left" else (-y_tracked - _HALF_WIDTH_M)
            else:
                margin = None

            margin_vals[side] = margin
            side_states[side] = SideState(
                margin_m=margin,
                boundary_y=y_tracked,
                fit_n=fit.n_points if fit else None,
            )

        # Position state with hold filter
        raw_state = _margin_to_raw_state(margin_vals["left"], margin_vals["right"])
        held_state = self._hold.push(raw_state, t_ns)

        # Lane-change event detection
        events: list[LaneEvent] = []
        for side in ("left", "right"):
            y_tracked = self._trackers[side].tracked_y
            changed = self._lc_detectors[side].push(y_tracked, t_ns)
            if changed:
                mk = marking_left if side == "left" else marking_right
                mk_type = getattr(mk, "type", None) if mk else None
                mk_mult = getattr(mk, "multiplicity", None) if mk else None
                etype, sev = _event_severity_and_type(side, mk_type, mk_mult)
                events.append(LaneEvent(type=etype, timestamp_ns=t_ns, severity=sev))

        return FrameLaneEvents(
            timestamp_ns=t_ns,
            left=side_states["left"],
            right=side_states["right"],
            position_state=held_state,
            events=events,
        )


# ---------------------------------------------------------------------------
# Helpers for a73 script integration (stubs – filled when a73 script exists)
# ---------------------------------------------------------------------------

def imu_candidate(
    lat_disp_m: float,
    heading_delta_deg: float,
    duration_s: float,
) -> bool:
    """Return True if this window meets the IMU-candidate criteria from the protocol.

    Criteria: lateral displacement >= 2.5 m, heading returns within 3 deg,
    window duration 3..8 s.

    This stub will be used by the a73 drive-report script.
    """
    return (
        lat_disp_m >= 2.5
        and abs(heading_delta_deg) <= 3.0
        and 3.0 <= duration_s <= 8.0
    )


def score_crossing(
    events: list[dict],
    silver: list[dict],
    dt_match_ns: int = int(1.5e9),
) -> dict[str, Any]:
    """Match detector events to silver labels within ±1.5 s.

    Returns dict with keys: recall, precision, direction_accuracy.
    Stub implementation – used by a73 evaluation script.
    """
    matched_silver: set[int] = set()
    matched_events: set[int] = set()
    direction_ok = 0

    for ei, ev in enumerate(events):
        ev_t = ev["timestamp_ns"]
        ev_dir = "LEFT" if "LEFT" in ev["type"] else "RIGHT"
        for si, sv in enumerate(silver):
            if si in matched_silver:
                continue
            sv_t = sv["timestamp_ns"]
            sv_dir = sv.get("direction", "")
            if abs(ev_t - sv_t) <= dt_match_ns and sv_dir == ev_dir:
                matched_silver.add(si)
                matched_events.add(ei)
                direction_ok += 1
                break

    tp = len(matched_silver)
    recall = tp / len(silver) if silver else float("nan")
    precision = tp / len(events) if events else float("nan")
    direction_acc = direction_ok / tp if tp else float("nan")
    return {"recall": recall, "precision": precision, "direction_accuracy": direction_acc, "tp": tp}


def parity_score(
    phone_events: list[dict],
    pc_events: list[dict],
    dt_ns: int = int(0.5e9),
) -> float:
    """Fraction of phone events matched in PC events within ±0.5 s (parity metric).

    Stub – used by a73 parity comparison script.
    """
    if not phone_events:
        return float("nan")
    matched = 0
    for pe in phone_events:
        pt = pe["timestamp_ns"]
        pd = "LEFT" if "LEFT" in pe.get("type", "") else "RIGHT"
        for ce in pc_events:
            ct = ce["timestamp_ns"]
            cd = "LEFT" if "LEFT" in ce.get("type", "") else "RIGHT"
            if abs(pt - ct) <= dt_ns and pd == cd:
                matched += 1
                break
    return matched / len(phone_events)
