"""Ego-lane corridor model: centre-line fit, hold/virtual, track assignment.

Vehicle frame: x-forward, y-left, z-up (metres). Pure numpy; no runtime wiring.
"""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Sequence

import numpy as np

from adas_baselines.lane.intrusion import (
    CameraProfile,
    LaneIntrusionError,
    _rotation_matrix,
    project_image_points_to_ground,
)
from lane_ground import _project_side, detection_ground_contact

# Defaults / gates (documented sources in CURSOR_TASK)
DEFAULT_LANE_WIDTH_M = 3.5  # source "default"
WIDTH_MIN_M = 2.5
WIDTH_MAX_M = 4.5
MAX_WIDTH_JUMP_M = 0.5
EMA_ALPHA = 0.3
HOLD_MS = 2000.0
FIT_X_RANGE_M = (5.0, 40.0)
HORIZON_S = 2.0
STRADDLE_EGO_FRAC = 0.30
VRU_LABELS = {"pedestrian", "rider", "bicycle", "motorcycle"}
WATCH_MAX_X_M = 40.0
CORRIDOR_MAX_X_M = 80.0  # polygons / adjacent-lane search range
ASSIGN_MAX_X_M = 150.0  # objects are binned up to here (88 m = 4 s at 80 km/h); beyond -> outside
FAR_CONF_X_M = 80.0  # assignment confidence x0.5 beyond this (ground-plane range error grows with distance)
# only road users get a lane bin; traffic signs/lights are not TTC or cut-in targets (BDD100K class names)
# conservative (small) object heights in metres -> lower bound of range from box height when the contact ray misses
# the ground (object above the flat-road horizon: far away on a rising road)
MIN_HEIGHT_M = {"car": 1.3, "truck": 2.0, "bus": 2.5, "train": 2.5, "pedestrian": 1.0, "rider": 1.0,
                "motorcycle": 1.0, "bicycle": 1.0}
ROAD_USER_LABELS = {"pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"}
SESSION_HISTORY_MAX = 6000  # accepted measurements kept for session medians (10 min at 10 fps)

_CURVATURE_MODES = frozenset({"straight", "hold_shape", "ego_motion"})


def _r4(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _y_at(points: Sequence[Sequence[float]], x: float) -> float | None:
    if len(points) < 2:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1 or x1 <= x <= x0:
            if x1 == x0:
                return float(y0)
            t = (x - x0) / (x1 - x0)
            return float(y0 + t * (y1 - y0))
    return None


def _restrict_x(points: Sequence[Sequence[float]], x_lo: float, x_hi: float) -> list[list[float]]:
    out = [[float(p[0]), float(p[1])] for p in points if x_lo <= float(p[0]) <= x_hi]
    out.sort(key=lambda p: p[0])
    return out


def _measure_width_and_center(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> tuple[float, list[list[float]]] | None:
    """Return (width, centre_points [[x,y],...]) or None if not enough samples."""
    x_lo, x_hi = FIT_X_RANGE_M
    left_r = _restrict_x(left, x_lo, x_hi)
    right_r = _restrict_x(right, x_lo, x_hi)
    if len(left_r) < 3 or len(right_r) < 3:
        return None
    lo = max(left_r[0][0], right_r[0][0])
    hi = min(left_r[-1][0], right_r[-1][0])
    if hi < lo:
        return None
    la, ra = np.asarray(left_r), np.asarray(right_r)
    xs = np.unique(np.concatenate((la[:, 0], ra[:, 0])))
    xs = xs[(xs >= lo) & (xs <= hi)]
    if len(xs) < 3:
        xs = np.linspace(lo, hi, max(3, min(15, int((hi - lo) / 2) + 1)))
    # xs lie inside both boundaries' x ranges, so linear interpolation never extrapolates
    yl = np.interp(xs, la[:, 0], la[:, 1])
    yr = np.interp(xs, ra[:, 0], ra[:, 1])
    centres = np.stack((xs, 0.5 * (yl + yr)), axis=1).tolist()
    return float(np.median(yl - yr)), centres

def _fit_centerline(centres: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    xs = np.asarray([p[0] for p in centres], dtype=float)
    ys = np.asarray([p[1] for p in centres], dtype=float)
    deg = 1 if len(centres) < 4 else 2
    coeffs = np.polyfit(xs, ys, deg)
    if deg == 1:
        c1, c0 = float(coeffs[0]), float(coeffs[1])
        return c0, c1, 0.0
    c2, c1, c0 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    return c0, c1, c2


def _center_y(coeffs: tuple[float, float, float], x: float) -> float:
    c0, c1, c2 = coeffs
    return c0 + c1 * x + c2 * x * x


def ground_to_image(
    points_xy: Sequence[Sequence[float]], profile: CameraProfile
) -> list[list[float]]:
    """Inverse of project_image_points_to_ground. Drops points behind the camera."""
    rotation = _rotation_matrix(profile)
    rt = (
        (rotation[0][0], rotation[1][0], rotation[2][0]),
        (rotation[0][1], rotation[1][1], rotation[2][1]),
        (rotation[0][2], rotation[1][2], rotation[2][2]),
    )
    origin = (
        profile.camera_offset_from_vehicle_center_m,
        0.0,
        profile.camera_height_m,
    )
    out: list[list[float]] = []
    for pt in points_xy:
        x, y = float(pt[0]), float(pt[1])
        rel = (x - origin[0], y - origin[1], 0.0 - origin[2])
        bx = rt[0][0] * rel[0] + rt[0][1] * rel[1] + rt[0][2] * rel[2]
        by = rt[1][0] * rel[0] + rt[1][1] * rel[1] + rt[1][2] * rel[2]
        bz = rt[2][0] * rel[0] + rt[2][1] * rel[1] + rt[2][2] * rel[2]
        cam_x, cam_y, cam_z = -by, -bz, bx
        if cam_z <= 1e-9:
            continue
        u = profile.fx * (cam_x / cam_z) + profile.cx
        v = profile.fy * (cam_y / cam_z) + profile.cy
        if not (math.isfinite(u) and math.isfinite(v)):
            continue
        out.append([float(u), float(v)])
    return out


def _propagate_coeffs_ego_motion(
    coeffs: tuple[float, float, float],
    ego_motion: dict[str, Any],
    dt_s: float,
) -> tuple[float, float, float]:
    if dt_s <= 0:
        return coeffs
    yaw_rate = ego_motion.get("yaw_rate_rps")
    speed = ego_motion.get("speed_mps")
    if yaw_rate is None or speed is None:
        return coeffs
    theta = float(yaw_rate) * dt_s
    s = float(speed) * dt_s
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    xs = np.linspace(FIT_X_RANGE_M[0], FIT_X_RANGE_M[1], 20)
    new_pts: list[list[float]] = []
    for x in xs:
        y = _center_y(coeffs, float(x))
        x_new = cos_t * (x - s) + sin_t * y
        y_new = -sin_t * (x - s) + cos_t * y
        if x_new > 0:
            new_pts.append([x_new, y_new])
    if len(new_pts) < 3:
        return coeffs
    return _fit_centerline(new_pts)

class EgoCorridor:
    def __init__(
        self,
        *,
        cold_start_width_m: float | None = None,
        width_source: str = "default",
        hold_ms: float = HOLD_MS,
        ema_alpha: float = EMA_ALPHA,
        curvature_mode: str = "hold_shape",
    ) -> None:
        if curvature_mode not in _CURVATURE_MODES:
            raise ValueError(f"curvature_mode must be one of {sorted(_CURVATURE_MODES)}")
        self.cold_start_width_m = cold_start_width_m
        self.hold_ms = float(hold_ms)
        self.ema_alpha = float(ema_alpha)
        self.curvature_mode = curvature_mode
        self.width_m = (
            float(cold_start_width_m) if cold_start_width_m is not None else float(DEFAULT_LANE_WIDTH_M)
        )
        self.coeffs: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.source: str = "virtual"
        if cold_start_width_m is not None:
            self.width_source = "cold_start_param"
        else:
            self.width_source = "default" if width_source == "default" else width_source
        self.last_detected_ns: int | None = None
        self.adjacent_left: str = "none"
        self.adjacent_right: str = "none"
        self._accepted_widths: list[float] = []
        # accepted (c0, c1): their session median is the learned lane pose of the virtual lane (absorbs residual camera yaw)
        self._accepted_pose: list[tuple[float, float]] = []
        self._last_update_ns: int | None = None
        self._reject_reason: str | None = None
        self._confidence: float = 0.2
        self._ever_detected: bool = False

    def session_median_width_m(self) -> float | None:
        if not self._accepted_widths:
            return None
        return float(median(self._accepted_widths))

    def _age_ms(self, timestamp_ns: int) -> float | None:
        if self.last_detected_ns is None:
            return None
        return (timestamp_ns - self.last_detected_ns) / 1e6

    def session_median_pose(self) -> tuple[float, float] | None:
        if not self._accepted_pose:
            return None
        return (
            float(median(p[0] for p in self._accepted_pose)),
            float(median(p[1] for p in self._accepted_pose)),
        )

    def _set_virtual(self) -> None:
        self.source = "virtual"
        pose = self.session_median_pose()
        # straight lane at the learned median offset/heading (A73: lanes head ~-0.06 at yaw 0 -> uncorrected camera yaw)
        self.coeffs = (0.0, 0.0, 0.0) if pose is None else (pose[0], pose[1], 0.0)
        self.adjacent_left = "assumed"
        self.adjacent_right = "assumed"
        med = self.session_median_width_m()
        if med is not None:
            self.width_m = med
            self.width_source = "session_median"
        elif self.cold_start_width_m is not None:
            self.width_m = float(self.cold_start_width_m)
            self.width_source = "cold_start_param"
        else:
            self.width_m = float(DEFAULT_LANE_WIDTH_M)
            self.width_source = "default"
        self._confidence = 0.2

    def _set_held(self, timestamp_ns: int, ego_motion: dict | None) -> None:
        self.source = "held"
        age_ms = self._age_ms(timestamp_ns) or 0.0
        frac = min(1.0, max(0.0, age_ms / self.hold_ms))
        self._confidence = 0.9 - 0.6 * frac
        if self.curvature_mode == "straight":
            c0, _, _ = self.coeffs
            self.coeffs = (c0, 0.0, 0.0)
        elif self.curvature_mode == "ego_motion":
            if (
                ego_motion
                and ego_motion.get("yaw_rate_rps") is not None
                and ego_motion.get("speed_mps") is not None
            ):
                dt_s = 0.0
                if self._last_update_ns is not None:
                    dt_s = max(0.0, (timestamp_ns - self._last_update_ns) / 1e9)
                self.coeffs = _propagate_coeffs_ego_motion(self.coeffs, ego_motion, dt_s)

    def _update_adjacent(
        self,
        lane_row: dict[str, Any],
        profile: CameraProfile,
        width: float,
        coeffs: tuple[float, float, float],
    ) -> None:
        band = 0.6 * width
        target = 1.5 * width
        lo, hi = target - band, target + band
        left_hit = False
        right_hit = False
        for lane in lane_row.get("lanes") or []:
            if lane.get("ego_side") != "other":
                continue
            pts_px = lane.get("points_px") or []
            if len(pts_px) < 2:
                continue
            ground = _project_side(
                [[float(p[0]), float(p[1])] for p in pts_px],
                profile,
                max_range_m=CORRIDOR_MAX_X_M,
            )
            x_lo, x_hi = FIT_X_RANGE_M
            ground = _restrict_x(ground, x_lo, x_hi)
            if len(ground) < 1:
                continue
            offsets = [p[1] - _center_y(coeffs, p[0]) for p in ground]
            off = float(median(offsets))
            if lo <= off <= hi:
                left_hit = True
            if -hi <= off <= -lo:
                right_hit = True
        self.adjacent_left = "detected" if left_hit else "none"
        self.adjacent_right = "detected" if right_hit else "none"

    def update(
        self,
        lane_ground: dict | None,
        lane_row: dict | None,
        profile: CameraProfile,
        timestamp_ns: int,
        ego_motion: dict | None = None,
        *,
        calibration_valid: bool = True,
    ) -> dict[str, Any]:
        self._reject_reason = None
        measured = False
        meas_width: float | None = None
        meas_coeffs: tuple[float, float, float] | None = None

        valid = bool(lane_ground and lane_ground.get("valid") is True)
        if valid:
            left = lane_ground.get("left_boundary_ground_points_m") or []
            right = lane_ground.get("right_boundary_ground_points_m") or []
            measured_pack = _measure_width_and_center(left, right)
            if measured_pack is not None:
                width, centres = measured_pack
                if not (WIDTH_MIN_M <= width <= WIDTH_MAX_M):
                    self._reject_reason = "WIDTH_OUT_OF_RANGE"
                elif self.source == "detected" and abs(width - self.width_m) > MAX_WIDTH_JUMP_M:
                    self._reject_reason = "WIDTH_JUMP"
                else:
                    measured = True
                    meas_width = width
                    meas_coeffs = _fit_centerline(centres)

        if measured and meas_width is not None and meas_coeffs is not None:
            if not self._ever_detected or self.source == "virtual":
                # first measurement, or re-acquisition after the virtual fallback: do not blend with the placeholder lane
                self.width_m = meas_width
                self.coeffs = meas_coeffs
            else:
                a = self.ema_alpha
                self.width_m = a * meas_width + (1.0 - a) * self.width_m
                self.coeffs = (
                    a * meas_coeffs[0] + (1.0 - a) * self.coeffs[0],
                    a * meas_coeffs[1] + (1.0 - a) * self.coeffs[1],
                    a * meas_coeffs[2] + (1.0 - a) * self.coeffs[2],
                )
            self._accepted_widths.append(float(meas_width))
            self._accepted_pose.append((float(meas_coeffs[0]), float(meas_coeffs[1])))
            if len(self._accepted_widths) > SESSION_HISTORY_MAX:
                del self._accepted_widths[0], self._accepted_pose[0]
            self.source = "detected"
            self.width_source = "measured"
            self.last_detected_ns = int(timestamp_ns)
            self._ever_detected = True
            self._confidence = 0.9
            if lane_row is not None:
                self._update_adjacent(lane_row, profile, self.width_m, self.coeffs)
        else:
            can_hold = (
                self._ever_detected
                and self.last_detected_ns is not None
                and (timestamp_ns - self.last_detected_ns) <= self.hold_ms * 1e6
            )
            if can_hold:
                self._set_held(timestamp_ns, ego_motion)
            else:
                self._set_virtual()

        if not calibration_valid:
            self._confidence *= 0.5

        self._last_update_ns = int(timestamp_ns)
        return self.state_dict(timestamp_ns=timestamp_ns)

    def state_dict(self, *, timestamp_ns: int | None = None) -> dict[str, Any]:
        ts = timestamp_ns if timestamp_ns is not None else self._last_update_ns
        age = self._age_ms(ts) if ts is not None else None
        return {
            "source": self.source,
            "confidence": _r4(self._confidence),
            "width_m": _r4(self.width_m),
            "width_source": self.width_source,
            "centerline_coeffs": [_r4(self.coeffs[0]), _r4(self.coeffs[1]), _r4(self.coeffs[2])],
            "adjacent_left": self.adjacent_left,
            "adjacent_right": self.adjacent_right,
            "age_ms": _r4(age) if age is not None else None,
            "reject_reason": self._reject_reason,
        }

    def ground_polygons(
        self, x_max_m: float = CORRIDOR_MAX_X_M, step_m: float = 2.0
    ) -> dict[str, list[list[float]]]:
        xs = list(np.arange(2.0, float(x_max_m) + 1e-9, float(step_m)))
        if not xs or xs[-1] < x_max_m - 1e-9:
            xs.append(float(x_max_m))
        w = self.width_m
        half = 0.5 * w
        left_side: list[list[float]] = []
        right_side: list[list[float]] = []
        for x in xs:
            yc = _center_y(self.coeffs, float(x))
            left_side.append([float(x), yc + half])
            right_side.append([float(x), yc - half])
        ego = left_side + right_side[::-1] + [left_side[0]]
        out: dict[str, list[list[float]]] = {
            "ego": [[_r4(p[0]), _r4(p[1])] for p in ego],
        }
        if self.adjacent_left != "none":
            left_outer: list[list[float]] = []
            left_inner: list[list[float]] = []
            for x in xs:
                yc = _center_y(self.coeffs, float(x))
                left_outer.append([float(x), yc + 1.5 * w])
                left_inner.append([float(x), yc + 0.5 * w])
            ring = left_outer + left_inner[::-1] + [left_outer[0]]
            out["adj_left"] = [[_r4(p[0]), _r4(p[1])] for p in ring]
        if self.adjacent_right != "none":
            right_inner: list[list[float]] = []
            right_outer: list[list[float]] = []
            for x in xs:
                yc = _center_y(self.coeffs, float(x))
                right_inner.append([float(x), yc - 0.5 * w])
                right_outer.append([float(x), yc - 1.5 * w])
            ring = right_inner + right_outer[::-1] + [right_inner[0]]
            out["adj_right"] = [[_r4(p[0]), _r4(p[1])] for p in ring]
        return out

    def image_polygons(self, profile: CameraProfile, **kw: Any) -> dict[str, list[list[float]]]:
        ground = self.ground_polygons(**kw)
        return {k: ground_to_image(v, profile) for k, v in ground.items()}

    def classify_lateral(self, x_m: float, y_m: float) -> str:
        yc = _center_y(self.coeffs, float(x_m))
        w = self.width_m
        dy = float(y_m) - yc
        half = 0.5 * w
        if abs(dy) <= half:
            return "ego"
        if half < dy <= 1.5 * w:
            return "adj_left" if self.adjacent_left != "none" else "watch_left"
        if -1.5 * w <= dy < -half:
            return "adj_right" if self.adjacent_right != "none" else "watch_right"
        if 1.5 * w < dy <= 2.5 * w:
            return "watch_left"
        if -2.5 * w <= dy < -1.5 * w:
            return "watch_right"
        return "outside"


class TrackHistory:
    """Per-key (t_ns, x, y) samples for lateral velocity."""

    def __init__(self) -> None:
        self._samples: dict[str, list[tuple[int, float, float]]] = {}
        self._last_seen: dict[str, int] = {}

    def observe(self, key: str, timestamp_ns: int, x: float, y: float) -> None:
        self._last_seen[key] = timestamp_ns
        buf = self._samples.setdefault(key, [])
        buf.append((int(timestamp_ns), float(x), float(y)))
        cutoff = timestamp_ns - int(1e9)
        buf[:] = [s for s in buf if s[0] >= cutoff][-10:]
        stale = [k for k, t in self._last_seen.items() if timestamp_ns - t > int(2e9)]
        for k in stale:
            self._samples.pop(k, None)
            self._last_seen.pop(k, None)

    def lateral_velocity_mps(self, key: str) -> float | None:
        buf = self._samples.get(key) or []
        if len(buf) < 3:
            return None
        t0 = buf[0][0]
        span_s = (buf[-1][0] - t0) / 1e9
        if span_s < 0.2:
            return None
        ts = np.asarray([(s[0] - t0) / 1e9 for s in buf], dtype=float)
        ys = np.asarray([s[2] for s in buf], dtype=float)
        t_mean = float(ts.mean())
        y_mean = float(ys.mean())
        var_t = float(((ts - t_mean) ** 2).sum())
        if var_t <= 1e-12:
            return None
        cov = float(((ts - t_mean) * (ys - y_mean)).sum())
        return cov / var_t

def _bbox_ground_y_span(
    det: dict[str, Any], profile: CameraProfile, x_fallback: float
) -> tuple[float, float] | None:
    box = det.get("bbox_xyxy_px")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    x1, _y1, x2, y2 = (float(v) for v in box)
    try:
        bl = project_image_points_to_ground(((x1, y2),), profile)[0]
        br = project_image_points_to_ground(((x2, y2),), profile)[0]
    except LaneIntrusionError:
        return None
    ys = sorted((float(bl[1]), float(br[1])))
    return ys[0], ys[1]


def _range_lower_bound_m(obj: dict[str, Any], label: str, profile: CameraProfile) -> float | None:
    box = obj.get("bbox_xyxy_px")
    h_min = MIN_HEIGHT_M.get(label)
    if h_min is None or not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    h_px = float(box[3]) - float(box[1])
    if h_px <= 0:
        return None
    return profile.fy * h_min / h_px


def _overlap_fraction(y_min: float, y_max: float, ego_lo: float, ego_hi: float) -> float:
    span = y_max - y_min
    if span <= 1e-12:
        return 0.0
    ov = max(0.0, min(y_max, ego_hi) - max(y_min, ego_lo))
    return ov / span


def _finalize_bin(
    bin_name: str,
    predicted_bin: str,
    label: str,
    is_tw: bool,
    x: float,
) -> str:
    if x > ASSIGN_MAX_X_M:
        return "outside"
    if bin_name in {"watch_left", "watch_right", "outside"}:
        if predicted_bin in {"ego", "adj_left", "adj_right"}:
            return "watch"
        if (
            bin_name in {"watch_left", "watch_right"}
            and (label in VRU_LABELS or is_tw)
            and x <= WATCH_MAX_X_M
        ):
            return "watch"
        if bin_name in {"watch_left", "watch_right"}:
            return "outside"
    return bin_name


def assign_tracks(
    corridor: EgoCorridor,
    track_row: dict[str, Any],
    profile: CameraProfile,
    history: TrackHistory,
    timestamp_ns: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    corr_conf = float(corridor.state_dict().get("confidence") or 0.0)

    items: list[tuple[str, str | None, str, dict[str, Any], bool]] = []
    for det in track_row.get("detections") or []:
        tid = det.get("track_id")
        if tid is None or str(det.get("label") or "") not in ROAD_USER_LABELS:
            continue
        items.append((str(tid), str(tid), str(det.get("label") or ""), det, False))
    for unit in track_row.get("two_wheelers") or []:
        uid = unit.get("group_id")
        if uid is None:
            continue
        label = str(unit.get("subtype") or unit.get("label") or "two_wheeler")
        tid = unit.get("track_id")
        items.append((f"tw:{uid}", None if tid is None else str(tid), label, unit, True))

    for key, track_id, label, obj, is_tw in items:
        contact = detection_ground_contact(obj, profile)
        if contact is None:
            far = _range_lower_bound_m(obj, label, profile)
            far_out = far is not None and far > ASSIGN_MAX_X_M
            rows.append(
                {
                    "key": key,
                    "track_id": track_id,
                    "label": label,
                    "bin": "outside" if far_out else "unknown",
                    "lateral_m": None,
                    "longitudinal_m": None,
                    "lateral_offset_from_center_m": None,
                    "overlap_ego": None,
                    "straddling": False,
                    "lateral_velocity_mps": None,
                    "predicted_bin": None,
                    "confidence": _r4(corr_conf * 0.5),
                    "reason": "FAR_BY_SIZE" if far_out else "NO_GROUND_CONTACT",
                }
            )
            continue
        x_m, y_m = float(contact[0]), float(contact[1])
        history.observe(key, timestamp_ns, x_m, y_m)
        v_lat = history.lateral_velocity_mps(key)
        bin_name = corridor.classify_lateral(x_m, y_m)
        straddling = False
        overlap_ego = 0.0
        span = _bbox_ground_y_span(obj, profile, x_m)
        yc = _center_y(corridor.coeffs, x_m)
        half = 0.5 * corridor.width_m
        ego_lo, ego_hi = yc - half, yc + half
        if span is not None:
            overlap_ego = _overlap_fraction(span[0], span[1], ego_lo, ego_hi)
            if bin_name in {"adj_left", "adj_right"} and overlap_ego >= STRADDLE_EGO_FRAC:
                bin_name = "ego"
                straddling = True
        if v_lat is None:
            predicted_bin = corridor.classify_lateral(x_m, y_m)
        else:
            predicted_bin = corridor.classify_lateral(x_m, y_m + float(v_lat) * HORIZON_S)
        final_bin = _finalize_bin(bin_name, predicted_bin, label, is_tw, x_m)
        conf = corr_conf * (0.5 if v_lat is None else 1.0) * (0.5 if x_m > FAR_CONF_X_M else 1.0)
        rows.append(
            {
                "key": key,
                "track_id": track_id,
                "label": label,
                "bin": final_bin,
                "lateral_m": _r4(y_m),
                "longitudinal_m": _r4(x_m),
                "lateral_offset_from_center_m": _r4(y_m - yc),
                "overlap_ego": _r4(overlap_ego),
                "straddling": bool(straddling),
                "lateral_velocity_mps": _r4(v_lat),
                "predicted_bin": predicted_bin,
                "confidence": _r4(conf),
                "reason": None,
            }
        )
    return rows


def corridor_frame_record(
    corridor_state: dict[str, Any],
    assignments: list[dict[str, Any]],
    frame_id: str,
    timestamp_ns: int,
    profile_id: str | None,
    polygons_ground: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "corridor_frame_v1",
        "frame_id": str(frame_id),
        "timestamp_ns": int(timestamp_ns),
        "camera_profile_id": profile_id,
        "corridor": {
            "source": corridor_state["source"],
            "confidence": corridor_state["confidence"],
            "width_m": corridor_state["width_m"],
            "width_source": corridor_state["width_source"],
            "centerline_coeffs": list(corridor_state["centerline_coeffs"]),
            "adjacent_left": corridor_state["adjacent_left"],
            "adjacent_right": corridor_state["adjacent_right"],
            "age_ms": corridor_state.get("age_ms"),
            "reject_reason": corridor_state.get("reject_reason"),
        },
        "polygons_ground_m": polygons_ground,
        "assignments": assignments,
    }
