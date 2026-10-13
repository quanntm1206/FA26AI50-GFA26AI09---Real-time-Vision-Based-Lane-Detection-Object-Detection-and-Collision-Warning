"""Lane-geometry + IMU self-calibration for dashcam camera profiles.

Methods match the A73 camera-profile calibration sidecar notes:

* Pitch: per straight frame, pitch that makes ego boundaries parallel on the
  ground (width(25 m) / width(10 m) = 1); session median + IQR.
* Yaw: with yaw=0, fit ego-lane centre on ground;
  camera_yaw_deg = -atan(median heading).
* Roll: median gravity roll from IMU accel while speed > 3 m/s
  (roll_deg = atan2(ax, az); positive = right-side-down).
* Height: h = h0 * lane_width_prior / median_width(h0).

self_calibrate always leaves calibration_valid=False; cross-cue validation
(see validate.py) may promote it on holdout sessions only.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from typing import Any, Callable, Sequence

import numpy as np

from adas_baselines.lane.intrusion import (
    CameraProfile,
    LaneIntrusionError,
    _rotation_matrix,
    project_image_points_to_ground,
)

LANE_WIDTH_PRIOR_M = 3.75
LANE_WIDTH_PRIOR_SIGMA_M = 0.15
DEFAULT_MIN_CONF = 0.5
DEFAULT_MAX_HEADING = 0.05
NEAR_X_M = 10.0
FAR_X_M = 25.0
WIDTH_BAND_LO_M = 10.0
WIDTH_BAND_HI_M = 20.0
MIN_SPEED_MPS = 3.0

SELF_CALIB_METHOD = "self-calibrated (lane geometry + IMU), not surveyed"


def _iqr(values: Sequence[float]) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))]


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def profile_from_dict(data: dict[str, Any]) -> CameraProfile:
    return CameraProfile(
        camera_id=str(data["camera_id"]),
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        fx=float(data["fx"]),
        fy=float(data["fy"]),
        cx=float(data["cx"]),
        cy=float(data["cy"]),
        distortion_coefficients=tuple(float(v) for v in data["distortion_coefficients"]),
        camera_height_m=float(data["camera_height_m"]),
        camera_pitch_deg=float(data["camera_pitch_deg"]),
        camera_yaw_deg=float(data["camera_yaw_deg"]),
        camera_roll_deg=float(data["camera_roll_deg"]),
        camera_offset_from_vehicle_center_m=float(
            data.get("camera_offset_from_vehicle_center_m", 0.0)
        ),
        calibration_method=str(data.get("calibration_method") or SELF_CALIB_METHOD),
        calibration_error=float(data.get("calibration_error", 0.0)),
    )


def profile_to_dict(profile: CameraProfile, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    doc = profile.to_dict()
    doc["distortion_coefficients"] = list(doc["distortion_coefficients"])
    meta = meta or {}
    doc["schema"] = meta.get("schema", "camera-profile-v1")
    doc["calibration_valid"] = bool(meta.get("calibration_valid", False))
    if "source" in meta:
        doc["source"] = meta["source"]
    if "notes" in meta and meta["notes"] is not None:
        doc["notes"] = meta["notes"]
    return doc


def _import_lane_ground() -> dict[str, Callable[..., Any]] | None:
    runtime = os.environ.get("KHANG_RUNTIME_DIR")
    if not runtime:
        return None
    path = str(runtime)
    if path not in sys.path:
        sys.path.insert(0, path)
    import lane_ground  # type: ignore

    return {
        "project_points_to_ground_np": lane_ground.project_points_to_ground_np,
        "detection_ground_contact": lane_ground.detection_ground_contact,
        "load_camera_profile": lane_ground.load_camera_profile,
    }


def project_points_to_ground_np(
    points_px: Any, profile: CameraProfile
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ground projection (same maths as runtime/lane_ground.py)."""
    helpers = _import_lane_ground()
    if helpers is not None:
        return helpers["project_points_to_ground_np"](points_px, profile)

    uv = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(uv).all(axis=1)
    uv = np.where(ok[:, None], uv, 0.0)
    rot = np.asarray(_rotation_matrix(profile), dtype=np.float64)
    base = np.stack(
        (
            np.ones(len(uv)),
            -(uv[:, 0] - profile.cx) / profile.fx,
            -(uv[:, 1] - profile.cy) / profile.fy,
        ),
        axis=1,
    )
    d = base @ rot.T
    dz = d[:, 2]
    ok = ok & (dz < -1e-9)
    scale = np.where(ok, -profile.camera_height_m / np.where(ok, dz, -1.0), 0.0)
    ok = ok & (scale > 0)
    xy = np.stack(
        (
            profile.camera_offset_from_vehicle_center_m + scale * d[:, 0],
            scale * d[:, 1],
        ),
        axis=1,
    )
    return xy, ok


def detection_ground_contact(
    det: dict[str, Any], profile: CameraProfile
) -> tuple[float, float] | None:
    helpers = _import_lane_ground()
    if helpers is not None:
        return helpers["detection_ground_contact"](det, profile)
    cp = det.get("contact_point_px")
    if not isinstance(cp, (list, tuple)) or len(cp) != 2:
        return None
    try:
        xyz = project_image_points_to_ground(((float(cp[0]), float(cp[1])),), profile)[0]
    except LaneIntrusionError:
        return None
    return float(xyz[0]), float(xyz[1])


def ground_to_image(
    points_xy: Sequence[Sequence[float]], profile: CameraProfile
) -> list[list[float]]:
    """Inverse of project_image_points_to_ground (ego_corridor convention)."""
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
        if math.isfinite(u) and math.isfinite(v):
            out.append([float(u), float(v)])
    return out


def _side_points(lane_row: dict[str, Any], side: str, min_conf: float) -> list[list[float]] | None:
    for lane in lane_row.get("lanes") or []:
        if lane.get("ego_side") != side:
            continue
        if float(lane.get("confidence") or 0.0) < min_conf:
            return None
        pts = lane.get("points_px") or []
        if len(pts) < 2:
            return None
        return [[float(p[0]), float(p[1])] for p in pts]
    return None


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


def _project_side(
    points_px: Sequence[Sequence[float]], profile: CameraProfile, *, max_range_m: float = 60.0
) -> list[list[float]]:
    if not points_px:
        return []
    xy, ok = project_points_to_ground_np(points_px, profile)
    keep = ok & (xy[:, 0] > 0) & (xy[:, 0] <= max_range_m)
    xy = xy[keep]
    if len(xy) == 0:
        return []
    order = np.argsort(xy[:, 0], kind="stable")
    return xy[order].tolist()


def _width_at(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], x: float
) -> float | None:
    yl = _y_at(left, x)
    yr = _y_at(right, x)
    if yl is None or yr is None:
        return None
    return float(yl - yr)


def _centre_points(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> tuple[list[float], list[float]] | None:
    xs: list[float] = []
    ys: list[float] = []
    for pt in left:
        x = float(pt[0])
        if x < 8.0 or x > 35.0:
            continue
        yr = _y_at(right, x)
        if yr is None:
            continue
        xs.append(x)
        ys.append(0.5 * (float(pt[1]) + yr))
    if len(xs) < 4:
        if len(left) < 2 or len(right) < 2:
            return None
        la = np.asarray(left, dtype=np.float64)
        ra = np.asarray(right, dtype=np.float64)
        lo = max(float(la[0, 0]), float(ra[0, 0]), 8.0)
        hi = min(float(la[-1, 0]), float(ra[-1, 0]), 35.0)
        if hi <= lo:
            return None
        grid = np.linspace(lo, hi, 12)
        yl = np.interp(grid, la[:, 0], la[:, 1])
        yr = np.interp(grid, ra[:, 0], ra[:, 1])
        xs = grid.tolist()
        ys = (0.5 * (yl + yr)).tolist()
    if len(xs) < 3:
        return None
    return xs, ys


def _centre_heading(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> float | None:
    pts = _centre_points(left, right)
    if pts is None:
        return None
    xs, ys = pts
    c1, _c0 = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    return float(c1)


def _is_straight_lane(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    *,
    max_curvature: float = 0.002,
) -> bool:
    """True if ego centreline is nearly linear (|c2| small). |c1| includes camera yaw."""
    pts = _centre_points(left, right)
    if pts is None:
        return False
    xs, ys = pts
    if len(xs) < 4:
        return True
    _c2, _c1, _c0 = np.polyfit(np.asarray(xs), np.asarray(ys), 2)
    return abs(float(_c2)) <= max_curvature


def _width_ratio_for_pitch(
    left_px: Sequence[Sequence[float]],
    right_px: Sequence[Sequence[float]],
    base: CameraProfile,
    pitch_deg: float,
) -> float | None:
    prof = replace(base, camera_pitch_deg=float(pitch_deg), camera_yaw_deg=0.0)
    left = _project_side(left_px, prof)
    right = _project_side(right_px, prof)
    w10 = _width_at(left, right, NEAR_X_M)
    w25 = _width_at(left, right, FAR_X_M)
    if w10 is None or w25 is None or w10 <= 0.05:
        return None
    return float(w25 / w10)


def _fit_pitch_one_frame(
    left_px: Sequence[Sequence[float]],
    right_px: Sequence[Sequence[float]],
    base: CameraProfile,
    *,
    pitch_lo: float = -5.0,
    pitch_hi: float = 20.0,
    n_grid: int = 51,
) -> float | None:
    """Pitch that drives width(25)/width(10) toward 1 (sidecar lane-parallelism)."""
    best_p: float | None = None
    best_err = float("inf")
    for pitch in np.linspace(pitch_lo, pitch_hi, n_grid):
        ratio = _width_ratio_for_pitch(left_px, right_px, base, float(pitch))
        if ratio is None:
            continue
        err = abs(ratio - 1.0)
        if err < best_err:
            best_err = err
            best_p = float(pitch)
    if best_p is None:
        return None
    lo = max(pitch_lo, best_p - 1.0)
    hi = min(pitch_hi, best_p + 1.0)
    for pitch in np.linspace(lo, hi, 41):
        ratio = _width_ratio_for_pitch(left_px, right_px, base, float(pitch))
        if ratio is None:
            continue
        err = abs(ratio - 1.0)
        if err < best_err:
            best_err = err
            best_p = float(pitch)
    if best_err > 0.15:
        return None
    return best_p


def fit_pitch_yaw(
    lane_rows: Sequence[dict[str, Any]],
    profile: dict[str, Any] | CameraProfile,
    *,
    min_conf: float = DEFAULT_MIN_CONF,
    max_heading: float = DEFAULT_MAX_HEADING,
    pitch_lo: float = -5.0,
    pitch_hi: float = 20.0,
) -> tuple[float, float, dict[str, Any]]:
    """Fit session pitch (parallelism) and yaw (zero median heading)."""
    base = profile if isinstance(profile, CameraProfile) else profile_from_dict(profile)
    pitches: list[float] = []
    headings_at_yaw0: list[float] = []
    frames_pitch: list[str] = []
    frames_yaw: list[str] = []

    for row in lane_rows:
        if row.get("status") not in (None, "ok"):
            continue
        left_px = _side_points(row, "ego_left", min_conf)
        right_px = _side_points(row, "ego_right", min_conf)
        if left_px is None or right_px is None:
            continue
        pitch = _fit_pitch_one_frame(
            left_px, right_px, base, pitch_lo=pitch_lo, pitch_hi=pitch_hi
        )
        if pitch is None:
            continue
        trial = replace(base, camera_pitch_deg=pitch, camera_yaw_deg=0.0)
        left = _project_side(left_px, trial)
        right = _project_side(right_px, trial)
        heading = _centre_heading(left, right)
        if heading is None or not _is_straight_lane(left, right):
            continue
        pitches.append(pitch)
        headings_at_yaw0.append(heading)
        fid = str(row.get("frame_id", len(pitches)))
        frames_pitch.append(fid)
        frames_yaw.append(fid)

    if not pitches:
        raise ValueError("fit_pitch_yaw: no straight ego-lane frames passed gates")

    pitch_med = _median(pitches)
    headings: list[float] = []
    for row in lane_rows:
        if row.get("status") not in (None, "ok"):
            continue
        left_px = _side_points(row, "ego_left", min_conf)
        right_px = _side_points(row, "ego_right", min_conf)
        if left_px is None or right_px is None:
            continue
        trial = replace(base, camera_pitch_deg=pitch_med, camera_yaw_deg=0.0)
        left = _project_side(left_px, trial)
        right = _project_side(right_px, trial)
        heading = _centre_heading(left, right)
        if heading is None or not _is_straight_lane(left, right):
            continue
        headings.append(heading)

    if not headings:
        headings = headings_at_yaw0
    heading_med = _median(headings)
    yaw_deg = -math.degrees(math.atan(heading_med))

    report = {
        "method_pitch": (
            "lane-parallelism self-calibration: per straight frame, pitch that makes "
            "ego boundaries parallel on the ground (width at 25 m / width at 10 m = 1); "
            "session median + IQR"
        ),
        "method_yaw": (
            "lane-heading self-calibration: ego-lane centre line on ground with yaw=0; "
            "camera_yaw_deg = -atan(median heading)"
        ),
        "frames_used_pitch": len(pitches),
        "frames_used_yaw": len(headings),
        "pitch_fit_iqr_deg": _iqr(pitches),
        "pitch_deg": pitch_med,
        "median_heading_c1_at_yaw0": heading_med,
        "c1_iqr": _iqr(headings),
        "yaw_deg": yaw_deg,
        "frame_ids_pitch": frames_pitch[:50],
        "frame_ids_yaw": frames_yaw[:50],
    }
    return pitch_med, yaw_deg, report


def gravity_roll_deg(ax: float, ay: float, az: float) -> float:
    """Roll from gravity/accel (positive = right-side-down).

    Uses atan2(ax, az). ay unused for roll (API clarity / future pitch check).
    """
    del ay
    return float(math.degrees(math.atan2(ax, az)))


def fit_roll(
    imu_rows: Sequence[dict[str, Any]],
    *,
    min_speed_mps: float = MIN_SPEED_MPS,
) -> tuple[float, dict[str, Any]]:
    """Median gravity roll while speed > min_speed_mps."""
    rolls: list[float] = []
    for row in imu_rows:
        try:
            speed = float(row.get("speed_mps", 0.0))
        except (TypeError, ValueError):
            continue
        if speed <= min_speed_mps:
            continue
        sensor = str(row.get("sensor") or "").lower()
        if sensor not in {
            "accel",
            "accelerometer",
            "gravity",
            "acc",
            "type_gravity",
            "type_accelerometer",
        }:
            continue
        try:
            ax, ay, az = float(row["x"]), float(row["y"]), float(row["z"])
        except (KeyError, TypeError, ValueError):
            continue
        rolls.append(gravity_roll_deg(ax, ay, az))
    if not rolls:
        raise ValueError(f"fit_roll: no IMU gravity rows with speed_mps > {min_speed_mps}")
    roll_med = _median(rolls)
    return roll_med, {
        "method": (
            "median gravity roll from IMU accel while speed_mps > "
            f"{min_speed_mps}; roll_deg = atan2(ax, az)"
        ),
        "frames_used": len(rolls),
        "roll_deg": roll_med,
        "roll_iqr_deg": _iqr(rolls),
    }


def _ego_widths_in_band(
    lane_rows: Sequence[dict[str, Any]],
    profile: CameraProfile,
    *,
    min_conf: float = DEFAULT_MIN_CONF,
    x_lo: float = WIDTH_BAND_LO_M,
    x_hi: float = WIDTH_BAND_HI_M,
) -> list[float]:
    widths: list[float] = []
    for row in lane_rows:
        if row.get("status") not in (None, "ok"):
            continue
        left_px = _side_points(row, "ego_left", min_conf)
        right_px = _side_points(row, "ego_right", min_conf)
        if left_px is None or right_px is None:
            continue
        left = _project_side(left_px, profile)
        right = _project_side(right_px, profile)
        if len(left) < 2 or len(right) < 2:
            continue
        samples: list[float] = []
        for x in np.linspace(x_lo, x_hi, 6):
            w = _width_at(left, right, float(x))
            if w is not None and w > 0.5:
                samples.append(w)
        if samples:
            widths.append(float(np.median(samples)))
    return widths


def fit_height(
    lane_rows: Sequence[dict[str, Any]],
    profile_with_pitch_yaw: dict[str, Any] | CameraProfile,
    lane_width_prior: float = LANE_WIDTH_PRIOR_M,
    *,
    prior_sigma_m: float = LANE_WIDTH_PRIOR_SIGMA_M,
    min_conf: float = DEFAULT_MIN_CONF,
) -> tuple[float, dict[str, Any]]:
    """Scale height so median ego-lane width matches the design prior."""
    base = (
        profile_with_pitch_yaw
        if isinstance(profile_with_pitch_yaw, CameraProfile)
        else profile_from_dict(profile_with_pitch_yaw)
    )
    h0 = float(base.camera_height_m)
    widths = _ego_widths_in_band(lane_rows, base, min_conf=min_conf)
    if not widths:
        raise ValueError("fit_height: no ego-lane widths in 10-20 m band")
    med_w = _median(widths)
    if med_w <= 1e-6:
        raise ValueError("fit_height: median width is non-positive")
    prior = float(lane_width_prior)
    h = h0 * prior / med_w
    q25, q75 = _iqr(widths)
    sigma_w = max((q75 - q25) / 1.349, 1e-6) if math.isfinite(q25) else float("nan")
    rel = math.sqrt((prior_sigma_m / prior) ** 2 + (sigma_w / med_w) ** 2)
    sigma_h = abs(h) * rel
    return h, {
        "method": "h = h0 * lane_width_prior / median_width(h0); ground width proportional to height",
        "frames_used": len(widths),
        "h0_m": h0,
        "median_width_m": med_w,
        "width_iqr_m": [q25, q75],
        "lane_width_prior_m": prior,
        "prior_sigma_m": float(prior_sigma_m),
        "camera_height_m": h,
        "height_sigma_m": sigma_h,
    }


def self_calibrate(
    session_inputs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit pitch/yaw/roll/height for one session.

    session_inputs keys: profile, lane_rows, imu_rows (optional),
    lane_width_prior (optional), source / notes overrides.
    Profile always returned with calibration_valid=False.
    """
    profile_in = dict(session_inputs["profile"])
    lane_rows = list(session_inputs.get("lane_rows") or [])
    imu_rows = list(session_inputs.get("imu_rows") or [])
    prior = float(session_inputs.get("lane_width_prior", LANE_WIDTH_PRIOR_M))
    prior_sigma = float(session_inputs.get("lane_width_prior_sigma", LANE_WIDTH_PRIOR_SIGMA_M))

    pitch, yaw, py_report = fit_pitch_yaw(lane_rows, profile_in)
    if imu_rows:
        roll, roll_report = fit_roll(imu_rows)
    else:
        roll = float(profile_in.get("camera_roll_deg", 0.0))
        roll_report = {
            "method": "kept profile camera_roll_deg (no imu_rows)",
            "frames_used": 0,
            "roll_deg": roll,
            "roll_iqr_deg": [float("nan"), float("nan")],
        }

    mid = dict(profile_in)
    mid["camera_pitch_deg"] = pitch
    mid["camera_yaw_deg"] = yaw
    mid["camera_roll_deg"] = roll
    height, h_report = fit_height(
        lane_rows, mid, lane_width_prior=prior, prior_sigma_m=prior_sigma
    )

    out = dict(profile_in)
    out["camera_pitch_deg"] = float(pitch)
    out["camera_yaw_deg"] = float(yaw)
    out["camera_roll_deg"] = float(roll)
    out["camera_height_m"] = float(height)
    out["calibration_valid"] = False
    out["calibration_method"] = SELF_CALIB_METHOD
    out["schema"] = out.get("schema", "camera-profile-v1")
    if session_inputs.get("source"):
        out["source"] = session_inputs["source"]
    if session_inputs.get("notes") is not None:
        out["notes"] = session_inputs["notes"]

    report = {
        "schema": "self-calib-report-v1",
        "camera_id": out.get("camera_id"),
        "pitch_yaw": py_report,
        "roll": roll_report,
        "height": h_report,
        "lane_width_prior_m": prior,
        "calibration_valid": False,
        "note": "calibration_valid stays false until holdout cross-cue validation passes",
    }
    return out, report
