"""Synthetic round-trip tests for offline camera self-calibration."""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np
import pytest

from adas_baselines.calib.self_calib import (
    fit_pitch_yaw,
    fit_roll,
    gravity_roll_deg,
    ground_to_image,
    pitch_yaw_from_vanishing_point,
    profile_from_dict,
    self_calibrate,
    _vanishing_point_ego,
)
from adas_baselines.calib.validate import (
    load_validation_gates,
    validate_calibration,
)
from adas_baselines.lane.intrusion import CameraProfile


TRUE_H = 1.50
TRUE_PITCH = 5.0
TRUE_YAW = 3.0
TRUE_ROLL = 1.5
LANE_HALF = 3.75 / 2.0
CAR_HEIGHT_M = 1.50


def _true_profile_dict(**overrides: Any) -> dict[str, Any]:
    doc = {
        "schema": "camera-profile-v1",
        "camera_id": "synth_cam",
        "image_width": 1920,
        "image_height": 1080,
        "fx": 1200.0,
        "fy": 1200.0,
        "cx": 960.0,
        "cy": 540.0,
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": TRUE_H,
        "camera_pitch_deg": TRUE_PITCH,
        "camera_yaw_deg": TRUE_YAW,
        "camera_roll_deg": TRUE_ROLL,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "synthetic",
        "calibration_error": 0.0,
        "calibration_valid": False,
        "source": "synthetic",
    }
    doc.update(overrides)
    return doc


def _lane_row_from_ground(profile: CameraProfile, frame_id: str, *, y_left: float, y_right: float) -> dict[str, Any]:
    xs = np.linspace(6.0, 45.0, 40)
    left_xy = [[float(x), float(y_left)] for x in xs]
    right_xy = [[float(x), float(y_right)] for x in xs]
    left_px = ground_to_image(left_xy, profile)
    right_px = ground_to_image(right_xy, profile)
    assert len(left_px) >= 10 and len(right_px) >= 10
    return {
        "schema": "lane-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": 0,
        "image_wh": [profile.image_width, profile.image_height],
        "status": "ok",
        "lanes": [
            {
                "lane_index": 0,
                "ego_side": "ego_left",
                "confidence": 0.9,
                "points_px": left_px,
            },
            {
                "lane_index": 1,
                "ego_side": "ego_right",
                "confidence": 0.9,
                "points_px": right_px,
            },
        ],
    }


def _project_xyz_to_uv(profile: CameraProfile, x: float, y: float, z: float) -> tuple[float, float] | None:
    """Project a 3D vehicle-frame point to pixels (same rotation as ground_to_image)."""
    from adas_baselines.lane.intrusion import _rotation_matrix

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
    rel = (x - origin[0], y - origin[1], z - origin[2])
    bx = rt[0][0] * rel[0] + rt[0][1] * rel[1] + rt[0][2] * rel[2]
    by = rt[1][0] * rel[0] + rt[1][1] * rel[1] + rt[1][2] * rel[2]
    bz = rt[2][0] * rel[0] + rt[2][1] * rel[1] + rt[2][2] * rel[2]
    cam_x, cam_y, cam_z = -by, -bz, bx
    if cam_z <= 1e-9:
        return None
    u = profile.fx * (cam_x / cam_z) + profile.cx
    v = profile.fy * (cam_y / cam_z) + profile.cy
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return float(u), float(v)


def _make_car_obs(
    profile: CameraProfile,
    *,
    frame_id: str,
    track_id: str,
    range_m: float,
    lateral_m: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    contact = _project_xyz_to_uv(profile, range_m, lateral_m, 0.0)
    top = _project_xyz_to_uv(profile, range_m, lateral_m, CAR_HEIGHT_M)
    assert contact is not None and top is not None
    u_c, v_c = contact
    _u_t, v_t = top
    box_h = abs(v_c - v_t)
    # size-prior range independent of camera height/pitch (pinhole height model)
    r_size = float(profile.fy) * CAR_HEIGHT_M / max(box_h, 1e-6)
    half_w = 0.4 * box_h
    det = {
        "track_id": track_id,
        "broad_class": "car",
        "label": "car",
        "confidence": 0.9,
        "bbox_xyxy_px": [u_c - half_w, v_t, u_c + half_w, v_c],
        "contact_point_px": [u_c, v_c],
        "truncated": False,
    }
    track_row = {
        "schema": "track-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": 0,
        "image_wh": [profile.image_width, profile.image_height],
        "detections": [det],
    }
    risk_row = {
        "schema": "track-range-risk-v1",
        "frame_id": frame_id,
        "timestamp_ns": 0,
        "track_id": track_id,
        "broad_class": "car",
        "cues": {
            "size": {"value_m": r_size, "sigma_m": 0.5, "reason_codes": []},
            "ground_contact": {"value_m": None, "sigma_m": None, "reason_codes": ["NO_CALIB"]},
        },
    }
    return track_row, risk_row


def _synthetic_session(
    *,
    n_lanes: int = 40,
    n_cars: int = 320,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict], list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    true = profile_from_dict(_true_profile_dict())
    lane_rows = [
        _lane_row_from_ground(true, f"lane_{i}", y_left=LANE_HALF, y_right=-LANE_HALF)
        for i in range(n_lanes)
    ]
    # seed profile with wrong extrinsics / height estimate
    seed_profile = _true_profile_dict(
        camera_height_m=1.5,
        camera_pitch_deg=0.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
    )
    imu_rows = []
    g = 9.81
    roll_rad = math.radians(TRUE_ROLL)
    for i in range(30):
        imu_rows.append(
            {
                "elapsed_ns": i * 10_000_000,
                "sensor": "gravity",
                "x": g * math.sin(roll_rad),
                "y": 0.0,
                "z": g * math.cos(roll_rad),
                "speed_mps": 15.0,
            }
        )
    track_rows: list[dict] = []
    risk_rows: list[dict] = []
    for i in range(n_cars):
        r = float(rng.uniform(10.0, 50.0))
        lat = float(rng.uniform(-1.0, 1.0))
        tr, rr = _make_car_obs(true, frame_id=f"car_{i}", track_id=str(i), range_m=r, lateral_m=lat)
        track_rows.append(tr)
        risk_rows.append(rr)
    return seed_profile, lane_rows, imu_rows, track_rows, risk_rows



def test_gravity_roll_sign():
    g = 9.81
    # positive roll (right-side-down) -> positive ax when az > 0
    assert gravity_roll_deg(g * math.sin(math.radians(2.0)), 0.0, g * math.cos(math.radians(2.0))) == pytest.approx(2.0, abs=1e-6)
    assert gravity_roll_deg(-g * math.sin(math.radians(3.0)), 0.0, g * math.cos(math.radians(3.0))) == pytest.approx(-3.0, abs=1e-6)
    rows = [
        {
            "sensor": "accel",
            "x": g * math.sin(math.radians(1.5)),
            "y": 0.0,
            "z": g * math.cos(math.radians(1.5)),
            "speed_mps": 10.0,
        },
        {
            "sensor": "accel",
            "x": g * math.sin(math.radians(1.5)),
            "y": 0.0,
            "z": g * math.cos(math.radians(1.5)),
            "speed_mps": 1.0,  # ignored
        },
    ]
    roll, rep = fit_roll(rows)
    assert roll == pytest.approx(1.5, abs=1e-6)
    assert rep["frames_used"] == 1


def test_round_trip_self_calibrate():
    seed, lanes, imu, tracks, risks = _synthetic_session()
    out, report = self_calibrate(
        {
            "profile": seed,
            "lane_rows": lanes,
            "imu_rows": imu,
            "lane_width_prior": 3.75,
        }
    )
    assert out["calibration_valid"] is False
    assert abs(out["camera_pitch_deg"] - TRUE_PITCH) <= 0.2
    assert abs(out["camera_yaw_deg"] - TRUE_YAW) <= 0.2
    assert abs(out["camera_roll_deg"] - TRUE_ROLL) <= 0.2
    assert abs(out["camera_height_m"] - TRUE_H) / TRUE_H <= 0.03
    assert report["pitch_yaw"]["frames_used_pitch"] >= 10
    assert report["height"]["frames_used"] >= 10


def test_validation_passes_on_correct_and_fails_when_wrong():
    seed, lanes, imu, tracks, risks = _synthetic_session()
    good, _ = self_calibrate(
        {"profile": seed, "lane_rows": lanes, "imu_rows": imu, "lane_width_prior": 3.75}
    )
    gates = load_validation_gates()
    # Relax min_n for synthetic volume while keeping ratio gates
    gates = deepcopy(gates)
    gates["v1_range_agreement"]["min_n"] = 200

    ok = validate_calibration(
        profile=good,
        lane_rows=lanes,
        track_rows=tracks,
        risk_rows=risks,
        gates=gates,
        split="holdout",
    )
    assert ok["v1"]["pass"] and ok["v2"]["pass"] and ok["v3"]["pass"]
    assert ok["calibration_valid"] is True
    assert "cross-cue validated" in ok["profile"]["calibration_method"]

    # Height off by 15%
    bad_h = dict(good)
    bad_h["camera_height_m"] = TRUE_H * 1.15
    bad_h["calibration_valid"] = False
    fail_h = validate_calibration(
        profile=bad_h,
        lane_rows=lanes,
        track_rows=tracks,
        risk_rows=risks,
        gates=gates,
        split="holdout",
    )
    assert fail_h["all_pass"] is False
    assert fail_h["calibration_valid"] is False
    # Either V1 (range) or V3 (width) should fail when height is wrong
    assert (not fail_h["v1"]["pass"]) or (not fail_h["v3"]["pass"])

    # Pitch off by 1.5 deg
    bad_p = dict(good)
    bad_p["camera_pitch_deg"] = TRUE_PITCH + 1.5
    bad_p["calibration_valid"] = False
    fail_p = validate_calibration(
        profile=bad_p,
        lane_rows=lanes,
        track_rows=tracks,
        risk_rows=risks,
        gates=gates,
        split="holdout",
    )
    assert fail_p["all_pass"] is False
    assert fail_p["calibration_valid"] is False
    assert (not fail_p["v1"]["pass"]) or (not fail_p["v2"]["pass"])


def test_dev_split_never_sets_calibration_valid():
    seed, lanes, imu, tracks, risks = _synthetic_session(n_cars=220)
    good, _ = self_calibrate(
        {"profile": seed, "lane_rows": lanes, "imu_rows": imu, "lane_width_prior": 3.75}
    )
    gates = deepcopy(load_validation_gates())
    gates["v1_range_agreement"]["min_n"] = 100
    res = validate_calibration(
        profile=good,
        lane_rows=lanes,
        track_rows=tracks,
        risk_rows=risks,
        gates=gates,
        split="dev",
    )
    assert res["all_pass"] is True
    assert res["calibration_valid"] is False


def test_vanishing_point_pitch_yaw():
    """Image-space VP recovers pitch/yaw on synthetic parallel ego lanes."""
    true = profile_from_dict(_true_profile_dict())
    row = _lane_row_from_ground(true, 'vp0', y_left=LANE_HALF, y_right=-LANE_HALF)
    left = row['lanes'][0]['points_px']
    right = row['lanes'][1]['points_px']
    vp = _vanishing_point_ego(left, right)
    assert vp is not None
    u_vp, v_vp, rms = vp
    assert rms < 2.0
    pitch, yaw = pitch_yaw_from_vanishing_point(u_vp, v_vp, true)
    assert abs(pitch - TRUE_PITCH) <= 0.25
    assert abs(yaw - TRUE_YAW) <= 0.25

    seed = _true_profile_dict(camera_pitch_deg=0.0, camera_yaw_deg=0.0, camera_roll_deg=0.0)
    lanes = [_lane_row_from_ground(true, f'vp_{i}', y_left=LANE_HALF, y_right=-LANE_HALF) for i in range(12)]
    pitch_m, yaw_m, report = fit_pitch_yaw(lanes, seed)
    assert abs(pitch_m - TRUE_PITCH) <= 0.25
    assert abs(yaw_m - TRUE_YAW) <= 0.25
    assert report['frames_used_pitch'] >= 10
    assert 'vanishing-point' in report['method_pitch']

