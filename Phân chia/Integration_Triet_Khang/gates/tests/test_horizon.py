"""Synthetic tests for runtime/horizon.py ObjectHorizon (no dataset files)."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path


GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO), str(RUNTIME), str(GATES)]

import ego_corridor as EC  # noqa: E402
import horizon as HZ  # noqa: E402
from adas_baselines.lane.intrusion import CameraProfile  # noqa: E402


def _profile(**kwargs) -> CameraProfile:
    base = dict(
        camera_id="test",
        image_width=1280,
        image_height=720,
        fx=1000.0,
        fy=1000.0,
        cx=640.0,
        cy=360.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=1.5,
        camera_pitch_deg=0.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="unit-test",
        calibration_error=0.0,
    )
    base.update(kwargs)
    return CameraProfile(**base)


def _car_at(x_m: float, y_m: float, true_profile: CameraProfile, *, conf=0.9, truncated=False, tid=1):
    cp = EC.ground_to_image([[x_m, y_m]], true_profile)[0]
    box_h = float(true_profile.fy) * 1.5 / x_m
    # width ~ 1.8 m projected roughly via lateral half-width
    half = EC.ground_to_image([[x_m, y_m - 0.9]], true_profile)[0]
    half_r = EC.ground_to_image([[x_m, y_m + 0.9]], true_profile)[0]
    u1, u2 = sorted([half[0], half_r[0]])
    v = cp[1]
    return {
        "track_id": tid,
        "label": "car",
        "confidence": conf,
        "truncated": truncated,
        "bbox_xyxy_px": [u1, v - box_h, u2, v],
        "contact_point_px": cp,
    }


def test_offset_recovers_true_pitch():
    profile = _profile(camera_pitch_deg=0.0)
    true = dataclasses.replace(profile, camera_pitch_deg=1.2)
    dets = [_car_at(x, 0.0, true, tid=i) for i, x in enumerate([15.0, 25.0, 35.0, 50.0], start=1)]
    est = HZ.ObjectHorizon()
    info = est.update(dets, profile)
    assert info["updated"] is True
    assert info["source"] == "objects"
    assert info["n_window"] == 1
    assert abs(info["offset_deg"] - 1.2) <= 0.15
    corrected = est.corrected(profile)
    assert abs(corrected.camera_pitch_deg - 1.2) <= 0.15


def test_window_median():
    profile = _profile()
    est = HZ.ObjectHorizon(window=3)
    # Force known estimates by monkeypatching _estimate_offset
    vals = [1.0, 2.0, 3.0, 4.0]
    idx = {"i": 0}

    def fake_est(uvs, box_hs, profile):
        v = vals[idx["i"]]
        idx["i"] += 1
        return v

    est._estimate_offset = fake_est  # type: ignore[method-assign]
    true = dataclasses.replace(profile, camera_pitch_deg=0.0)
    dets = [_car_at(x, 0.0, true, tid=i) for i, x in enumerate([15.0, 25.0], start=1)]
    outs = [est.update(dets, profile) for _ in vals]
    # after 1: median([1])=1; after 2: med([1,2])=1.5; after 3: med([1,2,3])=2; after 4: med([2,3,4])=3
    assert outs[0]["offset_deg"] == 1.0
    assert outs[1]["offset_deg"] == 1.5
    assert outs[2]["offset_deg"] == 2.0
    assert outs[3]["offset_deg"] == 3.0
    assert outs[3]["n_window"] == 3


def test_too_few_cars_no_update():
    profile = _profile()
    true = dataclasses.replace(profile, camera_pitch_deg=1.2)
    est = HZ.ObjectHorizon()
    info = est.update([_car_at(20.0, 0.0, true)], profile)
    assert info["updated"] is False
    assert info["source"] == "none"
    assert info["offset_deg"] == 0.0
    assert info["n_window"] == 0


def test_truncated_and_low_conf_ignored():
    profile = _profile()
    true = dataclasses.replace(profile, camera_pitch_deg=1.2)
    dets = [
        _car_at(15.0, 0.0, true, tid=1, truncated=True),
        _car_at(25.0, 0.0, true, tid=2, conf=0.2),
        _car_at(35.0, 0.0, true, tid=3),  # only one valid
    ]
    est = HZ.ObjectHorizon()
    info = est.update(dets, profile)
    assert info["updated"] is False
    assert info["source"] == "none"
