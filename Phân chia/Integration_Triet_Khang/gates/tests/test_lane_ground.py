"""Tests for runtime/lane_ground.py (synthetic only — no dataset files)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO), str(RUNTIME), str(GATES)]

import lane_ground as LG  # noqa: E402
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


def test_kitti_tracking_camera_profile_parses_p2(tmp_path: Path):
    calib = tmp_path / "0001.txt"
    # P2 row-major 3x4: fx=721.5 fy=721.5 cx=609.5 cy=172.8
    calib.write_text(
        "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "P2: 721.5 0 609.5 0  0 721.5 172.8 0  0 0 1 0\n",
        encoding="utf-8",
    )
    profile, meta = LG.kitti_tracking_camera_profile(calib, (1242, 375), "0001")
    assert profile.fx == pytest.approx(721.5)
    assert profile.fy == pytest.approx(721.5)
    assert profile.cx == pytest.approx(609.5)
    assert profile.cy == pytest.approx(172.8)
    assert profile.camera_height_m == pytest.approx(1.65)
    assert profile.camera_pitch_deg == 0.0
    assert profile.camera_id == "kitti_tracking_0001"
    assert meta["calibration_valid"] is True
    assert meta["schema"] == LG.CAMERA_PROFILE_SCHEMA
    assert "Geiger" in meta["source"]
    assert "cvlibs.net/datasets/kitti/setup.php" in meta["notes"]


def test_analytic_ground_projection_row_v():
    profile = _profile()
    for v in (400.0, 450.0, 500.0, 600.0):
        expected_x = 1000.0 * 1.5 / (v - 360.0)
        g = LG.lane_row_to_ground(
            {
                "frame_id": "f",
                "timestamp_ns": 1,
                "image_wh": [1280, 720],
                "status": "ok",
                "lanes": [
                    {
                        "lane_index": 0,
                        "ego_side": "ego_left",
                        "confidence": 1.0,
                        "points_px": [[600.0, v], [600.0, v + 10]],
                    },
                    {
                        "lane_index": 1,
                        "ego_side": "ego_right",
                        "confidence": 1.0,
                        "points_px": [[680.0, v], [680.0, v + 10]],
                    },
                ],
            },
            profile,
        )
        assert g["valid"] is True
        left_xs = [p[0] for p in g["left_boundary_ground_points_m"]]
        right_xs = [p[0] for p in g["right_boundary_ground_points_m"]]
        assert any(abs(x - expected_x) < 1e-6 for x in left_xs)
        assert any(abs(x - expected_x) < 1e-6 for x in right_xs)
        # analytic map for the companion row v+10
        expected_x2 = 1000.0 * 1.5 / ((v + 10.0) - 360.0)
        assert any(abs(x - expected_x2) < 1e-6 for x in left_xs)


def test_reason_codes_and_boundary_order():
    profile = _profile()
    base = {
        "frame_id": "f0",
        "timestamp_ns": 0,
        "image_wh": [1280, 720],
        "status": "ok",
        "lanes": [],
    }
    r = LG.lane_row_to_ground({**base, "image_wh": [640, 480]}, profile)
    assert r["reason"] == "IMAGE_SIZE_MISMATCH" and r["valid"] is False

    r = LG.lane_row_to_ground({**base, "status": "no_lanes"}, profile)
    assert r["reason"] == "LANE_STATUS_no_lanes"

    r = LG.lane_row_to_ground(
        {
            **base,
            "lanes": [
                {
                    "lane_index": 0,
                    "ego_side": "ego_right",
                    "confidence": 1.0,
                    "points_px": [[700.0, 500.0], [700.0, 550.0]],
                }
            ],
        },
        profile,
    )
    assert r["reason"] == "MISSING_EGO_LEFT"

    # swapped lateral order -> BOUNDARY_ORDER (left y must be > right y)
    bad = LG.lane_row_to_ground(
        {
            **base,
            "lanes": [
                {
                    "lane_index": 0,
                    "ego_side": "ego_left",
                    "confidence": 1.0,
                    "points_px": [[700.0, 500.0], [700.0, 550.0]],
                },
                {
                    "lane_index": 1,
                    "ego_side": "ego_right",
                    "confidence": 1.0,
                    "points_px": [[500.0, 500.0], [500.0, 550.0]],
                },
            ],
        },
        profile,
    )
    assert bad["reason"] == "BOUNDARY_ORDER"
    assert bad["valid"] is False


def test_cli_project_refuses_overwrite(tmp_path: Path):
    profile = _profile()
    cam = tmp_path / "cam.json"
    LG.save_camera_profile(
        profile,
        {"schema": LG.CAMERA_PROFILE_SCHEMA, "calibration_valid": True, "source": "unit"},
        cam,
    )
    lanes = tmp_path / "lane_frames.jsonl"
    lanes.write_text(
        json.dumps(
            {
                "schema": "lane-frame-v1",
                "frame_id": "s_000000",
                "timestamp_ns": 0,
                "image_wh": [1280, 720],
                "status": "no_lanes",
                "lanes": [],
                "model": {
                    "model_id": "x",
                    "role": "desktop_accuracy",
                    "onnx_sha256": "a" * 64,
                    "provider": "none",
                    "fallback_reason": None,
                },
                "domain_note": "t",
                "timing_ms": {"preprocess": 0, "inference": 0, "postprocess": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "ground.jsonl"
    assert LG._run_cli(["project", "--lane-frames", str(lanes), "--camera", str(cam), "--out", str(out)]) == 0
    assert out.is_file()
    rc = LG._run_cli(["project", "--lane-frames", str(lanes), "--camera", str(cam), "--out", str(out)])
    assert rc == 2


def test_save_camera_profile_refuses_overwrite(tmp_path: Path):
    profile = _profile()
    p = tmp_path / "c.json"
    meta = {"schema": LG.CAMERA_PROFILE_SCHEMA, "calibration_valid": True, "source": "u"}
    LG.save_camera_profile(profile, meta, p)
    with pytest.raises(FileExistsError):
        LG.save_camera_profile(profile, meta, p)


def test_detection_ground_contact():
    profile = _profile()
    xy = LG.detection_ground_contact({"contact_point_px": [640.0, 500.0]}, profile)
    assert xy is not None
    assert xy[0] == pytest.approx(1000.0 * 1.5 / (500.0 - 360.0), abs=1e-6)
    assert LG.detection_ground_contact({"contact_point_px": [640.0, 100.0]}, profile) is None
