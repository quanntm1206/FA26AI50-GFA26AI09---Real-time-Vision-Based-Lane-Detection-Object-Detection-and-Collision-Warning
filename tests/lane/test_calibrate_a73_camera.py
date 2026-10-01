from scripts import calibrate_a73_camera
import argparse
import json
from pathlib import Path
import numpy as np
import pytest


def test_reprojection_error_is_pixel_rmse() -> None:
    observed = np.array([[[0.0, 0.0]], [[3.0, 4.0]]], dtype=np.float32)
    projected = np.array([[[0.0, 0.0]], [[0.0, 0.0]]], dtype=np.float32)

    error = calibrate_a73_camera.reprojection_rmse_px(observed, projected)

    assert error == np.sqrt(12.5)


def test_profile_checksum_is_stable_and_changes_with_camera_binding() -> None:
    profile = calibrate_a73_camera.build_profile(
        camera_id="0",
        image_width=1280,
        image_height=720,
        camera_matrix=[[1000.0, 0.0, 640.0], [0.0, 1001.0, 360.0], [0.0, 0.0, 1.0]],
        distortion=[0.1, -0.2, 0.0, 0.0, 0.01],
        camera_height_m=1.2,
        camera_pitch_deg=2.0,
        camera_roll_deg=0.5,
        camera_yaw_deg=0.0,
        camera_offset_m=0.0,
        rotation_degrees=0,
        stabilization_mode="OFF",
        crop=(0, 0, 1280, 720),
        reprojection_error_px=0.4,
        method="opencv_checkerboard_9x6_12_views",
    )
    changed = {**profile, "camera_id": "1"}
    changed.pop("checksum_sha256")

    assert profile["checksum_sha256"] == calibrate_a73_camera.profile_checksum(
        {key: value for key, value in profile.items() if key != "checksum_sha256"}
    )
    assert profile["checksum_sha256"] != calibrate_a73_camera.profile_checksum(changed)


def test_profile_checksum_is_canonical_and_sensitive_to_projection_fields() -> None:
    first = {"camera_id": "0", "crop_left": 0, "fx": 1000.0, "distortion_coefficients": [0.1, 0.0]}
    reordered = {"distortion_coefficients": [0.1, 0.0], "fx": 1000.0, "crop_left": 0, "camera_id": "0"}

    assert calibrate_a73_camera.profile_checksum(first) == calibrate_a73_camera.profile_checksum(reordered)
    assert calibrate_a73_camera.profile_checksum(first) != calibrate_a73_camera.profile_checksum(
        {**first, "crop_left": 1}
    )
    assert calibrate_a73_camera.profile_checksum(first) != calibrate_a73_camera.profile_checksum(
        {**first, "distortion_coefficients": [0.2, 0.0]}
    )
    with pytest.raises(ValueError, match="canonical JSON"):
        calibrate_a73_camera.profile_checksum({**first, "fx": float("nan")})


def test_parser_supports_protocol_driven_holdout_quality_assessment() -> None:
    parser = calibrate_a73_camera.build_parser()

    args = parser.parse_args(
        [
            "--images",
            "captures",
            "--columns",
            "9",
            "--rows",
            "6",
            "--square-size-m",
            "0.024",
            "--camera-id",
            "0",
            "--camera-height-m",
            "1.2",
            "--camera-pitch-deg",
            "2.0",
            "--camera-roll-deg",
            "0.0",
            "--rotation-degrees",
            "0",
            "--protocol",
            "configs/lane/a73_calibration_protocol.json",
            "--profile-output",
            "profile.json",
            "--report-output",
            "report.json",
        ]
    )

    assert args.protocol.name == "a73_calibration_protocol.json"


def test_main_surfaces_pending_quality_status(monkeypatch, tmp_path, capsys) -> None:
    profile_output = tmp_path / "profile.json"
    report_output = tmp_path / "report.json"
    monkeypatch.setattr(
        calibrate_a73_camera,
        "calibrate",
        lambda args: ({"camera_id": "0"}, {"status": "minimum_pass_quality_pending"}),
    )

    result = calibrate_a73_camera.main(
        [
            "--images",
            str(tmp_path),
            "--columns",
            "9",
            "--rows",
            "6",
            "--square-size-m",
            "0.024",
            "--camera-id",
            "0",
            "--camera-height-m",
            "1.2",
            "--camera-pitch-deg",
            "2.0",
            "--camera-roll-deg",
            "0.0",
            "--rotation-degrees",
            "0",
            "--profile-output",
            str(profile_output),
            "--report-output",
            str(report_output),
        ]
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out)["status"] == "minimum_pass_quality_pending"


def _mock_calibration_cv2(monkeypatch, *, columns: int, rows: int) -> None:
    corners = np.zeros((columns * rows, 1, 2), dtype=np.float32)
    corners[:, 0, 0] = np.tile(np.arange(columns, dtype=np.float32), rows)
    corners[:, 0, 1] = np.repeat(np.arange(rows, dtype=np.float32), columns)
    monkeypatch.setattr(
        calibrate_a73_camera.cv2,
        "imread",
        lambda path, mode: np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        calibrate_a73_camera.cv2,
        "cvtColor",
        lambda image, mode: np.zeros((720, 1280), dtype=np.uint8),
    )
    monkeypatch.setattr(
        calibrate_a73_camera.cv2,
        "findChessboardCornersSB",
        lambda gray, pattern: (True, corners.copy()),
    )

    def fake_calibrate(object_points, image_points, image_size, camera_matrix, distortion):
        view_count = len(object_points)
        return (
            0.1,
            np.asarray([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]),
            np.zeros((1, 5), dtype=np.float64),
            [np.zeros((3, 1), dtype=np.float64) for _ in range(view_count)],
            [np.zeros((3, 1), dtype=np.float64) for _ in range(view_count)],
        )

    monkeypatch.setattr(calibrate_a73_camera.cv2, "calibrateCamera", fake_calibrate)
    monkeypatch.setattr(
        calibrate_a73_camera.cv2,
        "solvePnP",
        lambda object_points, image_points, matrix, distortion: (
            True,
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
        ),
    )
    monkeypatch.setattr(
        calibrate_a73_camera.cv2,
        "projectPoints",
        lambda object_points, rotation, translation, matrix, distortion: (
            corners.copy(),
            None,
        ),
    )


def _calibration_args(images: Path, *, minimum_views: int, protocol: Path | None) -> argparse.Namespace:
    return argparse.Namespace(
        images=images,
        columns=9,
        rows=6,
        square_size_m=0.024,
        minimum_views=minimum_views,
        max_reprojection_error_px=1.0,
        protocol=protocol,
        camera_id="0",
        camera_height_m=1.2,
        camera_pitch_deg=2.0,
        camera_roll_deg=0.0,
        camera_yaw_deg=0.0,
        camera_offset_m=0.0,
        rotation_degrees=0,
        stabilization_mode="OFF",
        crop_left=0,
        crop_top=0,
        crop_right=None,
        crop_bottom=None,
    )


def test_protocol_accepts_twenty_total_views_with_sixteen_four_split(monkeypatch, tmp_path) -> None:
    for index in range(20):
        (tmp_path / f"capture-{index:02d}.jpg").write_bytes(f"capture-{index}".encode("ascii"))
    _mock_calibration_cv2(monkeypatch, columns=9, rows=6)
    monkeypatch.setattr(
        calibrate_a73_camera,
        "describe_capture",
        lambda *args, **kwargs: {
            "position_bin": "center",
            "scale_bin": "near",
            "roll_bin": "clockwise",
            "pitch_bin": "positive",
        },
    )
    monkeypatch.setattr(
        calibrate_a73_camera,
        "assess_capture_diversity",
        lambda descriptors, requirements: {
            "status": "pass",
            "views_assessed": len(descriptors),
            "counts": {},
            "missing_bins": {},
        },
    )

    _, report = calibrate_a73_camera.calibrate(
        _calibration_args(
            tmp_path,
            minimum_views=20,
            protocol=Path("configs/lane/a73_calibration_protocol.json"),
        )
    )

    assert report["valid_views_total"] == 20
    assert report["views_used"] == 16
    assert report["holdout_views"] == 4
    assert report["status"] == "pass"


def test_legacy_mode_still_uses_all_minimum_views_without_holdout(monkeypatch, tmp_path) -> None:
    for index in range(8):
        (tmp_path / f"capture-{index:02d}.jpg").write_bytes(f"capture-{index}".encode("ascii"))
    _mock_calibration_cv2(monkeypatch, columns=9, rows=6)

    _, report = calibrate_a73_camera.calibrate(
        _calibration_args(tmp_path, minimum_views=8, protocol=None)
    )

    assert report["valid_views_total"] == 8
    assert report["views_used"] == 8
    assert report["holdout_views"] == 0
    assert report["status"] == "pass"

