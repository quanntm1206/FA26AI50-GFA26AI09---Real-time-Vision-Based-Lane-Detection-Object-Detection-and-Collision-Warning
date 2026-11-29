from __future__ import annotations

from pathlib import Path

import pytest

from scripts.prepare_nuscenes_fly_looming import (
    is_front_camera_member,
    safe_destination,
)


def test_front_camera_member_accepts_samples_and_sweeps_only() -> None:
    assert is_front_camera_member("samples/CAM_FRONT/frame.jpg")
    assert is_front_camera_member("sweeps/CAM_FRONT/frame.jpg")
    assert not is_front_camera_member("samples/CAM_FRONT_LEFT/frame.jpg")
    assert not is_front_camera_member("samples/LIDAR_TOP/frame.pcd.bin")


def test_safe_destination_rejects_archive_path_traversal(tmp_path: Path) -> None:
    assert safe_destination(tmp_path, "samples/CAM_FRONT/frame.jpg") == (
        tmp_path / "samples" / "CAM_FRONT" / "frame.jpg"
    )
    with pytest.raises(ValueError, match="unsafe archive member"):
        safe_destination(tmp_path, "../outside.txt")
    with pytest.raises(ValueError, match="unsafe archive member"):
        safe_destination(tmp_path, "/absolute.txt")
