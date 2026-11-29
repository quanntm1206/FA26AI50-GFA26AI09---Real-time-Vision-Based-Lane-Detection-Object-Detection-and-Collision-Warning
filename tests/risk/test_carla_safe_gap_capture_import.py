from __future__ import annotations

import importlib.util
import queue
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_capture():
    path = Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py"
    spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_import_does_not_load_carla():
    path = Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py"
    spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", path)
    mod = importlib.util.module_from_spec(spec)
    assert "carla" not in sys.modules or True
    before = set(sys.modules)
    spec.loader.exec_module(mod)
    after = set(sys.modules)
    assert "carla" not in after - before
    assert "carla" not in sys.modules or "carla" in before


def test_help_works():
    script = Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--protocol" in proc.stdout


def test_camera_profile_exact_key_set():
    mod = _load_capture()
    protocol = {
        "camera": {
            "width": 1280,
            "height": 720,
            "fov_deg": 90.0,
            "mount_xyz_m": [1.5, 0.0, 1.4],
            "pitch_deg": -5.0,
        }
    }
    profile = mod.build_camera_profile(protocol)
    assert tuple(profile.keys()) == mod.CAMERA_PROFILE_V1_KEYS
    assert set(profile.keys()) == set(mod.CAMERA_PROFILE_V1_KEYS)
    assert "distortion" not in profile
    assert "offset_x_m" not in profile
    assert "offset_y_m" not in profile
    assert "note" not in profile
    assert profile["distortion_coefficients"] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert profile["camera_offset_from_vehicle_center_m"] == 0.0
    assert profile["schema"] == "camera-profile-v1"


def test_wait_for_frame_drops_older_until_match():
    mod = _load_capture()
    q: queue.Queue = queue.Queue()
    q.put(SimpleNamespace(frame=1, payload="old1"))
    q.put(SimpleNamespace(frame=2, payload="old2"))
    q.put(SimpleNamespace(frame=5, payload="target"))
    got = mod.wait_for_frame(q, 5, timeout_s=1.0)
    assert got.frame == 5
    assert got.payload == "target"
    assert q.empty()


def test_wait_for_frame_timeout():
    mod = _load_capture()
    q: queue.Queue = queue.Queue()
    with pytest.raises(RuntimeError, match="timeout"):
        mod.wait_for_frame(q, 3, timeout_s=0.05)


def test_wait_for_frame_missed_newer():
    mod = _load_capture()
    q: queue.Queue = queue.Queue()
    q.put(SimpleNamespace(frame=9))
    with pytest.raises(RuntimeError, match="missed"):
        mod.wait_for_frame(q, 5, timeout_s=1.0)


def test_camera_profile_pitch_sign_follows_profile_convention():
    """CARLA pitch -3 (down) must become +3 in camera-profile-v1 (positive = looking down, adas_baselines.lane.intrusion)."""
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location("cap_p", _P(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    prof = m.build_camera_profile({"camera": {"width": 1280, "height": 720, "fov_deg": 90.0, "mount_xyz_m": [0.8, 0.0, 1.5], "pitch_deg": -3.0}})
    assert prof["camera_pitch_deg"] == 3.0
