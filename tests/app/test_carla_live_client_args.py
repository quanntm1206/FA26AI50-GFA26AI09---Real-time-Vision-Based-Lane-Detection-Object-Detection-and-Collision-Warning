"""--help / arg parsing must work without the CARLA package installed (lazy import)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "tools" / "carla_live_client.py"


def test_help_without_carla():
    proc = subprocess.run([sys.executable, str(CLIENT), "--help"], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--server-host", "--server-port", "--protocol", "--episode-index", "--duration-s", "--gt-out"):
        assert flag in proc.stdout


def test_carla_not_imported_on_load_and_defaults():
    spec = importlib.util.spec_from_file_location("carla_live_client_under_test", CLIENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "carla" not in sys.modules
    args = mod.build_parser().parse_args([])
    assert args.host == "127.0.0.1" and args.port == 2000
    assert args.duration_s == 60.0 and args.fps == 10.0
    assert args.gt_out is None
    assert args.protocol.name == "carla_safe_gap_protocol_v4.json"
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--bogus"])


def test_scenario_helpers_import_without_carla():
    spec = importlib.util.spec_from_file_location("carla_live_client_under_test2", CLIENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sc = mod._load_scenario()
    protocol = sc.load_protocol(ROOT / "configs" / "risk" / "carla_safe_gap_protocol_v4.json")
    spec0 = sc.episode_spec(protocol, 0)
    assert spec0["episode"] == "ep000_ClearNoon_30kmh_x0.5"
    assert sc.episode_spec(protocol, 16)["weather"] == "WetCloudyNoon"
    assert sc.episode_spec(protocol, 16)["weather_adverse"] is True
    cam = sc.build_camera_profile(protocol)
    assert cam["image_width"] == 1280 and cam["camera_id"] == "carla_safe_gap_v1"
    # IMU helper: ~50 Hz batch with forward accel from speed change
    import numpy as np
    out = mod.imu_samples(1.0, 10.0, 1.1, 11.0, 0.0, 0.0, 1, np.random.default_rng(0))
    assert len(out) == mod.IMU_PER_FRAME
    assert all(abs(s["x"] - 10.0) < 1e-6 for s in out)
    assert "carla" not in sys.modules
