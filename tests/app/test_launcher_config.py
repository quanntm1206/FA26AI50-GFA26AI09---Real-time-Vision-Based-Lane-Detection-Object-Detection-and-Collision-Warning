"""Unit tests for PC launcher config loading and command building (no subprocess)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "apps" / "pc_launcher" / "launcher.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("pc_launcher_under_test", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def L():
    return _load_launcher()


def test_defaults_when_config_missing(tmp_path, L):
    cfg = L.load_config(tmp_path / "missing.json")
    # no config file: the repo is this checkout, nothing points at a team machine
    assert cfg["repo_win"] == L.DEFAULT_REPO_WIN
    assert cfg["repo_wsl"] == L.win_to_wsl_path(L.DEFAULT_REPO_WIN)
    assert cfg["wsl_distro"] == L.DEFAULT_CONFIG["wsl_distro"]
    for key in ("repo_win", "recordings_dir", "log_dir", "demo_video"):
        assert "wt_cursor_proto" not in cfg[key] and "C:/adas_demo" not in cfg[key]
    assert cfg["health_url"] == "http://127.0.0.1:8765/api/health"
    assert cfg["dashboard_url"] == "http://127.0.0.1:8765/"
    assert cfg["health_timeout_s"] == 180
    assert cfg["stop_timeout_s"] == 30
    assert "a73_084053" in cfg["demo_video"]


def test_load_config_merges_overrides(tmp_path, L):
    path = tmp_path / "launcher_config.json"
    path.write_text(
        json.dumps(
            {
                "repo_wsl": "/mnt/e/custom_repo",
                "demo_port": 5609,
                "demo_video": "C:/clips/x.mp4",
                "demo_session_dir": "C:/clips/x",
            }
        ),
        encoding="utf-8",
    )
    cfg = L.load_config(path)
    assert cfg["repo_wsl"] == "/mnt/e/custom_repo"
    assert cfg["repo_win"] == "E:/custom_repo"  # derived when omitted
    assert cfg["demo_port"] == 5609
    assert cfg["wsl_distro"] == L.DEFAULT_CONFIG["wsl_distro"]  # default kept
    assert cfg["demo_video"] == "C:/clips/x.mp4"


def test_win_to_wsl_path(L):
    assert L.win_to_wsl_path("E:/wt_cursor_proto") == "/mnt/e/wt_cursor_proto"
    assert L.win_to_wsl_path(r"C:\adas_demo") == "/mnt/c/adas_demo"
    assert L.win_to_wsl_path("/mnt/e/x") == "/mnt/e/x"


def test_wsl_to_win_path(L):
    assert L.wsl_to_win_path("/mnt/e/wt_cursor_proto") == "E:/wt_cursor_proto"
    assert L.wsl_to_win_path("/mnt/c/adas_demo") == "C:/adas_demo"
    assert L.wsl_to_win_path("E:/already") == "E:/already"


def test_build_start_cmd(L):
    cfg = {"repo_wsl": "/mnt/e/wt_cursor_proto", "wsl_distro": "Ubuntu-E"}
    cmd = L.build_start_cmd(cfg)
    assert cmd[:5] == ["wsl.exe", "-d", "Ubuntu-E", "-e", "bash"]
    assert cmd[5] == "-lc"
    assert cmd[6] == "bash '/mnt/e/wt_cursor_proto/scripts/app/run_live_khang.sh'"


def test_build_stop_cmd(L):
    cmd = L.build_stop_cmd({"wsl_distro": "Ubuntu-E"})
    assert cmd == [
        "wsl.exe",
        "-d",
        "Ubuntu-E",
        "-e",
        "bash",
        "-lc",
        "pkill -INT -f adas_baselines.app.live_server",
    ]


def test_build_demo_cmd(L):
    cfg = {
        "repo_win": "E:/wt_cursor_proto",
        "demo_video": "C:/adas_demo/clips/clip.mp4",
        "demo_session_dir": "C:/adas_demo/clips/sess",
        "demo_host": "127.0.0.1",
        "demo_port": 5600,
        "demo_fps": 15,
        "demo_duration_s": 60,
    }
    cmd = L.build_demo_cmd(cfg, python="python")
    assert cmd[0] == "python"
    assert cmd[1].replace("\\", "/").endswith("tools/phone_sim.py")
    assert "--video" in cmd and "C:/adas_demo/clips/clip.mp4" in cmd
    assert "--session-dir" in cmd and "C:/adas_demo/clips/sess" in cmd
    assert cmd[cmd.index("--port") + 1] == "5600"
    assert cmd[cmd.index("--fps") + 1] == "15"


def test_build_edge_and_adb_cmds(L):
    assert L.build_edge_cmd("http://127.0.0.1:8765/") == [
        "msedge",
        "--app=http://127.0.0.1:8765/",
    ]
    assert L.build_adb_reverse_cmd("adb") == ["adb", "reverse", "tcp:5600", "tcp:5600"]
    assert L.build_adb_forward_cmd(r"E:\Android\Sdk\platform-tools\adb.exe") == [
        r"E:\Android\Sdk\platform-tools\adb.exe",
        "forward",
        "tcp:5601",
        "tcp:5601",
    ]


def test_phone_instructions_lists_wifi_ips(L):
    text = L.phone_instructions({}, ipv4=["192.168.1.10", "10.0.0.2"])
    assert "USB: adb reverse tcp:5600 tcp:5600" in text
    assert "Wi-Fi: 192.168.1.10:5600, 10.0.0.2:5600" in text
    assert "adb forward tcp:5601 tcp:5601" in text


def test_selftest_returns_zero(capsys, L):
    cfg = L.load_config(ROOT / "apps" / "pc_launcher" / "launcher_config.json")
    assert L.selftest(cfg) == 0
    out = capsys.readouterr().out
    assert "wsl.exe" in out
    assert "run_live_khang.sh" in out
    assert "pkill -INT -f adas_baselines.app.live_server" in out
    assert "phone_sim.py" in out


def test_bundled_config_json_is_valid():
    path = ROOT / "apps" / "pc_launcher" / "launcher_config.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["repo_wsl"] == "/mnt/e/wt_cursor_proto"
    assert data["demo_session_dir"]
