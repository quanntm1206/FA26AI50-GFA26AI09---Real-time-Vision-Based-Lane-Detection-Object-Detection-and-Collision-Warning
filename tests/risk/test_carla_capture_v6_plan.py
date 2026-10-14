"""Episode plan for CARLA safe-gap capture v6 (lead_blueprints) and v5 parity."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_safe_gap_capture.py"
_V5 = _REPO / "configs/risk/carla_safe_gap_protocol_v5.json"
_V6 = _REPO / "configs/risk/carla_safe_gap_protocol_v6.json"


def _load_capture():
    spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeBpLib:
    def __init__(self, available: set[str]):
        self._available = set(available)

    def filter(self, bp_id: str):
        return [bp_id] if bp_id in self._available else []


@pytest.fixture(scope="module")
def cap():
    return _load_capture()


@pytest.fixture(scope="module")
def protocol_v5():
    with _V5.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def protocol_v6():
    with _V6.open(encoding="utf-8") as f:
        return json.load(f)


def test_v5_plan_matches_legacy(cap, protocol_v5):
    legacy = cap.build_episode_plan_legacy(protocol_v5)
    plan, missing = cap.build_episode_plan(protocol_v5)
    assert missing == []
    assert plan == legacy
    # 2 weathers × 4 speeds × 4 gaps
    assert len(plan) == 32
    assert plan[0]["episode"] == "ep000_ClearNoon_30kmh_x0.5"
    assert plan[1]["episode"] == "ep001_ClearNoon_30kmh_x0.8"
    # weather is outer loop: after first weather block comes WetCloudyNoon
    assert plan[16]["episode"].startswith("ep016_WetCloudyNoon_")
    # legacy names have no blueprint short suffix
    for ep in plan:
        assert ep["episode"].count("_") == 3
        assert not ep["episode"].endswith("_tt")


def test_v6_plan_32_episodes_weather_parity_and_names(cap, protocol_v6):
    plan, missing = cap.build_episode_plan(protocol_v6)
    assert missing == []
    assert len(plan) == 32
    leads = protocol_v6["lead_blueprints"]
    speeds = protocol_v6["speeds_kmh"]
    gaps = protocol_v6["gap_multipliers"]
    assert len(leads) * len(speeds) * len(gaps) == 32

    weathers = protocol_v6["weathers"]
    for i, ep in enumerate(plan):
        expected_weather = weathers[0] if i % 2 == 0 else weathers[1]
        assert ep["weather"]["name"] == expected_weather["name"]
        short = cap._blueprint_short(ep["lead_blueprint"])
        assert ep["episode"] == (
            f"ep{i:03d}_{expected_weather['name']}_{int(ep['speed_kmh'])}kmh_x{ep['gap_multiplier']}_{short}"
        )

    # nesting: blueprints × speeds × gaps
    assert plan[0]["lead_blueprint"] == leads[0]
    assert plan[0]["speed_kmh"] == speeds[0]
    assert plan[0]["gap_multiplier"] == gaps[0]
    assert plan[1]["gap_multiplier"] == gaps[1]
    assert plan[2]["speed_kmh"] == speeds[1]
    assert plan[4]["lead_blueprint"] == leads[1]
    assert protocol_v6["ego_blueprint"] == "vehicle.tesla.model3"


def test_missing_blueprint_with_fake_library(cap, protocol_v6):
    listed = list(protocol_v6["lead_blueprints"])
    # drop two middle models
    present = {listed[0], listed[2], listed[3], listed[5], listed[6], listed[7]}
    fake = _FakeBpLib(present)
    available, missing = cap.resolve_lead_blueprints(protocol_v6, fake)
    assert available == [bp for bp in listed if bp in present]
    assert missing == [bp for bp in listed if bp not in present]
    assert "vehicle.lincoln.mkz_2020" in missing
    assert "vehicle.jeep.wrangler_rubicon" in missing

    plan, miss2 = cap.build_episode_plan(
        protocol_v6, available_leads=available, missing_leads=missing,
    )
    assert miss2 == missing
    # 6 available × 2 × 2 = 24
    assert len(plan) == 24
    used = {ep["lead_blueprint"] for ep in plan}
    assert used == present
    assert all(ep["lead_blueprint"] not in missing for ep in plan)


def test_dry_run_prints_32_v6_episodes():
    proc = subprocess.run(
        [
            sys.executable,
            str(_CAPTURE),
            "--protocol",
            str(_V6),
            "--out",
            "X",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(_REPO),
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("ep")]
    assert len(lines) == 32
    assert lines[0].startswith("ep000_ClearNoon_")
    assert lines[0].endswith("_tt")
    assert lines[1].startswith("ep001_WetCloudyNoon_")
