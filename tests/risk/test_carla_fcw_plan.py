"""Episode plan for CARLA FCW capture (no CARLA required)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fcw_capture.py"
_PROTOCOL = _REPO / "configs/risk/carla_fcw_protocol_v1.json"
_PROTOCOL_V2 = _REPO / "configs/risk/carla_fcw_protocol_v2.json"
_FIXTURE = _REPO / "tests/risk/fixtures/crash_plan_fixture.json"


def _load_fcw():
    spec = importlib.util.spec_from_file_location("carla_fcw_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _protocol(path: Path = _PROTOCOL):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def test_fcw_plan_51_unique_and_scenario_counts():
    mod = _load_fcw()
    plan = mod.build_fcw_plan(_protocol())
    assert len(plan) == 51
    names = [ep["episode"] for ep in plan]
    assert len(names) == len(set(names))

    counts = {}
    for ep in plan:
        counts[ep["scenario"]] = counts.get(ep["scenario"], 0) + 1
    assert counts == {"CCRs": 24, "CCRm": 12, "CCRb": 12, "CCRb70": 3}

    weather_by_scenario = {}
    for ep in plan:
        weather_by_scenario.setdefault(ep["scenario"], set()).add(ep["weather"]["name"])
    assert weather_by_scenario["CCRs"] == {"ClearNoon", "WetCloudyNoon"}
    assert weather_by_scenario["CCRm"] == {"ClearNoon", "WetCloudyNoon"}
    assert weather_by_scenario["CCRb"] == {"ClearNoon"}
    assert weather_by_scenario["CCRb70"] == {"ClearNoon"}

    for ep in plan:
        if ep["scenario"].startswith("CCRb"):
            assert "follow_gap_m" in ep
            assert "lead_brake" in ep and ep["lead_brake"] is not None
            assert ep["cruise_s"] == 10.0
            assert "_g" in ep["episode"] and "_b" in ep["episode"]
        else:
            assert "initial_gap_m" in ep


def test_fcw_v1_v2_plan_unchanged_counts_and_endpoints():
    mod = _load_fcw()
    v1 = mod.build_fcw_plan(_protocol(_PROTOCOL))
    v2 = mod.build_fcw_plan(_protocol(_PROTOCOL_V2))
    assert len(v1) == 51
    assert len(v2) == 51
    assert v1[0]["episode"] == "ep000_CCRs_ClearNoon_30kmh_tt"
    assert v1[-1]["episode"] == "ep050_CCRb70_ClearNoon_70kmh_sprinter_g40_b0.8"
    assert v2[0]["episode"] == "ep000_CCRs_ClearNoon_30kmh_mkz_2020"
    assert v2[-1]["episode"] == "ep050_CCRb70_ClearNoon_70kmh_cooper_s_2021_g40_b0.8"
    # determinism
    assert [ep["episode"] for ep in mod.build_fcw_plan(_protocol(_PROTOCOL))] == [
        ep["episode"] for ep in v1
    ]
    assert [ep["episode"] for ep in mod.build_fcw_plan(_protocol(_PROTOCOL_V2))] == [
        ep["episode"] for ep in v2
    ]


def test_crash_fixture_moto_ped_cutin_plan():
    mod = _load_fcw()
    proto = _protocol(_FIXTURE)
    plan = mod.build_fcw_plan(proto)
    names = [ep["episode"] for ep in plan]
    assert len(names) == len(set(names))
    assert plan == mod.build_fcw_plan(proto)

    counts = {}
    for ep in plan:
        counts[ep["scenario"]] = counts.get(ep["scenario"], 0) + 1
    # MOTO: 2 ego x 2 moto x 1 weather = 4
    # MOTOb: 1 ego x 1 gap x 1 brake x 2 moto x 1 weather = 2
    # PED: 2 ego x 1 walker x 1 weather = 2
    # CUTIN_CLOSE: 2 ego x 1 lead x 1 weather = 2
    assert counts == {"MOTO": 4, "MOTOb": 2, "PED": 2, "CUTIN_CLOSE": 2}

    moto = [ep for ep in plan if ep["scenario"] == "MOTO"]
    assert all(ep["lead_blueprint"].startswith("vehicle.") for ep in moto)
    assert all("yamaha" in ep["lead_blueprint"] or "kawasaki" in ep["lead_blueprint"] for ep in moto)
    assert all(ep["lead_kmh"] == 0.0 for ep in moto)
    assert all("initial_gap_m" in ep for ep in moto)

    motob = [ep for ep in plan if ep["scenario"] == "MOTOb"]
    assert all(ep["follow_gap_m"] == 20.0 and ep["lead_brake"] == 0.8 for ep in motob)

    ped = [ep for ep in plan if ep["scenario"] == "PED"]
    assert all(ep["lead_blueprint"].startswith("walker.") for ep in ped)
    assert all("trigger_dist_m" in ep for ep in ped)
    assert ped[0]["trigger_dist_m"] == pytest.approx(
        mod.ped_trigger_dist_m(30, 5, 3.5, 0.0)
    )

    cutin = [ep for ep in plan if ep["scenario"] == "CUTIN_CLOSE"]
    assert all(ep["cut_gap_m"] == 12.0 for ep in cutin)
    assert all(ep["other_kmh_delta"] == 10.0 for ep in cutin)
    assert all(ep["lead_blueprint"] == "vehicle.audi.tt" for ep in cutin)


def test_ped_trigger_dist_formula():
    mod = _load_fcw()
    # ego 36 km/h = 10 m/s; ped 3.6 km/h = 1 m/s; lateral 4 m; offset 0
    # trigger = 10 * 4 / 1 = 40 m
    assert mod.ped_trigger_dist_m(36.0, 3.6, 4.0, 0.0) == pytest.approx(40.0)
    # impact_offset_m=1 -> 10 * 3 / 1 = 30
    assert mod.ped_trigger_dist_m(36.0, 3.6, 4.0, 1.0) == pytest.approx(30.0)
    # km/h cancels: 50 km/h, 5 km/h, lateral 3.5
    assert mod.ped_trigger_dist_m(50.0, 5.0, 3.5, 0.0) == pytest.approx(35.0)


def test_brake_schedule_parse_and_validation():
    mod = _load_fcw()
    known = {"ep000_a", "ep001_b"}
    ok = mod.parse_brake_schedule(
        {"ep000_a": {"t_brake_s": 1.2, "brake": 1.0}},
        known_episodes=known,
    )
    assert ok == {"ep000_a": {"t_brake_s": 1.2, "brake": 1.0, "ramp_s": 0.0}}

    with pytest.raises(ValueError, match="unknown episode"):
        mod.parse_brake_schedule(
            {"ep999_missing": {"t_brake_s": 1.0, "brake": 0.5}},
            known_episodes=known,
        )
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        mod.parse_brake_schedule(
            {"ep000_a": {"t_brake_s": 1.0, "brake": 1.5}},
            known_episodes=known,
        )
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        mod.parse_brake_schedule(
            {"ep000_a": {"t_brake_s": 1.0, "brake": -0.1}},
            known_episodes=known,
        )


def test_dry_run_main_prints_51_json_items(capsys):
    mod = _load_fcw()
    rc = mod.main([
        "--protocol", str(_PROTOCOL),
        "--out", "_tmp_plan",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert isinstance(plan, list)
    assert len(plan) == 51
