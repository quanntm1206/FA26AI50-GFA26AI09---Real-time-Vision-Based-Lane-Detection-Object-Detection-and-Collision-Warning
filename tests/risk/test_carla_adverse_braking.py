"""Tests for carla_adverse_braking pure helpers (no CARLA)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/risk/carla_adverse_braking.py"
PROTOCOL = REPO / "configs/risk/carla_adverse_weather_protocol_p4_v1.json"
RULE = REPO / "configs/risk/safe_gap_rule_v1.json"


def _load_mod():
    spec = importlib.util.spec_from_file_location("carla_adverse_braking", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_mod()


@pytest.fixture(scope="module")
def protocol():
    with PROTOCOL.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def rule():
    sys.path.insert(0, str(REPO / "src"))
    from adas_baselines.risk.safe_gap import load_rule
    return load_rule(RULE)


def test_import_does_not_load_carla():
    before = set(sys.modules)
    _load_mod()
    after = set(sys.modules)
    assert "carla" not in after - before


def test_help_works():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--protocol" in proc.stdout
    assert "--rule" in proc.stdout
    assert "--out" in proc.stdout
    assert "--max-runs" in proc.stdout


def test_policy_gap_m_values(mod, rule):
    # law_dry: 2 s below 60 -> 27.8 m at 50 km/h
    v50 = 50.0 / 3.6
    v70 = 70.0 / 3.6
    v90 = 90.0 / 3.6
    assert mod.policy_gap_m("law_dry", v50, rule) == pytest.approx(2.0 * v50)
    assert mod.policy_gap_m("law_dry", v70, rule) == pytest.approx(55.0)
    assert mod.policy_gap_m("law_dry", v90, rule) == pytest.approx(70.0)

    assert mod.policy_gap_m("double", v50, rule) == pytest.approx(2.0 * 2.0 * v50)
    assert mod.policy_gap_m("double", v70, rule) == pytest.approx(110.0)
    assert mod.policy_gap_m("double", v90, rule) == pytest.approx(140.0)

    # stop_wet: t_r 1.5, mu 0.5
    for v, law in ((v50, 2.0 * v50), (v70, 55.0), (v90, 70.0)):
        stop = v * 1.5 + (v * v) / (2.0 * 0.5 * 9.81)
        assert mod.policy_gap_m("stop_wet", v, rule) == pytest.approx(max(law, stop))


def test_run_grid_162_unique(mod, protocol):
    specs = mod.run_grid(protocol)
    assert len(specs) == 162
    keys = [
        (s["friction"], s["speed_kmh"], s["reaction_time_s"], s["policy"], s["scenario"])
        for s in specs
    ]
    assert len(set(keys)) == 162


def test_calibration_grid_18x3(mod, protocol):
    specs = mod.calibration_grid(protocol)
    assert len(specs) == 54  # 18 x 3
    base = {
        (s["vehicle"], s["friction"], s["speed_kmh"])
        for s in specs
    }
    assert len(base) == 18
    for vehicle in ("ego", "lead"):
        for friction in protocol["friction"]["conditions"]:
            for speed in protocol["speeds_kmh"]:
                repeats = [
                    s for s in specs
                    if s["vehicle"] == vehicle
                    and s["friction"] == friction
                    and s["speed_kmh"] == float(speed)
                ]
                assert len(repeats) == 3
                assert {s["repeat"] for s in repeats} == {0, 1, 2}


def test_effective_mu(mod):
    v = 20.0
    d = (v * v) / (2.0 * 9.81 * 0.7)
    assert mod.effective_mu(v, d) == pytest.approx(0.7)


def test_summarise_acceptable_and_smallest(mod, protocol):
    # synthetic: dry — law_dry collides once => unacceptable; stop_wet and double ok;
    # prefer stop_wet (smaller mean gap than double)
    results = []
    frictions = list(protocol["friction"]["conditions"].keys())
    policies = list(protocol["policies"].keys())
    scenarios = list(protocol["scenarios"].keys())
    for friction in frictions:
        for policy in policies:
            for scenario in scenarios:
                collided = friction == "dry" and policy == "law_dry" and scenario == "S1_lead_brake_equal"
                # give distinct policy gaps so ranking works
                pg = {"law_dry": 30.0, "stop_wet": 45.0, "double": 60.0}[policy]
                results.append({
                    "friction": friction,
                    "speed_kmh": 50.0,
                    "reaction_time_s": 1.0,
                    "policy": policy,
                    "scenario": scenario,
                    "policy_gap": pg,
                    "min_gap": -0.5 if collided else 5.0,
                    "collided": collided,
                    "impact_speed_kmh": 10.0 if collided else 0.0,
                })

    summary = mod.summarise(results, protocol)
    dry = summary["per_condition_policy"]["dry"]
    assert dry["law_dry"]["ACCEPTABLE"] is False
    assert dry["law_dry"]["collisions"] == 1
    assert dry["stop_wet"]["ACCEPTABLE"] is True
    assert dry["double"]["ACCEPTABLE"] is True
    assert summary["preferred_policy"]["dry"]["policy"] == "stop_wet"

    # wet: all acceptable -> prefer law_dry (smallest gap)
    assert summary["preferred_policy"]["wet"]["policy"] == "law_dry"

    # make wet_worn all collide -> none + extra gap
    for r in results:
        if r["friction"] == "wet_worn":
            r["collided"] = True
            r["min_gap"] = 1.0
            # needed = policy_gap - min_gap
    summary2 = mod.summarise(results, protocol)
    pref = summary2["preferred_policy"]["wet_worn"]
    assert pref["policy"] == "none"
    # max needed among wet_worn: double 60 - 1 = 59
    assert pref["extra_gap_needed_m"] == pytest.approx(59.0)


def test_braking_uses_physics_not_velocity_reset():
    """Only the S3 lead (teleported out of the lane) may be zeroed; braking vehicles must decelerate physically."""
    from pathlib import Path as _P
    src = (_P(__file__).resolve().parents[2] / "scripts/risk/carla_adverse_braking.py").read_text(encoding="utf-8")
    assert src.count("set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))") == 1
