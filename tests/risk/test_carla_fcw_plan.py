"""Episode plan for CARLA FCW capture (no CARLA required)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fcw_capture.py"
_PROTOCOL = _REPO / "configs/risk/carla_fcw_protocol_v1.json"


def _load_fcw():
    spec = importlib.util.spec_from_file_location("carla_fcw_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _protocol():
    with _PROTOCOL.open(encoding="utf-8") as f:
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
