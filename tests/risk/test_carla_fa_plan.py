"""Episode plan for CARLA false-alarm capture (no CARLA required)."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fa_capture.py"
_PROTOCOL = _REPO / "configs/risk/carla_fa_protocol_v1.json"

_EP_RE = re.compile(
    r"^ep\d{3}_(FOLLOW|CUTIN|ADJPASS)_[A-Za-z0-9]+_\d+kmh_[A-Za-z0-9_]+"
    r"(_g[\d.]+|_a[\d.]+)?$"
)


def _load_fa():
    spec = importlib.util.spec_from_file_location("carla_fa_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _protocol():
    with _PROTOCOL.open(encoding="utf-8") as f:
        return json.load(f)


def test_fa_plan_20_unique_scenario_counts_and_names():
    mod = _load_fa()
    plan = mod.build_fa_plan(_protocol())
    assert len(plan) == 20
    names = [ep["episode"] for ep in plan]
    assert len(names) == len(set(names))

    counts = {}
    for ep in plan:
        counts[ep["scenario"]] = counts.get(ep["scenario"], 0) + 1
    assert counts == {"FOLLOW": 8, "CUTIN": 8, "ADJPASS": 4}

    for ep in plan:
        assert _EP_RE.match(ep["episode"]), ep["episode"]
        if ep["scenario"] == "FOLLOW":
            assert re.search(r"_g[\d.]+$", ep["episode"])
            assert ep["duration_s"] == 180.0
            assert "start_gap_m" in ep
        elif ep["scenario"] == "CUTIN":
            assert re.search(r"_a[\d.]+$", ep["episode"])
            assert ep["duration_s"] == 30.0
            assert "lane_change_when_ahead_m" in ep
            assert "other_kmh_delta" in ep
        else:
            assert re.match(
                r"^ep\d{3}_ADJPASS_[A-Za-z0-9]+_\d+kmh_[A-Za-z0-9_]+$",
                ep["episode"],
            )
            assert ep["duration_s"] == 30.0
            assert ep["weather"]["name"] == "ClearNoon"


def test_fa_plan_blueprints_cycled_and_deterministic():
    mod = _load_fa()
    proto = _protocol()
    others = [str(x) for x in proto["other_blueprints"]]
    shorts = [mod._blueprint_short(bp) for bp in others]

    plan = mod.build_fa_plan(proto)
    follow_cutin = [ep for ep in plan if ep["scenario"] in ("FOLLOW", "CUTIN")]
    for i, ep in enumerate(follow_cutin):
        assert ep["other_blueprint"] == others[i % len(others)]
        assert shorts[i % len(shorts)] in ep["episode"]

    adj = [ep for ep in plan if ep["scenario"] == "ADJPASS"]
    assert [ep["other_blueprint"] for ep in adj] == others

    plan2 = mod.build_fa_plan(proto)
    assert [ep["episode"] for ep in plan2] == [ep["episode"] for ep in plan]
    assert plan2 == plan

    proto_alt = json.loads(json.dumps(proto))
    proto_alt["carla"]["seed"] = int(proto["carla"]["seed"]) + 1
    # same combinatorial expansion; seed is recorded for runtime RNG identity
    plan3 = mod.build_fa_plan(proto_alt)
    assert [ep["episode"] for ep in plan3] == [ep["episode"] for ep in plan]


def test_fa_dry_run_main_prints_20_json_items(capsys):
    mod = _load_fa()
    rc = mod.main([
        "--protocol", str(_PROTOCOL),
        "--out", "_tmp_fa_plan",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert isinstance(plan, list)
    assert len(plan) == 20
