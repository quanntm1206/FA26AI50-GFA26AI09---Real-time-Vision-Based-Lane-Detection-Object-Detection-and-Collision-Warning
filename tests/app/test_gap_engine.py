from __future__ import annotations

import pytest

from adas_baselines.app.gap_engine import GapEngine
from adas_baselines.risk.safe_gap import assess, load_rule, required_gap_m


def _risk(range_m: float, t_ns: int = 1_000_000_000) -> dict:
    return {
        "track_id": "lead1",
        "timestamp_ns": t_ns,
        "class": "car",
        "lane_relation": {"relation": "SAME_LANE"},
        "fused": {"stale": False, "range_longitudinal_m": range_m, "range_sigma_m": 0.0},
    }


def test_gap_engine_too_close_and_safe():
    eng = GapEngine(adverse=False, k=0.0)
    rule = load_rule("configs/risk/safe_gap_rule_v2.json")
    speed_mps = 50.0 / 3.6
    req, _, _ = required_gap_m(speed_mps, rule, adverse=False)
    assert req == pytest.approx(2.0 * speed_mps)

    out20 = eng.step(0, 1_000_000_000, [_risk(20.0)], None, (speed_mps, 0.0, "gps"))
    ref20 = assess(20.0, 0.0, speed_mps, 0.0, rule, adverse=False, k=0.0)
    assert out20["required_gap_m"] == pytest.approx(ref20["required_gap_m"])
    assert out20["state"] == "TOO_CLOSE"
    assert out20["range_m"] == 20.0

    out40 = eng.step(1, 1_100_000_000, [_risk(40.0, 1_100_000_000)], None, (speed_mps, 0.0, "gps"))
    ref40 = assess(40.0, 0.0, speed_mps, 0.0, rule, adverse=False, k=0.0)
    assert out40["required_gap_m"] == pytest.approx(ref40["required_gap_m"])
    assert out40["state"] == "SAFE"


def test_gap_engine_default_lead_mode_hybrid_img():
    eng = GapEngine()
    assert eng.lead_mode == "hybrid_img"
    assert eng.margin_frac == 0.2
    assert eng.corridor_max_m == 40.0
    assert eng.lead_hold_s == 2.0


def test_gap_engine_holds_lead_when_selection_drops():
    """Sticky lead: when hybrid_img finds nothing for < hold_s, keep last lead."""
    eng = GapEngine(adverse=False, k=0.0, lead_mode="hybrid_img", lead_hold_s=2.0)
    t0 = 1_000_000_000
    speed = (50.0 / 3.6, 0.0, "gps")
    selected = {
        "track_id": "lead1",
        "timestamp_ns": t0,
        "class": "car",
        "lane_relation": {"relation": "SAME_LANE"},
        "fused": {
            "stale": False,
            "range_longitudinal_m": 40.0,
            "range_sigma_m": 0.0,
            "range_lateral_m": 0.0,
        },
    }
    out0 = eng.step(0, t0, [selected], None, speed, track_rows=[], lane_row=None)
    assert out0["lead_track_id"] == "lead1"
    assert out0["lead_mode"] == "hybrid_img"
    assert "LEAD_SELECTED" in out0["lead_reasons"]

    t1 = t0 + int(1.0 * 1e9)
    dropped = {
        "track_id": "lead1",
        "timestamp_ns": t1,
        "class": "car",
        "lane_relation": {"relation": "UNKNOWN"},
        "fused": {
            "stale": False,
            "range_longitudinal_m": 39.0,
            "range_sigma_m": 0.0,
            "range_lateral_m": 0.1,
        },
    }
    # No corridor / ego-lane image → selector empty; hold keeps lead within 2 s.
    out1 = eng.step(1, t1, [dropped], None, speed, track_rows=[], lane_row=None)
    assert out1["lead_track_id"] == "lead1"
    assert out1["range_m"] == pytest.approx(39.0)
    assert "LEAD_HELD" in out1["lead_reasons"]


def test_gap_engine_reset_lead_hold_on_session():
    eng = GapEngine(lead_mode="hybrid_img", lead_hold_s=2.0)
    t0 = 1_000_000_000
    speed = (10.0, 0.0, "gps")
    selected = _risk(40.0, t0)
    selected["fused"]["range_lateral_m"] = 0.0
    eng.step(0, t0, [selected], None, speed)
    eng.reset_lead_hold()
    t1 = t0 + int(0.5 * 1e9)
    dropped = {
        "track_id": "lead1",
        "timestamp_ns": t1,
        "class": "car",
        "lane_relation": {"relation": "UNKNOWN"},
        "fused": {
            "stale": False,
            "range_longitudinal_m": 39.0,
            "range_sigma_m": 0.0,
            "range_lateral_m": 0.0,
        },
    }
    out = eng.step(1, t1, [dropped], None, speed, track_rows=[], lane_row=None)
    assert out["lead_track_id"] is None
    assert "LEAD_HELD" not in out["lead_reasons"]


def test_gap_engine_hybrid_mode_still_available():
    eng = GapEngine(lead_mode="hybrid", lead_hold_s=0.0)
    assert eng.lead_mode == "hybrid"
    speed = (50.0 / 3.6, 0.0, "gps")
    out = eng.step(0, 1_000_000_000, [_risk(40.0)], None, speed)
    assert out["lead_track_id"] == "lead1"
    assert out["lead_mode"] == "hybrid"
