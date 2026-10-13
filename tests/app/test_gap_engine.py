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
