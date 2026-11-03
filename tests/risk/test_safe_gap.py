from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from adas_baselines.risk.safe_gap import (
    REPO_ROOT,
    SpeedSample,
    SpeedSeries,
    assess,
    load_rule,
    required_gap_m,
    select_lead,
    select_lead_corridor,
    select_lead_hybrid,
    visibility_check,
)


@pytest.fixture
def rule():
    return load_rule()


def _mps(kmh: float) -> float:
    return kmh / 3.6


def test_required_gap_boundaries(rule):
    g, rid, _ = required_gap_m(_mps(59.9), rule)
    assert rid == "time_headway_2s"
    assert g == pytest.approx(2.0 * _mps(59.9))
    assert required_gap_m(_mps(60.0), rule)[0] == pytest.approx(35.0)
    assert required_gap_m(_mps(60.1), rule)[0] == pytest.approx(55.0)
    assert required_gap_m(_mps(80.0), rule)[0] == pytest.approx(55.0)
    assert required_gap_m(_mps(80.1), rule)[0] == pytest.approx(70.0)
    assert required_gap_m(_mps(100.0), rule)[0] == pytest.approx(70.0)
    assert required_gap_m(_mps(100.1), rule)[0] == pytest.approx(100.0)
    assert required_gap_m(_mps(120.0), rule)[0] == pytest.approx(100.0)
    g, rid, reasons = required_gap_m(_mps(120.1), rule)
    assert g == pytest.approx(100.0)
    assert rid == "vn_tt38_2024_art11"
    assert "OUT_OF_TABLE" in reasons


def test_required_gap_none_negative_nan(rule):
    for v in (None, -1.0, float("nan")):
        g, rid, reasons = required_gap_m(v, rule)
        assert g is None and rid == "none" and reasons == ["NO_SPEED"]


def test_adverse_reason(rule):
    _, _, reasons = required_gap_m(_mps(70), rule, adverse=True)
    assert "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED" in reasons


def test_values_from_rule_not_hardcoded():
    custom = {
        "schema": "quan-safe-gap-rule-v1",
        "table_kmh_m": [[60.0, 60.0, 11.0], [60.0, 80.0, 22.0], [80.0, 100.0, 33.0], [100.0, 120.0, 44.0]],
        "below_60_rule": {"type": "time_headway", "seconds": 3.0},
        "above_120": {"gap_m": 77.0, "reason_code": "OUT_OF_TABLE"},
        "adverse_conditions_reason_code": "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED",
    }
    assert required_gap_m(_mps(50), custom)[0] == pytest.approx(3.0 * _mps(50))
    assert required_gap_m(_mps(60), custom)[0] == 11.0
    assert required_gap_m(_mps(70), custom)[0] == 22.0
    assert required_gap_m(_mps(90), custom)[0] == 33.0
    assert required_gap_m(_mps(110), custom)[0] == 44.0
    assert required_gap_m(_mps(130), custom)[0] == 77.0

def test_speed_series_interpolation_and_guards(tmp_path: Path):
    gps = tmp_path / "gps.csv"
    with gps.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_ms", "speed_mps", "speed_acc_mps"])
        w.writeheader()
        w.writerow({"video_ms": "0", "speed_mps": "10", "speed_acc_mps": "0.1"})
        w.writerow({"video_ms": "1000", "speed_mps": "20", "speed_acc_mps": "0.2"})
        w.writerow({"video_ms": "3000", "speed_mps": "30", "speed_acc_mps": "0.3"})
    series = SpeedSeries.from_gps_csv(gps)
    assert series.at(0.0) == (10.0, 0.1)
    sp, sg = series.at(500.0)
    assert sp == pytest.approx(15.0)
    assert sg == pytest.approx(0.2)
    assert series.at(2000.0) is None  # gap 2000 > 1500
    # sigma too high
    series2 = SpeedSeries([SpeedSample(0, 10, 0.5), SpeedSample(1000, 20, 1.5)])
    assert series2.at(500.0) is None
    assert series.at(-1.0) is None
    assert series.at(4000.0) is None


def _rec(rel, stale, rng, ts, track_id="t1"):
    return {
        "track_id": track_id,
        "timestamp_ns": ts,
        "lane_relation": {"relation": rel},
        "fused": {"stale": stale, "range_longitudinal_m": rng, "range_sigma_m": 0.5},
    }


def test_select_lead_filters_and_nearest():
    t = 1_000_000_000
    records = [
        _rec("OTHER", False, 10.0, t, "other"),
        _rec("SAME_LANE", True, 8.0, t, "stale"),
        _rec("SAME_LANE", False, -1.0, t, "neg"),
        _rec("SAME_LANE", False, 12.0, t - 400_000_000, "old"),  # 400ms
        _rec("SAME_LANE", False, 9.0, t + 10_000_000, "future"),
        _rec("SAME_LANE", False, 20.0, t - 50_000_000, "far"),
        _rec("SAME_LANE", False, 5.0, t - 50_000_000, "near"),
    ]
    lead = select_lead(records, t)
    assert lead is not None and lead["track_id"] == "near"
    assert select_lead([], t) is None


def test_assess_states(rule):
    # TOO_CLOSE: range well below required at 70 km/h (55m)
    r = assess(10.0, 0.0, _mps(70), 0.0, rule)
    assert r["state"] == "TOO_CLOSE"
    assert r["margin_m"] == pytest.approx(10.0 - 55.0)
    # SAFE
    r = assess(100.0, 0.0, _mps(70), 0.0, rule)
    assert r["state"] == "SAFE"
    # UNCERTAIN via sigma widening around the boundary
    r = assess(55.0, 5.0, _mps(70), 0.0, rule)
    assert r["state"] == "UNCERTAIN"
    # UNKNOWN missing speed
    r = assess(50.0, 0.0, None, None, rule)
    assert r["state"] == "UNKNOWN" and "NO_SPEED" in r["reason_codes"]
    # UNKNOWN missing range
    r = assess(None, None, _mps(70), 0.0, rule)
    assert r["state"] == "UNKNOWN" and "NO_LEAD_RANGE" in r["reason_codes"]
    # sigma on speed widens required band -> UNCERTAIN
    r = assess(55.0, 0.0, _mps(70), 5.0, rule)  # large speed sigma
    assert r["state"] == "UNCERTAIN"


def _crec(stale, rng, lat, ts, track_id="t1"):
    return {
        "track_id": track_id,
        "timestamp_ns": ts,
        "lane_relation": {"relation": "UNKNOWN"},
        "fused": {
            "stale": stale,
            "range_longitudinal_m": rng,
            "range_lateral_m": lat,
            "range_sigma_m": 0.5,
        },
    }


def test_select_lead_corridor_inside_outside_curved_and_nearest():
    t = 1_000_000_000
    # y(x) = 0 + 0.01*x + 0*x^2; width 2 -> half 1
    corridor = {
        "frame_id": "f",
        "corridor": {"source": "detected", "width_m": 2.0, "centerline_coeffs": [0.0, 0.01, 0.0], "reject_reason": None},
    }
    inside = _crec(False, 20.0, 0.01 * 20.0 + 0.2, t, "in")
    outside = _crec(False, 15.0, 0.01 * 15.0 + 2.0, t, "out")
    nearer = _crec(False, 10.0, 0.01 * 10.0, t, "near")
    lead, reasons = select_lead_corridor([outside, inside, nearer], corridor, t)
    assert lead["track_id"] == "near"
    assert "LEAD_BY_CORRIDOR" in reasons


def test_select_lead_corridor_filters_and_reasons():
    t = 1_000_000_000
    corridor = {
        "corridor": {
            "source": "virtual",
            "width_m": 3.0,
            "centerline_coeffs": [0.0, 0.0, 0.0],
            "reject_reason": "low_conf",
        }
    }
    records = [
        _crec(True, 10.0, 0.0, t, "stale"),
        _crec(False, 10.0, 0.0, t - 400_000_000, "old"),
        _crec(False, 90.0, 0.0, t, "far"),  # > max_range 80
        _crec(False, 12.0, 0.0, t, "ok"),
    ]
    lead, reasons = select_lead_corridor(records, corridor, t, max_range_m=80.0)
    assert lead["track_id"] == "ok"
    assert "LEAD_BY_CORRIDOR" in reasons
    assert "CORRIDOR_VIRTUAL" in reasons
    assert "CORRIDOR_REJECT_low_conf" in reasons

    lead, reasons = select_lead_corridor(records, None, t)
    assert lead is None and reasons == ["NO_CORRIDOR"]
    lead, reasons = select_lead_corridor(records, {"corridor": None}, t)
    assert lead is None and reasons == ["NO_CORRIDOR"]

    empty_corr = {"corridor": {"source": "held", "width_m": 1.0, "centerline_coeffs": [0, 0, 0], "reject_reason": None}}
    lead, reasons = select_lead_corridor([_crec(False, 10.0, 5.0, t)], empty_corr, t)
    assert lead is None
    assert "NO_LEAD_IN_CORRIDOR" in reasons
    assert "CORRIDOR_HELD" in reasons

def test_select_lead_hybrid_lane_wins_fallback_and_adjacent():
    t = 1_000_000_000
    corridor = {
        "corridor": {
            "source": "detected",
            "width_m": 4.0,
            "centerline_coeffs": [0.0, 0.0, 0.0],
            "reject_reason": None,
        }
    }
    same = _rec("SAME_LANE", False, 30.0, t, "lane")
    unk = _crec(False, 10.0, 0.0, t, "unk")
    adj = {
        "track_id": "adj",
        "timestamp_ns": t,
        "lane_relation": {"relation": "ADJACENT"},
        "fused": {"stale": False, "range_longitudinal_m": 5.0, "range_lateral_m": 0.0, "range_sigma_m": 0.5},
    }
    lead, reasons = select_lead_hybrid([same, unk, adj], corridor, t)
    assert lead["track_id"] == "lane"
    assert reasons == ["LEAD_BY_LANE_RELATION"]

    lead, reasons = select_lead_hybrid([unk, adj], corridor, t)
    assert lead["track_id"] == "unk"
    assert "LEAD_BY_CORRIDOR" in reasons
    assert "LEAD_BY_CORRIDOR_FALLBACK" in reasons

    only_adj = [adj]
    lead, reasons = select_lead_hybrid(only_adj, corridor, t)
    assert lead is None
    assert "LEAD_BY_CORRIDOR_FALLBACK" in reasons
    assert "NO_LEAD_IN_CORRIDOR" in reasons


@pytest.fixture
def rule_v2():
    return load_rule(REPO_ROOT / "configs" / "risk" / "safe_gap_rule_v2.json")


def test_load_rule_v1_and_v2(rule, rule_v2):
    assert rule["schema"] == "quan-safe-gap-rule-v1"
    assert rule_v2["schema"] == "quan-safe-gap-rule-v2"
    assert "adverse_policy" in rule_v2
    assert "visibility_check" in rule_v2


def test_v2_adverse_doubles_gap(rule_v2):
    dry50, rid50, reasons50 = required_gap_m(_mps(50), rule_v2)
    assert dry50 == pytest.approx(27.8, abs=0.05)
    assert rid50 == "time_headway_2s"
    adv50, rid50a, reasons50a = required_gap_m(_mps(50), rule_v2, adverse=True)
    assert adv50 == pytest.approx(55.6, abs=0.05)
    assert rid50a == "time_headway_2s+adverse_x2"
    assert "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED" in reasons50a
    assert "ADVERSE_POLICY_X2" in reasons50a

    dry70, rid70, _ = required_gap_m(_mps(70), rule_v2)
    assert dry70 == pytest.approx(55.0)
    assert rid70 == "vn_tt38_2024_art11"
    adv70, rid70a, reasons70a = required_gap_m(_mps(70), rule_v2, adverse=True)
    assert adv70 == pytest.approx(110.0)
    assert rid70a == "vn_tt38_2024_art11+adverse_x2"
    assert "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED" in reasons70a
    assert "ADVERSE_POLICY_X2" in reasons70a


def test_v2_condition_argument(rule_v2):
    gap, rid, reasons = required_gap_m(_mps(70), rule_v2, condition="rain")
    assert gap == pytest.approx(110.0)
    assert rid == "vn_tt38_2024_art11+adverse_x2"
    assert "ADVERSE_POLICY_X2" in reasons
    # non-listed condition does not double
    gap2, rid2, reasons2 = required_gap_m(_mps(70), rule_v2, condition="dry")
    assert gap2 == pytest.approx(55.0)
    assert rid2 == "vn_tt38_2024_art11"
    assert "ADVERSE_POLICY_X2" not in reasons2


def test_v2_assess_uses_doubled_gap_for_lo_hi(rule_v2):
    r = assess(100.0, 0.0, _mps(70), 0.0, rule_v2, adverse=True)
    assert r["required_gap_m"] == pytest.approx(110.0)
    assert r["required_gap_lo_m"] == pytest.approx(110.0)
    assert r["required_gap_hi_m"] == pytest.approx(110.0)
    assert r["rule_id"] == "vn_tt38_2024_art11+adverse_x2"


def test_visibility_check_v2(rule_v2, rule):
    bad = visibility_check(_mps(90), 50.0, rule_v2, wet=True)
    assert bad["ok"] is False
    assert "SPEED_TOO_HIGH_FOR_VISIBILITY" in bad["reason_codes"]
    good = visibility_check(_mps(90), 150.0, rule_v2, wet=True)
    assert good["ok"] is True
    assert good["reason_codes"] == []
    with pytest.raises(ValueError):
        visibility_check(_mps(90), 50.0, rule, wet=True)


def test_v1_adverse_unchanged_gap(rule):
    dry, _, _ = required_gap_m(_mps(70), rule)
    adv, rid, reasons = required_gap_m(_mps(70), rule, adverse=True)
    assert adv == pytest.approx(dry)
    assert rid == "vn_tt38_2024_art11"
    assert "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED" in reasons
    assert "ADVERSE_POLICY_X2" not in reasons
