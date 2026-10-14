"""Gate evaluation and decision assembly."""
from __future__ import annotations


def test_gates_pass_and_fail(h4):
    assert h4.evaluate_label_gate(0.90)["pass"]
    assert not h4.evaluate_label_gate(0.89)["pass"]
    assert h4.evaluate_marking_gate(0.90, 0.95)["pass"]
    assert not h4.evaluate_marking_gate(0.90, 0.94)["pass"]
    assert h4.evaluate_crossing_gate(0.90, 0.90, 0.05)["pass"]
    assert not h4.evaluate_crossing_gate(0.90, 0.90, 0.06)["pass"]


def test_assemble_decision_reports_tight_separately(h4):
    routes = [
        {
            "name": "t6road10",
            "road_id": 10,
            "lane_id": -4,
            "radius_m_approx": 20.0,
            "curve_class": "tight",
        },
        {
            "name": "t6road50",
            "road_id": 50,
            "lane_id": 2,
            "radius_m_approx": 51.6,
            "curve_class": "medium",
        },
    ]
    label = {"ClearNoon": {"coverage": 0.95}, "WetCloudySunset": {"coverage": 0.91}}
    marking = {
        "all": {"coverage": 0.99, "type_accuracy": 0.98},
        "route=t6road10": {"coverage": 0.97, "type_accuracy": 0.96},
        "route=t6road50": {"coverage": 0.99, "type_accuracy": 0.99},
    }
    crossing = {
        "all": {"coverage": 0.99, "f1": 0.95, "stay_fp_rate": 0.01},
        "route=t6road10": {"coverage": 0.98, "f1": 0.93, "stay_fp_rate": 0.02},
        "route=t6road50": {"coverage": 0.99, "f1": 0.96, "stay_fp_rate": 0.0},
    }
    d = h4.assemble_decision(
        routes=routes,
        label_by_weather=label,
        marking_strata=marking,
        crossing_strata=crossing,
        created_utc="2026-10-14T00:00:00+00:00",
        probe_path="probe.json",
    )
    assert d["decision"] == "GO"
    assert "t6road10" in d["tight_curve"]
    assert "t6road50" not in d["tight_curve"]
    assert d["mixed_markings"]["status"] == "NOT_VERIFIABLE"
    assert d["one_shot"] is True


def test_assemble_decision_nogo_on_failed_gate(h4):
    routes = [{"name": "t6road10", "road_id": 10, "lane_id": -1, "radius_m_approx": 20.0, "curve_class": "tight"}]
    d = h4.assemble_decision(
        routes=routes,
        label_by_weather={"ClearNoon": {"coverage": 0.5}},
        marking_strata={"all": {"coverage": 0.99, "type_accuracy": 0.99}, "route=t6road10": {"coverage": 0.99, "type_accuracy": 0.99}},
        crossing_strata={"all": {"coverage": 0.99, "f1": 0.99, "stay_fp_rate": 0.0}, "route=t6road10": {"coverage": 0.99, "f1": 0.99, "stay_fp_rate": 0.0}},
        created_utc="2026-10-14T00:00:00+00:00",
    )
    assert d["decision"] == "NO-GO"


def test_protocol_draft_lists_verifiable_types(h4):
    probe = {
        "map": "Town06_Opt",
        "chosen": [
            {"road_id": 10, "lane_id": -4, "left": "Broken", "right": "Broken", "radius_m_approx": 20},
            {"road_id": 50, "lane_id": 1, "left": "Solid", "right": "Broken", "radius_m_approx": 60},
        ],
    }
    draft = h4.build_protocol_draft(probe, date="2026-10-14")
    assert draft["one_shot"] is True
    assert draft["weathers"] == ["ClearNoon", "WetCloudySunset"]
    assert "Broken" in draft["verifiable_marking_types"]
    assert "Solid" in draft["verifiable_marking_types"]
    assert "NOT VERIFIABLE" in draft["not_verifiable"]
    assert draft["gate_thresholds"]["marking"]["type_accuracy"] == 0.95
