"""capture_version 2 helpers + plan expansion + golden plan lock (no CARLA)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fcw_capture.py"
_GOLDEN = _REPO / "tests/risk/fixtures/fcw_plan_golden"
_CONFIGS = _REPO / "configs/risk"


def _load_fcw():
    spec = importlib.util.spec_from_file_location("carla_fcw_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_fcw()


def test_existing_protocol_plans_byte_identical_to_golden(mod):
    """All existing crash_*.json / carla_fcw_protocol_v*.json plans stay unchanged."""
    paths = sorted(_CONFIGS.glob("crash_*.json")) + sorted(_CONFIGS.glob("carla_fcw_protocol_v*.json"))
    checked = 0
    for path in paths:
        golden_path = _GOLDEN / f"{path.stem}.json"
        if not golden_path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            proto = json.load(f)
        with golden_path.open(encoding="utf-8") as f:
            golden = json.load(f)
        assert "capture_version" not in proto or int(proto.get("capture_version", 1)) != 2
        plan = mod.build_fcw_plan(proto)
        assert plan == golden, path.name
        checked += 1
    assert checked >= 8


def test_v2_plan_speeds_overlaps_variants_unique(mod):
    proto = {
        "capture_version": 2,
        "ego_width_m": 2.0,
        "weathers": [{"name": "ClearNoon", "adverse": False}],
        "lead_blueprints": ["vehicle.audi.tt"],
        "moto_blueprints": ["vehicle.yamaha.yzf"],
        "walker_blueprints": ["walker.pedestrian.0001"],
        "scenarios": {
            "CCRs": {
                "ego_kmh": [30, 40],
                "lead_kmh": 0,
                "initial_gap_m": 80,
                "overlaps": [1.0, 0.5, -0.5],
                "weathers": "ClearNoon",
            },
            "CCRb": {
                "ego_kmh": [50],
                "lead_kmh": 50,
                "follow_gap_m": [12, 40],
                "lead_decel_mps2": [2, 6],
                "cruise_s": 10.0,
                "overlaps": [1.0, 0.5],
                "weathers": "ClearNoon",
            },
            "PED": {
                "ego_kmh": [30],
                "ped_speed_kmh": 5,
                "ped_cross_at_m": 40,
                "impact_points": [0.25, 0.5, 0.75],
                "weathers": "ClearNoon",
            },
        },
    }
    plan = mod.build_fcw_plan(proto)
    names = [ep["episode"] for ep in plan]
    assert len(names) == len(set(names))
    # CCRs: 2 speeds x 3 overlaps x 1 lead x 1 weather = 6
    # CCRb: 1 x 2 gaps x 2 decels x 2 overlaps x 1 lead x 1 weather = 8
    # PED: 1 x 3 impact x 1 walker x 1 weather = 3
    assert len(plan) == 6 + 8 + 3
    ccrs = [ep for ep in plan if ep["scenario"] == "CCRs"]
    assert all("overlap" in ep for ep in ccrs)
    assert {ep["overlap"] for ep in ccrs} == {1.0, 0.5, -0.5}
    ccrb = [ep for ep in plan if ep["scenario"] == "CCRb"]
    assert all(ep.get("lead_decel_mps2") in (2.0, 6.0) for ep in ccrb)
    assert all(ep.get("lead_brake") is None for ep in ccrb)
    ped = [ep for ep in plan if ep["scenario"] == "PED"]
    assert {ep["impact_point"] for ep in ped} == {0.25, 0.5, 0.75}
    assert all("t_trigger_s" in ep for ep in ped)


def test_overlap_offset_function(mod):
    assert mod.overlap_lateral_offset_m(1.0, 2.0) == pytest.approx(0.0)
    assert mod.overlap_lateral_offset_m(0.5, 2.0) == pytest.approx(1.0)
    assert mod.overlap_lateral_offset_m(-0.5, 2.0) == pytest.approx(-1.0)
    assert mod.overlap_lateral_offset_m(0.0, 2.0) == pytest.approx(2.0)


def test_kinematic_decel_profile(mod):
    assert mod.kinematic_decel_speed_mps(20.0, 5.0, 0.0) == pytest.approx(20.0)
    assert mod.kinematic_decel_speed_mps(20.0, 5.0, 2.0) == pytest.approx(10.0)
    assert mod.kinematic_decel_speed_mps(20.0, 5.0, 5.0) == pytest.approx(0.0)
    assert mod.kinematic_decel_speed_mps(20.0, 5.0, 6.0) == pytest.approx(0.0)


def test_brake_ramp_function(mod):
    assert mod.brake_ramp_value(1.0, 0.5, 1.0, 0.0) == pytest.approx(0.0)
    assert mod.brake_ramp_value(1.0, 1.0, 1.0, 0.0) == pytest.approx(1.0)
    assert mod.brake_ramp_value(0.8, 1.5, 1.0, 2.0) == pytest.approx(0.2)
    assert mod.brake_ramp_value(0.8, 3.0, 1.0, 2.0) == pytest.approx(0.8)
    assert mod.brake_ramp_value(0.8, 4.0, 1.0, 2.0) == pytest.approx(0.8)


def test_ped_cpna_trigger_and_lateral_start(mod):
    ego_w = 2.0
    start = mod.ped_v2_lateral_start_m(ego_w, clearance_m=2.0, near_side_right=True)
    assert start == pytest.approx(3.0)  # 1.0 + 2.0
    # CPNA-25/50/75 impact laterals from near (right) side
    assert mod.ped_impact_lateral_m(0.25, ego_w) == pytest.approx(0.5)
    assert mod.ped_impact_lateral_m(0.5, ego_w) == pytest.approx(0.0)
    assert mod.ped_impact_lateral_m(0.75, ego_w) == pytest.approx(-0.5)

    # ego 36 km/h = 10 m/s; ped 3.6 km/h = 1 m/s; cross at 40 m
    # CPNA-50: lat travel |3-0|=3 -> d_impact=30; t_trigger=(40-30)/10=1.0
    t50 = mod.ped_v2_trigger_time_s(36.0, 3.6, 40.0, start, 0.5, ego_w)
    assert t50 == pytest.approx(1.0)
    # CPNA-25: travel |3-0.5|=2.5 -> d=25; t=(40-25)/10=1.5
    t25 = mod.ped_v2_trigger_time_s(36.0, 3.6, 40.0, start, 0.25, ego_w)
    assert t25 == pytest.approx(1.5)
    # CPNA-75: travel |3-(-0.5)|=3.5 -> d=35; t=(40-35)/10=0.5
    t75 = mod.ped_v2_trigger_time_s(36.0, 3.6, 40.0, start, 0.75, ego_w)
    assert t75 == pytest.approx(0.5)


def test_ped_v2_ego_preroll_shifts_short_triggers(mod):
    """50 km/h CPNA with short t_trigger must preroll so walk starts after warmup+1."""
    warmup_s = 2.0
    frame_s = 0.1
    # Analytic trigger before NCAP open -> positive preroll, target t = warmup+1+frame.
    t_short = 1.75
    preroll = mod.ped_v2_ego_preroll_m(50.0, t_short, warmup_s)
    v = 50.0 / 3.6
    assert preroll == pytest.approx(v * (warmup_s + 1.0 + frame_s - t_short))
    # Long trigger already clears the window -> no preroll.
    assert mod.ped_v2_ego_preroll_m(30.0, 5.0, warmup_s) == pytest.approx(0.0)


def test_ped_plan_straight_need_m(mod):
    assert mod._ped_plan_straight_need_m([]) == 0.0
    assert mod._ped_plan_straight_need_m([{"scenario": "CCRs"}]) == 0.0
    need = mod._ped_plan_straight_need_m([
        {"scenario": "PED", "ped_cross_at_m": 90.0},
        {"scenario": "PED", "ped_cross_at_m": 60.0},
    ], margin_m=5.0)
    assert need == pytest.approx(95.0)


def test_ped_v2_plan_amendment4_no_preroll_at_90m(mod):
    """amendment_4 ped_cross_at_m=90 -> trigger after NCAP open, no preroll."""
    proto = {
        "capture_version": 2,
        "warmup_s": 2.0,
        "ego_width_m": 2.1,
        "weathers": [{"name": "ClearNoon", "adverse": False}],
        "walker_blueprints": ["walker.pedestrian.0001"],
        "scenarios": {
            "PED": {
                "ego_kmh": [50],
                "ped_speed_kmh": 5,
                "ped_cross_at_m": 90,
                "impact_points": [0.75],
                "weathers": "ClearNoon",
            },
        },
    }
    ep = mod.build_fcw_plan(proto)[0]
    assert ep["ego_preroll_m"] == pytest.approx(0.0)
    assert ep["ped_cross_at_m"] == pytest.approx(90.0)
    assert ep["t_trigger_s"] >= 2.0 + 1.0


def test_ped_v2_plan_applies_preroll_fields(mod):
    proto = {
        "capture_version": 2,
        "warmup_s": 2.0,
        "ego_width_m": 2.0,
        "weathers": [{"name": "ClearNoon", "adverse": False}],
        "walker_blueprints": ["walker.pedestrian.0001"],
        "scenarios": {
            "PED": {
                "ego_kmh": [50],
                "ped_speed_kmh": 5,
                "ped_cross_at_m": 60,
                "impact_points": [0.75],
                "weathers": "ClearNoon",
            },
        },
    }
    plan = mod.build_fcw_plan(proto)
    assert len(plan) == 1
    ep = plan[0]
    assert ep["ego_preroll_m"] > 0.0
    assert ep["ped_cross_at_m"] == pytest.approx(60.0 + ep["ego_preroll_m"])
    assert ep["t_trigger_s"] == pytest.approx(2.0 + 1.0 + 0.1)


def test_ped_in_path(mod):
    assert mod.ped_in_path(0.0, 2.0) is True
    assert mod.ped_in_path(1.0, 2.0) is True  # = w/2
    assert mod.ped_in_path(1.3, 2.0) is True  # = w/2 + 0.3
    assert mod.ped_in_path(1.31, 2.0) is False


def test_oriented_bbox_overlap_xy(mod):
    # Identical axis-aligned boxes overlap.
    assert mod.oriented_bbox_overlap_xy(
        (0.0, 0.0), 0.0, (1.0, 0.5),
        (0.0, 0.0), 0.0, (1.0, 0.5),
    )
    # Separated along x.
    assert not mod.oriented_bbox_overlap_xy(
        (0.0, 0.0), 0.0, (1.0, 0.5),
        (3.0, 0.0), 0.0, (1.0, 0.5),
    )
    # Touching edges still overlap (closed SAT).
    assert mod.oriented_bbox_overlap_xy(
        (0.0, 0.0), 0.0, (1.0, 0.5),
        (2.0, 0.0), 0.0, (1.0, 0.5),
    )
    # Rotated 90 deg: same footprint, still overlaps neighbour.
    assert mod.oriented_bbox_overlap_xy(
        (0.0, 0.0), 0.0, (2.0, 0.5),
        (0.0, 1.0), 90.0, (2.0, 0.5),
    )


def test_brake_schedule_ramp_s_default(mod):
    known = {"ep000_a"}
    ok = mod.parse_brake_schedule(
        {"ep000_a": {"t_brake_s": 1.2, "brake": 1.0}},
        known_episodes=known,
    )
    assert ok == {"ep000_a": {"t_brake_s": 1.2, "brake": 1.0, "ramp_s": 0.0}}
    with_ramp = mod.parse_brake_schedule(
        {"ep000_a": {"t_brake_s": 1.0, "brake": 0.5, "ramp_s": 0.4}},
        known_episodes=known,
    )
    assert with_ramp["ep000_a"]["ramp_s"] == pytest.approx(0.4)


def test_pi_speed_control_signs(mod):
    thr, brk, i = mod.pi_speed_control(5.0, 10.0, 0.0, 0.05, kp=1.0, ki=0.0)
    assert thr > 0.0 and brk == 0.0
    thr2, brk2, _ = mod.pi_speed_control(10.0, 5.0, 0.0, 0.05, kp=1.0, ki=0.0)
    assert brk2 > 0.0 and thr2 == 0.0

def test_pi_speed_control_integrates_measured_error(mod):
    v_tgt = 20.0 / 3.6
    v_meas = (20.0 - 1.04) / 3.6
    i = 0.0
    thr = 0.0
    for _ in range(40):
        thr, brk, i = mod.pi_speed_control(v_meas, v_tgt, i, 0.05, kp=1.0, ki=0.2)
    assert brk == 0.0
    assert thr > 0.2
    assert i > 0.0


def test_pi_zero_error_repreload_never_corrects(mod):
    v_tgt = 20.0 / 3.6
    i = mod._preload_pi_integral(v_tgt, 0.0, 0.2)
    for _ in range(100):
        i = mod._preload_pi_integral(v_tgt, 0.0, 0.2)
        thr, brk, i = mod.pi_speed_control(v_tgt, v_tgt, i, 0.05, kp=1.0, ki=0.2)
    assert abs(thr - mod._cruise_throttle_ff(v_tgt, 0.0)) < 1e-9


def test_capture_report_is_complete_rejects_partial(mod, tmp_path):
    import json
    plan = [{'episode': f'ep{i:03d}_x'} for i in range(5)]
    report = {'episodes': [{'name': 'ep000_x'}, {'name': 'ep001_x'}], 'n_episodes': 2}
    (tmp_path / 'capture_report.json').write_text(json.dumps(report), encoding='utf-8')
    assert mod.capture_report_is_complete(tmp_path, plan) is False
    report['episodes'] = [{'name': f'ep{i:03d}_x'} for i in range(5)]
    (tmp_path / 'capture_report.json').write_text(json.dumps(report), encoding='utf-8')
    assert mod.capture_report_is_complete(tmp_path, plan) is True
