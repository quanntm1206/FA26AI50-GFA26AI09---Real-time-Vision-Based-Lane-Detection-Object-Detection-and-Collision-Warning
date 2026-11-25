"""Amendment 65 imminent families: plan expansion + pure helpers (no CARLA).

New CARLA families in scripts/risk/carla_fcw_capture.py: CUTIN list expansion,
MOTO_CUTIN, REVEAL (cut-out), PED_OBS (CPNC-like), LBRAKE via CCRb/MOTOb.
"""
from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fcw_capture.py"
_CONFIGS = _REPO / "configs/risk"

HIGHWAY = _CONFIGS / "crash_imm_highway_v1.json"
PED_TOWNS = ("01", "02", "05")


def _load_fcw():
    spec = importlib.util.spec_from_file_location("carla_fcw_capture_imm_test", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_fcw()


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# Frozen copy of the pre-amendment-65 v2 plan builder (reference for "old plans unchanged").
# Helpers that did not change (_scenario_weathers, ped_v2_*, _fmt_num, ...) come from `mod`.
# --------------------------------------------------------------------------------------


def _legacy_append_vehicle_hazard_episodes_v2(
    mod, episodes, idx, scenario_name, cfg, weathers, leads, ego_width_m,
):
    ego_speeds = list(cfg["ego_kmh"])
    lead_kmh = float(cfg["lead_kmh"])
    cruise_s = cfg.get("cruise_s")
    overlaps = [float(x) for x in cfg.get("overlaps", [1.0])]
    is_brake_variant = "follow_gap_m" in cfg

    if is_brake_variant:
        gaps = list(cfg["follow_gap_m"])
        decels = [float(x) for x in cfg["lead_decel_mps2"]]
        for ego_kmh in ego_speeds:
            for gap in gaps:
                for decel in decels:
                    for overlap in overlaps:
                        for bp_id in leads:
                            for weather in weathers:
                                short = mod._blueprint_short(bp_id)
                                gap_s = mod._fmt_num(float(gap))
                                ep_name = (
                                    f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                                    f"{int(ego_kmh)}kmh_{short}_g{gap_s}_a{mod._fmt_num(decel)}"
                                    f"_{mod._fmt_overlap(overlap)}"
                                )
                                episodes.append({
                                    "episode": ep_name,
                                    "scenario": scenario_name,
                                    "weather": weather,
                                    "ego_kmh": float(ego_kmh),
                                    "lead_kmh": lead_kmh,
                                    "lead_blueprint": bp_id,
                                    "follow_gap_m": float(gap),
                                    "lead_decel_mps2": float(decel),
                                    "lead_brake": None,
                                    "cruise_s": float(cruise_s),
                                    "overlap": float(overlap),
                                    "ego_width_m": float(ego_width_m),
                                })
                                idx += 1
    else:
        initial_gap = float(cfg["initial_gap_m"])
        for ego_kmh in ego_speeds:
            for overlap in overlaps:
                for bp_id in leads:
                    for weather in weathers:
                        short = mod._blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}_{mod._fmt_overlap(overlap)}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": scenario_name,
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": lead_kmh,
                            "lead_blueprint": bp_id,
                            "initial_gap_m": initial_gap,
                            "lead_brake": None,
                            "lead_decel_mps2": None,
                            "cruise_s": None,
                            "overlap": float(overlap),
                            "ego_width_m": float(ego_width_m),
                        })
                        idx += 1
    return idx


def _legacy_build_fcw_plan_v2(mod, protocol: dict) -> list[dict]:
    scenarios = protocol["scenarios"]
    episodes: list[dict] = []
    idx = 0
    ego_width_m = float(protocol.get("ego_width_m", 2.1))
    ped_clearance_m = float(protocol.get("ped_start_clearance_m", 2.0))
    near_side_right = bool(protocol.get("ped_near_side_right", True))
    warmup_s = float(protocol.get("warmup_s", 2.0))

    for scenario_name, cfg in scenarios.items():
        weathers = mod._scenario_weathers(protocol, cfg["weathers"])

        if scenario_name == "PED":
            walkers = [str(x) for x in protocol["walker_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            ped_speed_kmh = float(cfg["ped_speed_kmh"])
            ped_cross_at_m = float(cfg["ped_cross_at_m"])
            impact_points = [float(x) for x in cfg.get("impact_points", [0.5])]
            width = float(cfg.get("ego_width_m", ego_width_m))
            if "ped_start_lateral_m" in cfg:
                start_lat = float(cfg["ped_start_lateral_m"])
            else:
                start_lat = mod.ped_v2_lateral_start_m(width, ped_clearance_m, near_side_right)
            for ego_kmh in ego_speeds:
                for impact_point in impact_points:
                    d_impact = mod.ped_v2_d_impact_m(
                        float(ego_kmh), ped_speed_kmh, start_lat, impact_point, width, near_side_right,
                    )
                    t_trigger = mod.ped_v2_trigger_time_s(
                        float(ego_kmh), ped_speed_kmh, ped_cross_at_m, start_lat,
                        impact_point, width, near_side_right,
                    )
                    ego_preroll_m = mod.ped_v2_ego_preroll_m(
                        float(ego_kmh), float(t_trigger), warmup_s,
                    )
                    ped_cross_eff = float(ped_cross_at_m) + float(ego_preroll_m)
                    if ego_preroll_m > 1e-12:
                        t_trigger = float(warmup_s) + 1.0 + 0.1
                    ip_pct = int(round(float(impact_point) * 100.0))
                    for bp_id in walkers:
                        for weather in weathers:
                            short = mod._blueprint_short(bp_id)
                            ep_name = (
                                f"ep{idx:03d}_PED_{weather['name']}_"
                                f"{int(ego_kmh)}kmh_{short}_ip{ip_pct}"
                            )
                            episodes.append({
                                "episode": ep_name,
                                "scenario": "PED",
                                "weather": weather,
                                "ego_kmh": float(ego_kmh),
                                "lead_kmh": 0.0,
                                "lead_blueprint": bp_id,
                                "ped_speed_kmh": ped_speed_kmh,
                                "ped_start_lateral_m": float(start_lat),
                                "ped_cross_at_m": float(ped_cross_eff),
                                "ego_preroll_m": float(ego_preroll_m),
                                "impact_point": float(impact_point),
                                "impact_offset_m": 0.0,
                                "d_impact_m": float(d_impact),
                                "t_trigger_s": float(t_trigger),
                                "trigger_dist_m": float(ego_kmh) / 3.6 * float(t_trigger),
                                "ego_width_m": width,
                                "ped_near_side_right": near_side_right,
                                "lead_brake": None,
                                "cruise_s": None,
                            })
                            idx += 1
            continue

        if scenario_name == "CUTIN_CLOSE":
            leads = [str(x) for x in protocol["lead_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            other_kmh_delta = float(cfg["other_kmh_delta"])
            other_ahead_m = float(cfg["other_ahead_m"])
            cut_gap_m = float(cfg["cut_gap_m"])
            other_brake = float(cfg["other_brake"])
            for ego_kmh in ego_speeds:
                for bp_id in leads:
                    for weather in weathers:
                        short = mod._blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_CUTIN_CLOSE_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}_c{mod._fmt_num(cut_gap_m)}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": "CUTIN_CLOSE",
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": float(ego_kmh) + other_kmh_delta,
                            "lead_blueprint": bp_id,
                            "other_kmh_delta": other_kmh_delta,
                            "other_ahead_m": other_ahead_m,
                            "cut_gap_m": cut_gap_m,
                            "other_brake": other_brake,
                            "lead_brake": None,
                            "cruise_s": None,
                        })
                        idx += 1
            continue

        if mod._is_moto_scenario(scenario_name):
            leads = [str(x) for x in protocol["moto_blueprints"]]
        else:
            leads = [str(x) for x in protocol["lead_blueprints"]]
        idx = _legacy_append_vehicle_hazard_episodes_v2(
            mod, episodes, idx, scenario_name, cfg, weathers, leads, ego_width_m,
        )
    return episodes


def _old_v2_config_paths() -> list[Path]:
    """Every pre-existing capture_version-2 protocol (everything except the new crash_imm_* (65) and crash_bl_* (69d))."""
    out = []
    for path in sorted(_CONFIGS.glob("*.json")):
        if path.name.startswith(("crash_imm_", "crash_bl_", "crash_hw_", "crash_nhtsa_")):
            continue
        try:
            proto = _load(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(proto, dict) and int(proto.get("capture_version", 1)) == 2 and "scenarios" in proto:
            out.append(path)
    return out


# --------------------------------------------------------------------------------------
# Old configs: plans unchanged
# --------------------------------------------------------------------------------------


def test_old_v2_plans_equal_frozen_legacy_builder(mod):
    paths = _old_v2_config_paths()
    names = {p.name for p in paths}
    assert "crash_v21_test_highway.json" in names
    assert "crash_v21_test_ped_town01.json" in names
    for path in paths:
        proto = _load(path)
        new = mod.build_fcw_plan(proto)
        old = _legacy_build_fcw_plan_v2(mod, proto)
        assert new == old, path.name
        # dry-run prints json.dumps(plan, indent=1): byte-identical text
        assert json.dumps(new, indent=1, ensure_ascii=False) == json.dumps(
            old, indent=1, ensure_ascii=False
        ), path.name


def test_old_cutin_scalar_names_and_keys_unchanged(mod):
    proto = _load(_CONFIGS / "crash_v21_test_highway.json")
    plan = mod.build_fcw_plan(proto)
    cutin = [ep for ep in plan if ep["scenario"] == "CUTIN_CLOSE"]
    assert cutin
    for ep in cutin:
        assert ep["episode"].endswith("_c12")
        assert list(ep) == [
            "episode", "scenario", "weather", "ego_kmh", "lead_kmh", "lead_blueprint",
            "other_kmh_delta", "other_ahead_m", "cut_gap_m", "other_brake", "lead_brake",
            "cruise_s",
        ]


# --------------------------------------------------------------------------------------
# New highway config
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def highway_plan(mod):
    return mod.build_fcw_plan(_load(HIGHWAY))


def test_highway_config_header():
    proto = _load(HIGHWAY)
    assert proto["schema"] == "quan-carla-crash-protocol-v2.1"
    assert proto["role"] == "amendment 65 imminent (capture once)"
    assert proto["carla"]["seed"] == 6501
    assert proto["carla"]["map"] == "Town13"
    assert [w["name"] for w in proto["weathers"]] == ["ClearNoon", "WetCloudyNoon"]
    assert all(w["adverse"] is False for w in proto["weathers"])
    assert proto["lead_blueprints"] == ["vehicle.dodge.charger_2020"]
    old = _load(_CONFIGS / "crash_v21_test_highway.json")
    assert proto["start_segments"] == old["start_segments"]
    assert proto["camera"] == old["camera"]
    assert proto["speed_pi"] == old["speed_pi"]
    assert proto["moto_blueprints"] == old["moto_blueprints"]


def test_highway_plan_counts(mod, highway_plan):
    proto = _load(HIGHWAY)
    n_moto = len(proto["moto_blueprints"])
    counts = Counter(ep["scenario"] for ep in highway_plan)
    assert counts["CCRb"] == 2 * 3 * 2 * 1 * 1 * 2 == 24
    assert counts["MOTOb"] == 24 * n_moto
    assert counts["CUTIN_CLOSE"] == 2 * 2 * 3 * 2 == 24
    assert counts["MOTO_CUTIN"] == 24 * n_moto
    assert counts["REVEAL"] == 2 * 3 * 2 == 12
    assert set(counts) == {"CCRb", "MOTOb", "CUTIN_CLOSE", "MOTO_CUTIN", "REVEAL"}


def test_highway_plan_names_unique_and_deterministic(mod, highway_plan):
    names = [ep["episode"] for ep in highway_plan]
    assert len(names) == len(set(names))
    again = mod.build_fcw_plan(_load(HIGHWAY))
    assert json.dumps(again, sort_keys=True) == json.dumps(highway_plan, sort_keys=True)
    assert again == highway_plan


def test_ccrb_lead_follows_ego(highway_plan):
    for ep in highway_plan:
        if ep["scenario"] in ("CCRb", "MOTOb"):
            assert ep["lead_kmh"] == ep["ego_kmh"]
            assert ep["follow_gap_m"] in (8.0, 12.0, 20.0)
            assert ep["lead_decel_mps2"] in (6.0, 8.0)
            assert ep["cruise_s"] == 6.0
            assert ep["overlap"] == 1.0
    ccrb = [ep for ep in highway_plan if ep["scenario"] == "CCRb"]
    assert {ep["ego_kmh"] for ep in ccrb} == {50.0, 70.0}
    assert {ep["lead_blueprint"] for ep in ccrb} == {"vehicle.dodge.charger_2020"}
    motob = [ep for ep in highway_plan if ep["scenario"] == "MOTOb"]
    assert {ep["lead_blueprint"] for ep in motob} == {
        "vehicle.vespa.zx125", "vehicle.kawasaki.ninja",
    }


def test_follow_ego_key_is_optional(mod):
    proto = {
        "capture_version": 2,
        "weathers": [{"name": "ClearNoon", "adverse": False}],
        "lead_blueprints": ["vehicle.audi.tt"],
        "moto_blueprints": [],
        "scenarios": {
            "CCRb": {
                "ego_kmh": [50, 70], "lead_kmh": 30, "follow_gap_m": [8],
                "lead_decel_mps2": [6], "cruise_s": 6.0, "weathers": "ClearNoon",
            },
        },
    }
    assert [ep["lead_kmh"] for ep in _build(proto)] == [30.0, 30.0]
    proto["scenarios"]["CCRb"].pop("lead_kmh")
    proto["scenarios"]["CCRb"]["lead_kmh_follow_ego"] = True
    assert [ep["lead_kmh"] for ep in _build(proto)] == [50.0, 70.0]


def _build(proto):
    return _load_fcw().build_fcw_plan(proto)


def test_cutin_list_expansion_and_names(highway_plan):
    for scen, bps in (
        ("CUTIN_CLOSE", {"vehicle.dodge.charger_2020"}),
        ("MOTO_CUTIN", {"vehicle.vespa.zx125", "vehicle.kawasaki.ninja"}),
    ):
        eps = [ep for ep in highway_plan if ep["scenario"] == scen]
        assert {ep["lead_blueprint"] for ep in eps} == bps
        assert {(ep["other_kmh_delta"], ep["cut_gap_m"]) for ep in eps} == {
            (d, g) for d in (-10.0, -20.0) for g in (6.0, 10.0, 14.0)
        }
        for ep in eps:
            assert ep["other_ahead_m"] == 20.0
            assert ep["other_brake"] == 0.8
            assert ep["lead_kmh"] == ep["ego_kmh"] + ep["other_kmh_delta"]
            assert ep["lead_kmh"] > 0.0
            suffix = f"_c{int(ep['cut_gap_m'])}_d{int(ep['other_kmh_delta'])}"
            assert ep["episode"].endswith(suffix), ep["episode"]
            assert f"_{scen}_" in ep["episode"]


def test_reveal_plan_fields(mod, highway_plan):
    eps = [ep for ep in highway_plan if ep["scenario"] == "REVEAL"]
    assert len(eps) == 12
    for ep in eps:
        assert ep["episode"].startswith("ep")
        assert "_REVEAL_" in ep["episode"]
        assert ep["episode"].endswith(f"_r{mod._fmt_num(ep['reveal_ttc_s'])}")
        assert f"_{int(ep['ego_kmh'])}kmh_charger_2020_" in ep["episode"]
        assert ep["lead_blueprint"] == "vehicle.dodge.charger_2020"  # hazard = stationary car
        assert ep["cutout_blueprint"] == "vehicle.dodge.charger_2020"
        assert ep["lead_gap_m"] == 15.0
        assert ep["lead_kmh"] == ep["ego_kmh"]  # cut-out lead cruises at ego speed
        v = ep["ego_kmh"] / 3.6
        assert ep["stationary_gap_m"] == pytest.approx(
            v * (ep["t_reveal_planned_s"] + ep["reveal_ttc_s"])
        )
        assert ep["t_collision_planned_s"] == pytest.approx(
            ep["t_reveal_planned_s"] + ep["reveal_ttc_s"]
        )
    assert {ep["reveal_ttc_s"] for ep in eps} == {1.5, 2.5, 3.5}
    assert {ep["ego_kmh"] for ep in eps} == {50.0, 70.0}
    # the stationary car must fit on the shortest start segment (260 m probe length)
    assert max(ep["stationary_gap_m"] for ep in eps) < 260.0


def test_reveal_default_stationary_blueprints_is_lead_blueprints(mod):
    proto = _load(HIGHWAY)
    proto["lead_blueprints"] = ["vehicle.dodge.charger_2020", "vehicle.citroen.c3"]
    eps = [ep for ep in mod.build_fcw_plan(proto) if ep["scenario"] == "REVEAL"]
    assert {ep["lead_blueprint"] for ep in eps} == set(proto["lead_blueprints"])
    proto["scenarios"]["REVEAL"]["stationary_blueprints"] = ["vehicle.audi.tt"]
    eps = [ep for ep in mod.build_fcw_plan(proto) if ep["scenario"] == "REVEAL"]
    assert {ep["lead_blueprint"] for ep in eps} == {"vehicle.audi.tt"}


# --------------------------------------------------------------------------------------
# REVEAL kinematics (pure)
# --------------------------------------------------------------------------------------


def test_reveal_geometry_50kmh_ttc_2p5(mod):
    v = 50.0 / 3.6
    geo = mod.reveal_geometry(v, 15.0, 2.5, 2.0)
    need_lat = 0.5 * 2.1 + 0.3 + 0.5 * 2.0
    frac = need_lat / 3.5
    t_in_lc = 2.0 * math.acos(1.0 - 2.0 * frac) / math.pi
    assert geo["lc_duration_s"] == 2.0
    assert geo["clear_fraction"] == pytest.approx(frac)
    assert geo["t_clear_in_lc_s"] == pytest.approx(t_in_lc)
    assert 0.0 < t_in_lc < 2.0
    # t_reveal = lane-change start + time to clear the ego path; ego then needs ttc more
    assert geo["t_reveal_planned_s"] == pytest.approx(geo["lc_start_s"] + t_in_lc)
    assert geo["t_collision_planned_s"] == pytest.approx(geo["t_reveal_planned_s"] + 2.5)
    # D: ego front bumper -> stationary rear bumper at t = 0
    assert geo["stationary_gap_m"] == pytest.approx(v * (geo["t_reveal_planned_s"] + 2.5))
    assert geo["reveal_dist_m"] == pytest.approx(v * 2.5)
    # distance left at t_reveal equals reveal_ttc * v_ego
    assert geo["stationary_gap_m"] - v * geo["t_reveal_planned_s"] == pytest.approx(v * 2.5)
    # default start: warm-up (2.0 s) + 2.0 s
    assert geo["lc_start_s"] == pytest.approx(4.0)
    assert geo["stationary_gap_m"] > 15.0 + 5.0


def test_reveal_geometry_clearance_at_reveal_time(mod):
    v = 70.0 / 3.6
    geo = mod.reveal_geometry(v, 15.0, 1.5, 2.0, lc_start_s=3.5)
    assert geo["lc_start_s"] == 3.5
    lane_w, ego_w, lead_w, margin = 3.5, 2.1, 2.0, 0.3
    lat_at = lambda t: lane_w * mod.lane_change_fraction(t - geo["lc_start_s"], 2.0)  # noqa: E731
    thr = 0.5 * ego_w + margin + 0.5 * lead_w
    assert lat_at(geo["t_reveal_planned_s"]) == pytest.approx(thr)
    assert lat_at(geo["t_reveal_planned_s"] - 0.05) < thr
    assert lat_at(geo["t_reveal_planned_s"] + 0.05) > thr


def test_reveal_geometry_scales_with_ttc_and_speed(mod):
    v50, v70 = 50.0 / 3.6, 70.0 / 3.6
    d = {
        (v, ttc): mod.reveal_geometry(v, 15.0, ttc, 2.0)["stationary_gap_m"]
        for v in (v50, v70) for ttc in (1.5, 2.5, 3.5)
    }
    assert d[(v50, 1.5)] < d[(v50, 2.5)] < d[(v50, 3.5)]
    assert d[(v50, 2.5)] < d[(v70, 2.5)]
    # t_reveal itself does not depend on ttc or speed
    t = {
        mod.reveal_geometry(v, 15.0, ttc, 2.0)["t_reveal_planned_s"]
        for v in (v50, v70) for ttc in (1.5, 2.5, 3.5)
    }
    assert len(t) == 1


def test_reveal_geometry_validation(mod):
    with pytest.raises(ValueError):
        mod.reveal_geometry(0.0, 15.0, 2.5)
    with pytest.raises(ValueError):
        mod.reveal_geometry(10.0, 15.0, 0.0)
    with pytest.raises(ValueError):
        mod.reveal_geometry(10.0, 15.0, 2.5, 0.0)
    with pytest.raises(ValueError):  # lane too narrow for the clearance
        mod.reveal_geometry(10.0, 15.0, 2.5, lane_width_m=2.0)
    with pytest.raises(ValueError):  # stationary car would stand before / inside the lead
        mod.reveal_geometry(1.0, 15.0, 1.0)


def test_lane_change_fraction(mod):
    f = mod.lane_change_fraction
    assert f(-1.0, 2.0) == 0.0
    assert f(0.0, 2.0) == 0.0
    assert f(2.0, 2.0) == 1.0
    assert f(5.0, 2.0) == 1.0
    assert f(1.0, 2.0) == pytest.approx(0.5)
    vals = [f(0.1 * i, 2.0) for i in range(0, 21)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    # zero lateral velocity at both ends (smooth)
    assert f(0.01, 2.0) < 1e-3
    assert 1.0 - f(1.99, 2.0) < 1e-3
    assert mod.lane_change_clear_time_s(0.5, 2.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# PED_OBS
# --------------------------------------------------------------------------------------


def test_ped_obs_start_pose(mod):
    pose = mod.ped_obs_start_pose(
        90.0, parked_ext_x_m=2.2, parked_half_width_m=0.9, front_gap_m=0.5,
        lane_width_m=3.5, ego_width_m=2.1,
    )
    # walker on the crossing line, 0.5 m ahead of the parked front bumper
    assert pose["ped_x_m"] == 90.0
    assert pose["parked_front_x_m"] == pytest.approx(89.5)
    assert pose["ped_x_m"] - pose["parked_front_x_m"] == pytest.approx(0.5)
    assert pose["parked_center_x_m"] == pytest.approx(89.5 - 2.2)
    # parked car at the right kerb: inner edge = lane edge, outside the ego path
    assert pose["parked_inner_edge_lateral_m"] == pytest.approx(1.75)
    assert pose["parked_inner_edge_lateral_m"] >= 0.5 * 2.1 + 0.3
    assert pose["parked_outside_ego_path"] is True
    assert pose["parked_center_lateral_m"] == pytest.approx(1.75 + 0.9)
    # walker lateral = kerb side, inside the parked car's lateral silhouette -> hidden
    assert pose["ped_start_lateral_m"] == pytest.approx(pose["parked_center_lateral_m"])
    lo = pose["parked_center_lateral_m"] - 0.9
    hi = pose["parked_center_lateral_m"] + 0.9
    assert lo <= pose["ped_start_lateral_m"] <= hi
    assert pose["ped_start_lateral_m"] > 0.5 * 3.5  # beyond the lane edge
    assert pose["walker_hidden"] is True


def test_ped_obs_start_pose_left_side(mod):
    pose = mod.ped_obs_start_pose(60.0, near_side_right=False)
    assert pose["ped_start_lateral_m"] < 0.0
    assert pose["parked_inner_edge_lateral_m"] == pytest.approx(-1.75)
    assert pose["walker_hidden"] is True


def test_is_ped_scenario(mod):
    assert mod._is_ped_scenario("PED")
    assert mod._is_ped_scenario("PED_OBS")
    for other in ("CCRs", "CCRb", "CUTIN_CLOSE", "MOTO_CUTIN", "REVEAL", "MOTO", "", None):
        assert not mod._is_ped_scenario(other)
    plan = [
        {"scenario": "PED_OBS", "ped_cross_at_m": 90.0},
        {"scenario": "PED", "ped_cross_at_m": 60.0},
        {"scenario": "REVEAL"},
    ]
    assert mod._ped_plan_straight_need_m(plan, margin_m=5.0) == 95.0


@pytest.mark.parametrize("town", PED_TOWNS)
def test_ped_imm_config_plans(mod, town):
    path = _CONFIGS / f"crash_imm_ped_town{town}_v1.json"
    proto = _load(path)
    old = _load(_CONFIGS / f"crash_v21_test_ped_town{town}.json")
    assert proto["schema"] == "quan-carla-crash-protocol-v2.1"
    assert proto["role"] == "amendment 65 imminent (capture once)"
    assert proto["carla"]["seed"] == {"01": 6511, "02": 6512, "05": 6515}[town]
    assert proto["carla"]["map"] == old["carla"]["map"]
    assert proto["weathers"] == old["weathers"]
    assert proto["scenarios"]["PED"] == old["scenarios"]["PED"]
    obs_cfg = proto["scenarios"]["PED_OBS"]
    assert obs_cfg["ego_kmh"] == [30, 40, 50]
    assert obs_cfg["ped_speed_kmh"] == 8
    assert obs_cfg["impact_points"] == [0.5]
    assert obs_cfg["parked_blueprint"] == "vehicle.citroen.c3"
    assert obs_cfg["ped_cross_at_m"] == 90

    plan = mod.build_fcw_plan(proto)
    names = [ep["episode"] for ep in plan]
    assert len(names) == len(set(names))
    old_plan = mod.build_fcw_plan(old)
    ped = [ep for ep in plan if ep["scenario"] == "PED"]
    obs = [ep for ep in plan if ep["scenario"] == "PED_OBS"]
    assert ped == old_plan  # PED unchanged (same names, same values)
    n_walkers = len(proto["walker_blueprints"])
    assert len(obs) == 3 * 1 * n_walkers * 2
    assert plan[: len(ped)] == ped  # PED first, so its episode numbers are unchanged
    for ep in obs:
        assert "_PED_OBS_" in ep["episode"]
        assert ep["episode"].endswith("_ip50")
        assert ep["ped_speed_kmh"] == 8.0
        assert ep["parked_blueprint"] == "vehicle.citroen.c3"
        assert ep["lead_blueprint"].startswith("walker.pedestrian.")
        assert ep["ped_near_side_right"] is True
        # walker starts at the parked car's centre lateral (hidden behind the front)
        assert ep["ped_start_lateral_m"] == pytest.approx(1.75 + 0.9)
        assert ep["parked_center_lateral_m"] == pytest.approx(ep["ped_start_lateral_m"])
        assert ep["parked_inner_edge_lateral_m"] == pytest.approx(1.75)
        assert ep["parked_front_gap_m"] == 0.5
        # trigger timing reuses ped_v2_trigger_time_s with the new start lateral
        exp_t = mod.ped_v2_trigger_time_s(
            ep["ego_kmh"], 8.0, 90.0, ep["ped_start_lateral_m"], 0.5, 2.1, True,
        )
        exp_pre = mod.ped_v2_ego_preroll_m(ep["ego_kmh"], exp_t, 2.0)
        assert ep["ego_preroll_m"] == pytest.approx(exp_pre)
        if exp_pre <= 1e-12:
            assert ep["t_trigger_s"] == pytest.approx(exp_t)
            assert ep["ped_cross_at_m"] == pytest.approx(90.0)
        assert ep["t_trigger_s"] >= 2.0 + 1.0 - 1e-9
        assert ep["d_impact_m"] == pytest.approx(mod.ped_v2_d_impact_m(
            ep["ego_kmh"], 8.0, ep["ped_start_lateral_m"], 0.5, 2.1, True,
        ))
    assert {ep["ego_kmh"] for ep in obs} == {30.0, 40.0, 50.0}


# --------------------------------------------------------------------------------------
# CUTIN trigger / pre-roll (pure)
# --------------------------------------------------------------------------------------


def test_cutin_trigger_direction(mod):
    # faster other vehicle (legacy): opens up to the cut gap
    assert not mod.cutin_trigger_met(5.0, 12.0, 10.0)
    assert mod.cutin_trigger_met(12.0, 12.0, 10.0)
    assert mod.cutin_trigger_met(13.0, 12.0, 10.0)
    # slower other vehicle: closes to the cut gap
    assert not mod.cutin_trigger_met(15.0, 10.0, -10.0)
    assert mod.cutin_trigger_met(10.0, 10.0, -10.0)
    assert mod.cutin_trigger_met(8.0, 10.0, -20.0)


def test_cutin_preroll(mod):
    t_min = 2.0 + 1.0 + 0.1
    # faster other vehicle: never pre-rolled
    assert mod.cutin_preroll_m(5.0, 12.0, 10.0, t_min) == 0.0
    # slower: trigger time with the pre-roll is exactly t_min when a pre-roll is needed
    for delta in (-10.0, -20.0):
        for cut_gap in (6.0, 10.0, 14.0):
            g0 = 15.0
            pre = mod.cutin_preroll_m(g0, cut_gap, delta, t_min)
            assert pre >= 0.0
            closing = -delta / 3.6
            t_trig = (g0 + pre - cut_gap) / closing
            assert t_trig >= t_min - 1e-9
            if pre > 0.0:
                assert t_trig == pytest.approx(t_min)
    # already <= cut gap at start -> large pre-roll, trigger still at t_min
    pre = mod.cutin_preroll_m(5.0, 10.0, -10.0, t_min)
    assert pre > 0.0
    assert (5.0 + pre - 10.0) / (10.0 / 3.6) == pytest.approx(t_min)
    # enough gap already: no pre-roll
    assert mod.cutin_preroll_m(60.0, 6.0, -10.0, t_min) == 0.0


def test_hazard_cam_xyz_identity_pose():
    import math
    from carla_fcw_capture import hazard_cam_xyz
    eye = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    # point on the camera axis height, 10.8 m ahead of the ego origin, 2 m to the right (CARLA +y)
    x, y_left, z = hazard_cam_xyz(eye, (10.8, 2.0, 1.5), (0.8, 0.0, 1.5), 0.0)
    assert abs(x - 10.0) < 1e-9 and abs(y_left + 2.0) < 1e-9 and abs(z) < 1e-9
    # pitched 3 deg down: a point straight ahead on the mount height appears above the optical axis
    x, _, z = hazard_cam_xyz(eye, (10.8, 0.0, 1.5), (0.8, 0.0, 1.5), -3.0)
    assert abs(x - 10.0 * math.cos(math.radians(3))) < 1e-9 and z > 0
