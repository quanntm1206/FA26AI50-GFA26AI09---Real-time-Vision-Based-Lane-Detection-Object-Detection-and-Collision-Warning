"""GT validity gate reasons on synthetic episodes (no CARLA)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_GATE = _REPO / "scripts/risk/carla_validity_gate.py"
_FCW = _REPO / "scripts/risk/carla_fcw_capture.py"


def _load(path: Path, name: str):
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gate():
    return _load(_GATE, "carla_validity_gate")


@pytest.fixture(scope="module")
def fcw():
    return _load(_FCW, "carla_fcw_capture")


def _write_capture(tmp_path: Path, rows: list[dict], meta: dict) -> Path:
    cap = tmp_path / "cap"
    cap.mkdir()
    with (cap / "frames.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    report = {"episodes": [meta], "n_episodes": 1, "frames": len(rows)}
    with (cap / "capture_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f)
    return cap


def _base_vehicle_rows(ego_kmh=50.0, gap0=40.0, n=40, dt=0.1, ego_lat=0.0, lead_lat=0.0):
    rows = []
    ego_mps = ego_kmh / 3.6
    lead_mps = 0.0
    for i in range(n):
        t = i * dt
        gap = gap0 - (ego_mps - lead_mps) * t
        rows.append({
            "episode": "ep000_CCRs_ClearNoon_50kmh_tt_100pct",
            "t_s": t,
            "gt_speed_mps": ego_mps,
            "lead_speed_mps": lead_mps,
            "gt_gap_m": gap,
            "scenario": "CCRs",
            "ego_kmh_target": ego_kmh,
            "lead_blueprint": "vehicle.audi.tt",
            "ego_lateral_m": ego_lat,
            "lead_lateral_offset_m": lead_lat,
            "frame_id": f"f{i:04d}",
        })
    return rows


def test_valid_vehicle_episode(gate, tmp_path):
    rows = _base_vehicle_rows()
    meta = {
        "name": rows[0]["episode"],
        "scenario": "CCRs",
        "collision": True,
        "collision_other_actor": "vehicle.audi.tt",
        "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"],
        "scenario": "CCRs",
        "ego_kmh": 50.0,
        "overlap": 1.0,
        "ego_width_m": 2.0,
        "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {"warmup_s": 2.0, "ego_width_m": 2.0})
    assert ev["valid"] is True


def test_speed_outside_ncap(gate):
    rows = _base_vehicle_rows(ego_kmh=50.0)
    for row in rows:
        row["gt_speed_mps"] = 55.0 / 3.6  # +5 km/h
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRs",
        "collision": False, "collision_other_actor": None, "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRs", "ego_kmh": 50.0,
        "overlap": 1.0, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {})
    assert "speed_outside_ncap_tol" in ev["reasons"]


def test_ego_lateral_outside(gate):
    rows = _base_vehicle_rows(ego_lat=0.25)
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRs",
        "collision": False, "collision_other_actor": None, "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRs", "ego_kmh": 50.0,
        "overlap": 1.0, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {})
    assert "ego_lateral_outside_ncap_tol" in ev["reasons"]


def test_lead_lateral_error(gate):
    # overlap 0.5 on 2 m width -> expected offset 1.0; measured 1.5
    rows = _base_vehicle_rows(lead_lat=1.5)
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRs",
        "collision": False, "collision_other_actor": None, "overlap": 0.5,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRs", "ego_kmh": 50.0,
        "overlap": 0.5, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {"ego_width_m": 2.0})
    assert "lead_lateral_offset_error" in ev["reasons"]


def test_collision_non_target(gate):
    rows = _base_vehicle_rows(gap0=80.0)
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRs",
        "collision": True, "collision_other_actor": "static.building", "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRs", "ego_kmh": 50.0,
        "overlap": 1.0, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {})
    assert "collision_non_target_before_crash" in ev["reasons"]


def test_collision_other_actor_missing(gate):
    rows = _base_vehicle_rows()
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRs",
        "collision": True, "collision_other_actor": None, "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRs", "ego_kmh": 50.0,
        "overlap": 1.0, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {})
    assert "collision_other_actor_missing" in ev["reasons"]


def test_ccrb_headway_and_decel(gate):
    rows = _base_vehicle_rows(ego_kmh=50.0, gap0=12.0)
    for row in rows:
        row["lead_speed_mps"] = 50.0 / 3.6
        row["scenario"] = "CCRb"
        row["episode"] = "ep001_CCRb_ClearNoon_50kmh_tt_g12_a6_100pct"
    meta = {
        "name": rows[0]["episode"], "scenario": "CCRb",
        "collision": False, "collision_other_actor": None,
        "gap_at_brake_onset_m": 13.0,  # +1.0 > 0.5
        "lead_decel_mps2": 5.5,  # vs 6.0 ok
        "overlap": 1.0,
    }
    plan_ep = {
        "episode": rows[0]["episode"], "scenario": "CCRb", "ego_kmh": 50.0,
        "follow_gap_m": 12.0, "lead_decel_mps2": 6.0,
        "overlap": 1.0, "ego_width_m": 2.0, "lead_blueprint": "vehicle.audi.tt",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {})
    assert "ccrb_headway_error" in ev["reasons"]

    meta2 = dict(meta)
    meta2["gap_at_brake_onset_m"] = 12.1
    meta2["lead_decel_mps2"] = 5.5  # |5.5-6|=0.5 > 0.3
    ev2 = gate.evaluate_episode(rows[0]["episode"], rows, meta2, plan_ep, {})
    assert "ccrb_lead_decel_error" in ev2["reasons"]


def test_ped_reasons(gate):
    rows = []
    for i in range(30):
        rows.append({
            "episode": "ep002_PED_ClearNoon_30kmh_w0001_ip50",
            "t_s": float(i) * 0.1,
            "gt_speed_mps": 30.0 / 3.6,
            "lead_speed_mps": 0.0,
            "gt_gap_m": None,
            "scenario": "PED",
            "ego_kmh_target": 30.0,
            "lead_blueprint": "walker.pedestrian.0001",
            "ego_lateral_m": 0.0,
            "ped_bbox_contact": i >= 25,
            "frame_id": f"p{i:04d}",
        })
    meta = {
        "name": rows[0]["episode"],
        "scenario": "PED",
        "collision": True,
        "collision_other_actor": "walker.pedestrian.0001",
        "ped_start_lateral_m": 3.0,
        "ped_start_lateral_meas_m": 3.2,  # > 0.1
        "ped_impact_lateral_at_cross_m": 0.5,
        "first_bbox_contact_s": 2.5,
        "first_sensor_contact_s": None,
    }
    plan_ep = {
        "episode": rows[0]["episode"],
        "scenario": "PED",
        "ego_kmh": 30.0,
        "ped_start_lateral_m": 3.0,
        "impact_point": 0.5,
        "ego_width_m": 2.0,
        "ped_near_side_right": True,
        "lead_blueprint": "walker.pedestrian.0001",
    }
    ev = gate.evaluate_episode(rows[0]["episode"], rows, meta, plan_ep, {"warmup_s": 2.0})
    assert "ped_start_lateral_error" in ev["reasons"]
    assert "ped_no_sensor_contact" in ev["reasons"]
    # impact expected = 0.0 for ip 0.5; measured 0.5 > 0.3
    assert "ped_impact_lateral_error" in ev["reasons"]


def test_set_verdict(gate, tmp_path):
    # 1 invalid of 10 -> SET_OK; 2 invalid of 10 -> SET_TECH_FAIL
    cap = tmp_path / "set"
    cap.mkdir()
    episodes_meta = []
    with (cap / "frames.jsonl").open("w", encoding="utf-8") as f:
        for i in range(10):
            name = f"ep{i:03d}_CCRs_ClearNoon_50kmh_tt_100pct"
            ego_lat = 0.25 if i < 2 else 0.0
            for k in range(20):
                gap = 40.0 - (50.0 / 3.6) * k * 0.1
                f.write(json.dumps({
                    "episode": name,
                    "t_s": k * 0.1,
                    "gt_speed_mps": 50.0 / 3.6,
                    "lead_speed_mps": 0.0,
                    "gt_gap_m": gap,
                    "scenario": "CCRs",
                    "ego_kmh_target": 50.0,
                    "lead_blueprint": "vehicle.audi.tt",
                    "ego_lateral_m": ego_lat,
                    "lead_lateral_offset_m": 0.0,
                    "frame_id": f"{name}_{k}",
                }) + "\n")
            episodes_meta.append({
                "name": name, "scenario": "CCRs", "collision": False,
                "collision_other_actor": None, "overlap": 1.0,
            })
    with (cap / "capture_report.json").open("w", encoding="utf-8") as f:
        json.dump({"episodes": episodes_meta, "n_episodes": 10}, f)

    protocol = {
        "capture_version": 2,
        "ego_width_m": 2.0,
        "weathers": [{"name": "ClearNoon", "adverse": False}],
        "lead_blueprints": ["vehicle.audi.tt"],
        "moto_blueprints": ["vehicle.yamaha.yzf"],
        "walker_blueprints": ["walker.pedestrian.0001"],
        "scenarios": {
            "CCRs": {
                "ego_kmh": [50],
                "lead_kmh": 0,
                "initial_gap_m": 40,
                "overlaps": [1.0],
                "weathers": "ClearNoon",
            },
        },
    }
    # Without matching plan names, lead-lateral checks skip; ego lateral still fires.
    summary = gate.evaluate_capture(cap, protocol=None)
    assert summary["n_invalid"] == 2
    assert summary["verdict"] == "SET_TECH_FAIL"

    # Only one invalid -> SET_OK at 10%
    episodes_meta[1]["name"] = episodes_meta[1]["name"]  # keep
    # rebuild with 1 bad
    cap2 = tmp_path / "set2"
    cap2.mkdir()
    with (cap2 / "frames.jsonl").open("w", encoding="utf-8") as f:
        for i in range(10):
            name = f"ep{i:03d}_ok"
            ego_lat = 0.25 if i == 0 else 0.0
            for k in range(20):
                f.write(json.dumps({
                    "episode": name,
                    "t_s": k * 0.1,
                    "gt_speed_mps": 50.0 / 3.6,
                    "lead_speed_mps": 0.0,
                    "gt_gap_m": 40.0 - (50.0 / 3.6) * k * 0.1,
                    "scenario": "CCRs",
                    "ego_kmh_target": 50.0,
                    "lead_blueprint": "vehicle.audi.tt",
                    "ego_lateral_m": ego_lat,
                    "lead_lateral_offset_m": 0.0,
                    "frame_id": f"{name}_{k}",
                }) + "\n")
    metas = [{
        "name": f"ep{i:03d}_ok", "scenario": "CCRs", "collision": False,
        "collision_other_actor": None, "overlap": 1.0,
    } for i in range(10)]
    with (cap2 / "capture_report.json").open("w", encoding="utf-8") as f:
        json.dump({"episodes": metas, "n_episodes": 10}, f)
    summary2 = gate.evaluate_capture(cap2, protocol=None)
    assert summary2["invalid_fraction"] == pytest.approx(0.1)
    assert summary2["verdict"] == "SET_OK"


def test_resume_sidecar_helpers(fcw, tmp_path):
    path = tmp_path / "episode_meta.jsonl"
    meta = {
        "name": "ep000_x",
        "scenario": "CCRs",
        "collision": True,
        "collision_other_actor": "vehicle.audi.tt",
        "n_frames": 3,
    }
    fcw._append_episode_meta_sidecar(path, meta)
    loaded = fcw._load_episode_meta_sidecar(path)
    assert loaded["ep000_x"]["collision_other_actor"] == "vehicle.audi.tt"
    assert loaded["ep000_x"]["collision"] is True
