"""Write the dev/test scenario protocols for crash_closed_loop_v1 (run once, then commit-lock)."""
import json, sys
from pathlib import Path
C = Path(r"E:\wt_cursor_safegap\configs\risk")
sys.path.insert(0, r"E:\wt_cursor_safegap\scripts\risk")
import carla_fcw_capture as f  # noqa: E402

v2 = json.loads((C / "carla_fcw_protocol_v2.json").read_text(encoding="utf-8"))
base = {k: v2[k] for k in ("camera", "ego_blueprint")}
HW = {
    "CCRs": {"ego_kmh": [30, 40, 50, 60], "lead_kmh": 0, "initial_gap_m": 120, "weathers": "ClearNoon"},
    "CCRm": {"ego_kmh": [50, 70], "lead_kmh": 20, "initial_gap_m": 60, "weathers": "ClearNoon"},
    "CCRb": {"ego_kmh": [50], "lead_kmh": 50, "follow_gap_m": [12, 40], "lead_brake": [0.8], "cruise_s": 10.0, "weathers": "ClearNoon"},
    "MOTO": {"ego_kmh": [30, 40, 50, 60], "lead_kmh": 0, "initial_gap_m": 100, "weathers": "ClearNoon"},
    "MOTOm": {"ego_kmh": [50, 60], "lead_kmh": 20, "initial_gap_m": 60, "weathers": "ClearNoon"},
    "MOTOb": {"ego_kmh": [50], "lead_kmh": 50, "follow_gap_m": [15], "lead_brake": [0.8], "cruise_s": 10.0, "weathers": "ClearNoon"},
    "CUTIN_CLOSE": {"ego_kmh": [50, 70], "other_kmh_delta": 10, "other_ahead_m": 5, "cut_gap_m": 12, "other_brake": 0.8, "weathers": "ClearNoon"},
}
PED = {"PED": {"ego_kmh": [20, 30, 40, 50], "ped_speed_kmh": 5, "ped_start_lateral_m": 4.0, "ped_cross_at_m": 60, "impact_offset_m": 0,
               "weathers": "both"}}
W_HW = [{"name": "ClearNoon", "adverse": False}]
W_PED = [{"name": "ClearNoon", "adverse": False}, {"name": "ClearNight", "adverse": True}]
sets = {
    "crash_dev_highway_v1": dict(base, carla={"version": "0.9.16", "map": "Town04", "fixed_delta_seconds": 0.05, "record_every_ticks": 2, "seed": 4116},
                                 route_skip_first=4, apply_route_skip=True, spawn_take=8, weathers=W_HW, scenarios=HW,
                                 lead_blueprints=["vehicle.toyota.prius", "vehicle.nissan.micra"], moto_blueprints=["vehicle.yamaha.yzf", "vehicle.harley-davidson.low_rider"],
                                 walker_blueprints=["walker.pedestrian.0001"]),
    "crash_test_highway_v1": dict(base, carla={"version": "0.9.16", "map": "Town04", "fixed_delta_seconds": 0.05, "record_every_ticks": 2, "seed": 4216},
                                  route_skip_first=12, apply_route_skip=True, spawn_take=4, weathers=W_HW, scenarios=HW,
                                  lead_blueprints=["vehicle.dodge.charger_2020", "vehicle.citroen.c3"], moto_blueprints=["vehicle.vespa.zx125", "vehicle.kawasaki.ninja"],
                                  walker_blueprints=["walker.pedestrian.0010"]),
    "crash_dev_ped_v1": dict(base, carla={"version": "0.9.16", "map": "Town05", "fixed_delta_seconds": 0.05, "record_every_ticks": 2, "seed": 4116},
                             route_skip_first=0, apply_route_skip=True, spawn_take=8, probe_chain_m=150, probe_ahead_m=[0, 75, 150], weathers=W_PED, scenarios=PED,
                             lead_blueprints=["vehicle.toyota.prius"], moto_blueprints=["vehicle.yamaha.yzf"], walker_blueprints=["walker.pedestrian.0001", "walker.pedestrian.0002"]),
    "crash_test_ped_v1": dict(base, carla={"version": "0.9.16", "map": "Town05", "fixed_delta_seconds": 0.05, "record_every_ticks": 2, "seed": 4216},
                              route_skip_first=10, apply_route_skip=True, spawn_take=8, probe_chain_m=150, probe_ahead_m=[0, 75, 150], weathers=W_PED, scenarios=PED,
                              lead_blueprints=["vehicle.dodge.charger_2020"], moto_blueprints=["vehicle.vespa.zx125"], walker_blueprints=["walker.pedestrian.0010", "walker.pedestrian.0011"]),
}
for name, p in sets.items():
    p.update({"schema": "quan-carla-crash-protocol-v1", "status": "locked", "date": "2026-10-17", "parent_protocol": "crash_closed_loop_protocol_v1.json",
              "role": "dev" if "dev" in name else "test (scored once)", "note": "research in simulation; not a safety validation"})
    (C / f"{name}.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
    eps = f.build_fcw_plan(p); print(name, len(eps), sorted({e["scenario"] for e in eps}))

fa1 = json.loads((C / "carla_fa_protocol_v1.json").read_text(encoding="utf-8"))
for k in [k for k in fa1 if k.startswith("amendment")]:
    fa1.pop(k)
fa1.update({"schema": "quan-carla-fa-protocol-v2", "status": "locked", "date": "2026-10-17", "route_skip_first": 16,
            "purpose": "Held-out FALSE-ALARM test for crash_closed_loop_v1 (Town04 spawns #17-20, new actors and seed); false = urgent onset with GT TTC >= 4 s or no in-path object or not closing",
            "other_blueprints": ["vehicle.seat.leon", "vehicle.mercedes.coupe_2020", "vehicle.ford.mustang", "vehicle.bmw.grandtourer"]})
fa1["carla"] = dict(fa1["carla"], seed=4316, map="Town04")
(C / "crash_fa_test_v2.json").write_text(json.dumps(fa1, indent=2), encoding="utf-8")
print("fa v2 written")
