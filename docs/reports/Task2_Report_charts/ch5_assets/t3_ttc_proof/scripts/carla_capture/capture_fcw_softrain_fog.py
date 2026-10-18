# -*- coding: utf-8 -*-
"""Capture small SoftRain/Fog FCW pack (CCRs-style)."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import carla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_lib import capture_episode, connect, load_town04, spawn_ego_with_camera, write_camera_json  # noqa: E402

OUT = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_fcw_softrain_fog")

# 8 episodes: SoftRain/HardRain/Foggy x speeds
PLAN = [
    ("ep000_CCRs_SoftRainNoon_30kmh_mkz_2020", "SoftRainNoon", 30.0),
    ("ep001_CCRs_SoftRainNoon_50kmh_mkz_2020", "SoftRainNoon", 50.0),
    ("ep002_CCRs_SoftRainSunset_30kmh_mkz_2020", "SoftRainSunset", 30.0),
    ("ep003_CCRs_SoftRainSunset_50kmh_mkz_2020", "SoftRainSunset", 50.0),
    ("ep004_CCRs_HardRainNoon_30kmh_mkz_2020", "HardRainNoon", 30.0),
    ("ep005_CCRs_HardRainNoon_50kmh_mkz_2020", "HardRainNoon", 50.0),
    ("ep006_CCRs_FoggyNoon_30kmh_mkz_2020", "FoggyNoon", 30.0),
    ("ep007_CCRs_FoggyNoon_50kmh_mkz_2020", "FoggyNoon", 50.0),
]
N_FRAMES = 60  # 6 s @ 10 Hz


def make_setup(ego_kmh: float):
    def setup(world: carla.World):
        spawns = world.get_map().get_spawn_points()
        spawn = spawns[min(50, len(spawns) - 1)]
        ego, cam = spawn_ego_with_camera(world, spawn)
        bp_lib = world.get_blueprint_library()
        lead_bp = bp_lib.filter("vehicle.tesla.model3")
        if not lead_bp:
            lead_bp = bp_lib.filter("vehicle.*")
        yaw = math.radians(spawn.rotation.yaw)
        gap0 = 40.0
        lx = spawn.location.x + gap0 * math.cos(yaw)
        ly = spawn.location.y + gap0 * math.sin(yaw)
        lead_tf = carla.Transform(
            carla.Location(x=lx, y=ly, z=spawn.location.z + 0.5),
            carla.Rotation(yaw=spawn.rotation.yaw),
        )
        lead = world.try_spawn_actor(lead_bp[0], lead_tf)
        if lead is None:
            lead_tf.location.x += 2
            lead = world.spawn_actor(lead_bp[0], lead_tf)
        # lead brakes hard after a delay via state
        return {
            "ego": ego,
            "cam": cam,
            "lead": lead,
            "actors": [lead],
            "ego_kmh": ego_kmh,
            "target_mps": ego_kmh / 3.6,
            "lead_bp": lead_bp[0].id,
        }

    return setup


def make_step(ego_kmh: float, weather: str):
    def step(world, state, i, t_s):
        ego = state["ego"]
        lead = state["lead"]
        v = ego.get_velocity()
        speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        target = state["target_mps"]
        throttle = 0.6 if speed < target else 0.15
        ego.apply_control(carla.VehicleControl(throttle=throttle, brake=0.0))
        # lead decelerates after 2.0s
        if t_s >= 2.0:
            lead.apply_control(carla.VehicleControl(throttle=0.0, brake=0.8))
        else:
            lead.apply_control(carla.VehicleControl(throttle=0.3, brake=0.0))
        el = ego.get_transform().location
        ll = lead.get_transform().location
        gap = math.sqrt((el.x - ll.x) ** 2 + (el.y - ll.y) ** 2)
        lv = lead.get_velocity()
        lspeed = math.sqrt(lv.x * lv.x + lv.y * lv.y)
        phase = "approach" if t_s < 2.0 else "lead_brake"
        return {
            "gt_speed_mps": speed,
            "lead_speed_mps": lspeed,
            "gt_gap_m": gap,
            "lead_blueprint": state["lead_bp"],
            "scenario": "CCRs",
            "phase": phase,
            "ego_kmh_target": ego_kmh,
            "lead_kmh_target": ego_kmh * 0.9,
            "ped_lateral_m": None,
            "ego_braking": False,
            "weather_adverse": True,
        }

    return step


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    client = connect()
    world = load_town04(client)
    write_camera_json(OUT)
    all_rows = []
    ep_reports = []
    for ep, weather, kmh in PLAN:
        print("CAPTURING", ep, flush=True)
        rows = capture_episode(
            world,
            episode=ep,
            weather=weather,
            n_frames=N_FRAMES,
            out_root=OUT,
            setup_fn=make_setup(kmh),
            step_fn=make_step(kmh, weather),
            dt=0.1,
        )
        all_rows.extend(rows)
        n_jpg = len(list((OUT / "frames" / ep).glob("*.jpg")))
        ep_reports.append({"episode": ep, "weather": weather, "n_jpg": n_jpg, "n_rows": len(rows)})
        print("DONE", ep, "jpg", n_jpg, flush=True)

    jl = OUT / "frames.jsonl"
    with jl.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "schema": "capture-fcw-softrain-fog-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "carla": client.get_server_version(),
        "map": "Town04",
        "fidelity": "NEW SoftRain/Fog FCW pack; not roadline SoftRain mirrors",
        "n_episodes": len(PLAN),
        "episodes": ep_reports,
        "claim_status": "Deferred_until_met_eval",
    }
    (OUT / "capture_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "vehicle_bbox.json").write_text("{}", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
