# -*- coding: utf-8 -*-
"""Capture ped fail eps ep006/014/015 RGB into pass2 frames/ tree."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import carla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_lib import (  # noqa: E402
    CAMERA,
    capture_episode,
    connect,
    load_town04,
    write_camera_json,
)

PED_ROOT = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0"
)
PARAMS = json.loads((HERE / "ped_fail_ep_params.json").read_text(encoding="utf-8"))


def pick_spawn(world: carla.World) -> carla.Transform:
    spawns = world.get_map().get_spawn_points()
    # Prefer a straight-ish road spawn near index mid for Town04
    return spawns[min(80, len(spawns) - 1)]


def make_setup(ego_kmh: float, walker_bp: str, ped_lateral_m: float):
    def setup(world: carla.World):
        spawn = pick_spawn(world)
        from capture_lib import spawn_ego_with_camera

        ego, cam = spawn_ego_with_camera(world, spawn)
        # set cruise via target velocity control each tick
        bp_lib = world.get_blueprint_library()
        try:
            wbp = bp_lib.find(walker_bp)
        except Exception:
            wbp = bp_lib.filter("walker.pedestrian.*")[0]
        # place walker ahead and lateral
        ahead = 35.0
        yaw = math.radians(spawn.rotation.yaw)
        wx = spawn.location.x + ahead * math.cos(yaw) - ped_lateral_m * math.sin(yaw)
        wy = spawn.location.y + ahead * math.sin(yaw) + ped_lateral_m * math.cos(yaw)
        wz = spawn.location.z
        walker_tf = carla.Transform(
            carla.Location(x=wx, y=wy, z=wz + 1.0),
            carla.Rotation(yaw=spawn.rotation.yaw + 90.0),
        )
        walker = world.try_spawn_actor(wbp, walker_tf)
        if walker is None:
            walker_tf.location.z += 1.0
            walker = world.spawn_actor(wbp, walker_tf)
        # cross toward road
        ctrl = carla.WalkerControl()
        ctrl.speed = 1.4
        ctrl.direction = carla.Vector3D(
            x=math.cos(math.radians(spawn.rotation.yaw + 180)),
            y=math.sin(math.radians(spawn.rotation.yaw + 180)),
            z=0.0,
        )
        walker.apply_control(ctrl)
        return {
            "ego": ego,
            "cam": cam,
            "walker": walker,
            "actors": [walker],
            "ego_kmh": ego_kmh,
            "walker_bp": walker_bp if isinstance(walker_bp, str) else wbp.id,
            "ped_lateral_m": ped_lateral_m,
            "target_mps": ego_kmh / 3.6,
        }

    return setup


def make_step(ego_kmh: float, walker_bp: str, ped_lateral_m: float):
    def step(world, state, i, t_s):
        ego = state["ego"]
        walker = state["walker"]
        # simple speed control
        v = ego.get_velocity()
        speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        target = state["target_mps"]
        throttle = 0.55 if speed < target else 0.2
        brake = 0.0 if speed < target * 1.05 else 0.3
        ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake))
        # keep walker walking
        try:
            ctrl = carla.WalkerControl()
            ctrl.speed = 1.4
            yaw = math.radians(ego.get_transform().rotation.yaw + 180)
            ctrl.direction = carla.Vector3D(x=math.cos(yaw), y=math.sin(yaw), z=0.0)
            walker.apply_control(ctrl)
        except Exception:
            pass
        el = ego.get_transform().location
        wl = walker.get_transform().location
        gap = math.sqrt((el.x - wl.x) ** 2 + (el.y - wl.y) ** 2)
        wv = walker.get_velocity()
        wspeed = math.sqrt(wv.x * wv.x + wv.y * wv.y)
        phase = "approach"
        if gap < 8.0:
            phase = "cross"
        if gap < 2.5:
            phase = "near"
        return {
            "gt_speed_mps": speed,
            "lead_speed_mps": wspeed,
            "gt_gap_m": gap,
            "lead_blueprint": state["walker_bp"],
            "scenario": "PED",
            "phase": phase,
            "ego_kmh_target": ego_kmh,
            "lead_kmh_target": 0.0,
            "ped_lateral_m": ped_lateral_m,
            "ego_braking": brake > 0.0,
            "weather_adverse": False,
        }

    return step


def main():
    client = connect()
    world = load_town04(client)
    write_camera_json(PED_ROOT)
    all_rows = []
    reports = []
    for ep, p in PARAMS.items():
        print("CAPTURING", ep, flush=True)
        n = int(p["n"])
        setup = make_setup(p["ego_kmh_target"], p["lead_blueprint"], float(p["ped_lateral_m"]))
        step = make_step(p["ego_kmh_target"], p["lead_blueprint"], float(p["ped_lateral_m"]))
        rows = capture_episode(
            world,
            episode=ep,
            weather=p["weather"],
            n_frames=n,
            out_root=PED_ROOT,
            setup_fn=setup,
            step_fn=step,
            dt=0.1,
        )
        all_rows.extend(rows)
        jpg_n = len(list((PED_ROOT / "frames" / ep).glob("*.jpg")))
        reports.append({"episode": ep, "n_rows": len(rows), "n_jpg": jpg_n})
        print("DONE", ep, "jpg", jpg_n, flush=True)

    # write companion jsonl (do not overwrite sealed frames.jsonl)
    out_jl = PED_ROOT / "frames_reinfer_capture_v1.jsonl"
    with out_jl.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "schema": "ped-reinfer-capture-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "carla": client.get_server_version(),
        "map": "Town04",
        "fidelity": "schema-compatible regeneration; not pixel-identical to lost originals",
        "episodes": reports,
        "frames_jsonl_companion": str(out_jl),
        "sealed_frames_jsonl_untouched": True,
    }
    (PED_ROOT / "capture_report_reinfer_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
