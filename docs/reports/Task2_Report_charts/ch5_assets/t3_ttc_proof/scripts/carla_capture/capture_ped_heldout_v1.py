# -*- coding: utf-8 -*-
"""Capture held-out PED episodes (not ep006/014/015) for AFK10h hybrid."""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import carla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_lib import (  # noqa: E402
    capture_episode,
    connect,
    load_town04,
    write_camera_json,
)

OUT_ROOT = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_ped_heldout_v1"
)
PARAMS = json.loads((HERE / "ped_heldout_ep_params.json").read_text(encoding="utf-8-sig"))
RIE = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\results\rie_v2")
DEADLINE_S = None  # set by orchestrator via env


def pick_spawn(world: carla.World, idx: int) -> carla.Transform:
    spawns = world.get_map().get_spawn_points()
    return spawns[min(max(0, idx), len(spawns) - 1)]


def make_setup(ego_kmh: float, walker_bp: str, ped_lateral_m: float, spawn_idx: int):
    def setup(world: carla.World):
        spawn = pick_spawn(world, spawn_idx)
        from capture_lib import spawn_ego_with_camera

        ego, cam = spawn_ego_with_camera(world, spawn)
        bp_lib = world.get_blueprint_library()
        try:
            wbp = bp_lib.find(walker_bp)
        except Exception:
            wbp = bp_lib.filter("walker.pedestrian.*")[0]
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


def make_step(ego_kmh: float, ped_lateral_m: float, weather: str):
    def step(world, state, i, t_s):
        ego = state["ego"]
        walker = state["walker"]
        v = ego.get_velocity()
        speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        target = state["target_mps"]
        throttle = 0.55 if speed < target else 0.2
        brake = 0.0 if speed < target + 1.0 else 0.3
        ego.apply_control(carla.VehicleControl(throttle=float(throttle), brake=float(brake)))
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
            "weather_adverse": weather not in ("ClearNoon", "ClearNight"),
        }

    return step


def main():
    import os

    deadline = os.environ.get("AFK10H_DEADLINE_UNIX")
    deadline_ts = float(deadline) if deadline else None
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    client = connect()
    world = load_town04(client)
    write_camera_json(OUT_ROOT)
    all_rows = []
    reports = []
    for ep, p in PARAMS.items():
        if deadline_ts and time.time() > deadline_ts:
            reports.append({"episode": ep, "skipped": True, "reason": "deadline"})
            print("DEADLINE skip", ep, flush=True)
            break
        frames_dir = OUT_ROOT / "frames" / ep
        if frames_dir.exists() and len(list(frames_dir.glob("*.jpg"))) >= int(p["n"]) * 0.8:
            print("SKIP existing", ep, flush=True)
            reports.append({"episode": ep, "skipped": True, "reason": "exists"})
            continue
        print("CAPTURING", ep, flush=True)
        try:
            setup = make_setup(
                float(p["ego_kmh_target"]),
                p["lead_blueprint"],
                float(p["ped_lateral_m"]),
                int(p.get("spawn_idx", 80)),
            )
            step = make_step(float(p["ego_kmh_target"]), float(p["ped_lateral_m"]), p["weather"])
            rows = capture_episode(
                world,
                episode=ep,
                weather=p["weather"],
                n_frames=int(p["n"]),
                out_root=OUT_ROOT,
                setup_fn=setup,
                step_fn=step,
                dt=0.1,
            )
            all_rows.extend(rows)
            jpg_n = len(list((OUT_ROOT / "frames" / ep).glob("*.jpg")))
            reports.append({"episode": ep, "n_rows": len(rows), "n_jpg": jpg_n, "params": p})
            print("DONE", ep, "jpg", jpg_n, flush=True)
        except Exception as e:
            reports.append({"episode": ep, "error": str(e)})
            print("FAIL", ep, e, flush=True)
            try:
                world = load_town04(client)
            except Exception:
                pass

    out_jl = OUT_ROOT / "frames_heldout_v1.jsonl"
    with out_jl.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "schema": "carla-heldout-ped-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "carla": client.get_server_version(),
        "map": "Town04",
        "fidelity": "schema-compatible held-out regeneration; not bit-identical",
        "out_root": str(OUT_ROOT),
        "episodes": reports,
        "n_captured": sum(1 for r in reports if r.get("n_jpg")),
        "frames_jsonl": str(out_jl),
        "note": "IDs epH* deliberately exclude ep006/014/015 fail trio",
    }
    RIE.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "capture_report_heldout_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RIE / "carla_heldout_ped_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"n_captured": report["n_captured"], "episodes": len(reports)}, indent=2))


if __name__ == "__main__":
    main()

