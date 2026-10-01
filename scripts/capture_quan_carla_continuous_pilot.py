"""Capture a bounded, physics-driven CARLA pilot; never mutate frozen lane runs.

This CARLA-only research capture uses continuous VehicleControl, not set_transform
between frames. Route markings are simulator metadata, not human-approved labels.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.capture_quan_carla_metric import boundary_world_points, transform_point, world_right
from adas_baselines.lane.curve_geometry import CurveGeometryError, footprint_clearance_to_boundary

ROUTES = (("straight", 6, 15.0), ("curve", 5, 15.0), ("slope", 38, 65.0))
SEEDS = (201, 211)
SIDES = ("left", "right")
MANEUVERS = ("stay", "cross")
FRAMES = 75
DT_S = 0.1
MAX_BYTES = 10_000_000_000
MAX_SECONDS = 7200
CAMERA = {"width": 1640, "height": 590, "fov_deg": 90.0,
          "mount_x_m": 1.5, "mount_y_m": 0.0, "mount_z_m": 1.6,
          "mount_pitch_deg": -5.0}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_new(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def marking(value: object) -> dict[str, str]:
    raw_style = str(value.type).split(".")[-1]
    raw_color = str(value.color).split(".")[-1]
    style = "dashed" if raw_style == "Broken" else "solid" if raw_style == "Solid" else "unknown"
    color = raw_color.lower() if raw_color in ("White", "Yellow") else "unknown"
    return {"style": style, "color": color, "raw_style": raw_style,
            "raw_color": raw_color, "multiplicity": "double" if raw_style in ("SolidSolid", "BrokenBroken", "SolidBroken", "BrokenSolid") else "single" if style != "unknown" else "unknown"}


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def target_control(carla, actor, wp, *, side: str, maneuver: str, frame: int,
                   speed: float, seed: int):
    # Cross trajectory changes target lateral offset smoothly over 4.5 s.
    lateral = 0.0 if maneuver == "stay" else min(frame / 45.0, 1.0) * (2.35 if seed == 201 else 2.25)
    sign = -1.0 if side == "left" else 1.0  # CARLA right-positive
    ahead = wp.next(5.0)
    aim = ahead[0] if ahead else wp
    rx, ry = world_right(aim.transform.rotation.yaw)
    goal_x = aim.transform.location.x + sign * lateral * rx
    goal_y = aim.transform.location.y + sign * lateral * ry
    pose = actor.get_transform()
    heading = math.atan2(goal_y - pose.location.y, goal_x - pose.location.x)
    error = wrap(heading - math.radians(pose.rotation.yaw))
    steer = max(-0.42, min(0.42, 1.3 * error))
    target_speed = 4.5 if seed == 201 else 4.2
    throttle = max(0.0, min(0.65, 0.48 + 0.12 * (target_speed - speed)))
    brake = min(0.5, 0.18 * (speed - target_speed)) if speed > target_speed + 0.5 else 0.0
    return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)


def frame_image(world, image_queue: Queue):
    tick = world.tick()
    while True:
        try:
            image = image_queue.get(timeout=20)
        except Empty as error:
            raise RuntimeError(f"camera timeout after tick {tick}") from error
        if image.frame == tick:
            return image
        if image.frame > tick:
            raise RuntimeError(f"camera skipped tick {tick}: got {image.frame}")


def capture(run_root: Path, *, host: str, port: int, max_bytes: int, max_seconds: int,
            max_episodes: int) -> dict:
    import carla

    if min(max_bytes, max_seconds, max_episodes) <= 0:
        raise ValueError("resource caps and max_episodes must be positive")
    if run_root.exists():
        raise RuntimeError(f"run root exists; choose a new run_id: {run_root}")
    started = time.monotonic()
    client = carla.Client(host, port)
    client.set_timeout(90)
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith("/Town04_Opt"):
        raise RuntimeError(f"expected Town04_Opt, got {road_map.name}")
    inventory = {}
    for scenario, road, station in ROUTES:
        wp = road_map.get_waypoint_xodr(road, -1, station)
        if wp is None:
            raise RuntimeError(f"route missing: {scenario}/{road}/{station}")
        inventory[scenario] = {"road_id": road, "lane_id": -1, "start_s_m": station,
                               "left": marking(wp.left_lane_marking),
                               "right": marking(wp.right_lane_marking),
                               "visual_verification": "pending_render_review"}
    original = world.get_settings()
    run_root.mkdir(parents=True)
    dump_new(run_root / "route_inventory.json", {"map": road_map.name, "routes": inventory,
        "source": "CARLA OpenDRIVE metadata only; not a visible-marking or legal label"})
    frames = 0
    bytes_used = 0
    episodes = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT_S
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        bp = world.get_blueprint_library().find("vehicle.audi.a2")
        camera_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(CAMERA["width"]))
        camera_bp.set_attribute("image_size_y", str(CAMERA["height"]))
        camera_bp.set_attribute("fov", str(CAMERA["fov_deg"]))
        camera_bp.set_attribute("sensor_tick", "0.0")
        for scenario, road, station in ROUTES:
            for side in SIDES:
                for maneuver in MANEUVERS:
                    for seed in SEEDS:
                        if len(episodes) >= max_episodes:
                            break
                        if time.monotonic() - started >= max_seconds:
                            raise RuntimeError("PILOT_TIME_CAP_REACHED")
                        episode_id = f"{scenario}__{side}__{maneuver}__s{seed}"
                        start_station = station + (0.0 if seed == 201 else 2.0)
                        wp_start = road_map.get_waypoint_xodr(road, -1, start_station)
                        if wp_start is None:
                            raise RuntimeError(f"seeded start missing: {episode_id}")
                        pose = wp_start.transform
                        pose.location.z += 0.2
                        actor = world.try_spawn_actor(bp, pose)
                        if actor is None:
                            raise RuntimeError(f"vehicle spawn failed: {episode_id}")
                        camera = None
                        try:
                            actor.set_simulate_physics(True)
                            mount = carla.Transform(carla.Location(x=CAMERA["mount_x_m"], y=CAMERA["mount_y_m"], z=CAMERA["mount_z_m"]),
                                carla.Rotation(pitch=CAMERA["mount_pitch_deg"]))
                            camera = world.spawn_actor(camera_bp, mount, attach_to=actor)
                            queue = Queue()
                            camera.listen(queue.put)
                            for _ in range(8):
                                actor.apply_control(carla.VehicleControl(brake=1.0))
                                frame_image(world, queue)
                            episode_rows = 0
                            for index in range(FRAMES):
                                if time.monotonic() - started >= max_seconds:
                                    raise RuntimeError("PILOT_TIME_CAP_REACHED")
                                pos = actor.get_location()
                                on_road = road_map.get_waypoint(pos, project_to_road=True, lane_type=carla.LaneType.Driving)
                                if on_road is None or on_road.road_id != road:
                                    raise RuntimeError(f"route left reference road: {episode_id}/{index}")
                                reference = road_map.get_waypoint_xodr(road, -1, on_road.s)
                                if reference is None:
                                    raise RuntimeError(f"reference lane lost: {episode_id}/{index}")
                                velocity = actor.get_velocity()
                                speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
                                actor.apply_control(target_control(carla, actor, reference, side=side,
                                                                   maneuver=maneuver, frame=index, speed=speed,
                                                                   seed=seed))
                                image = frame_image(world, queue)
                                pose_now = actor.get_transform()
                                inv = pose_now.get_inverse_matrix()
                                cam_inv = camera.get_transform().get_inverse_matrix()
                                bbox = actor.bounding_box
                                footprint = [[x + bbox.location.x, -(y + bbox.location.y)]
                                    for x in (-bbox.extent.x, bbox.extent.x)
                                    for y in (-bbox.extent.y, bbox.extent.y)]
                                boundaries = {}
                                signed = {}
                                for boundary_side in SIDES:
                                    world_points = boundary_world_points(carla, road_map, reference, boundary_side,
                                        distances=tuple(i * 0.25 for i in range(-32, 81)))
                                    local = [transform_point(inv, p) for p in world_points]
                                    xy = [[p[0], -p[1]] for p in local]
                                    try:
                                        signed[boundary_side] = -footprint_clearance_to_boundary(xy, footprint, side=boundary_side)
                                    except CurveGeometryError:
                                        signed[boundary_side] = None
                                    boundaries[boundary_side] = [[p.x, p.y, p.z] for p in world_points]
                                sample_id = f"{episode_id}__f{index:03d}"
                                image_path = run_root / "images" / f"{sample_id}.png"
                                image_path.parent.mkdir(parents=True, exist_ok=True)
                                image.save_to_disk(str(image_path))
                                bytes_used += image_path.stat().st_size
                                if bytes_used >= max_bytes:
                                    raise RuntimeError("PILOT_DISK_CAP_REACHED")
                                row = {"sample_id": sample_id, "episode_id": episode_id, "frame_index": index,
                                    "scenario": scenario, "side": side, "maneuver": maneuver, "seed": seed,
                                    "seeded_start_s_m": start_station,
                                    "carla_frame": image.frame, "timestamp_ns": round(image.timestamp * 1e9),
                                    "image_path": str(image_path), "image_sha256": sha(image_path),
                                    "pose_world": {"location": [pose_now.location.x, pose_now.location.y, pose_now.location.z],
                                                   "rotation": [pose_now.rotation.pitch, pose_now.rotation.yaw, pose_now.rotation.roll]},
                                    "camera_inverse_matrix": cam_inv, "reference_road_id": road,
                                    "reference_lane_id": -1, "reference_s_m": reference.s,
                                    "speed_mps": speed, "ego_footprint_vehicle_m": footprint,
                                    "boundary_world_points_m": boundaries, "ground_truth_signed_intrusion_m": signed,
                                    "marking_metadata": {"left": marking(reference.left_lane_marking),
                                                         "right": marking(reference.right_lane_marking)}}
                                dump_new(run_root / "records" / f"{sample_id}.json", row)
                                frames += 1
                                episode_rows += 1
                            episodes.append({"episode_id": episode_id, "frames": episode_rows,
                                             "last_s_m": reference.s})
                            print(f"{episode_id}: {episode_rows} frames, {bytes_used/1e9:.2f} GB", flush=True)
                        finally:
                            if camera is not None:
                                camera.stop()
                                camera.destroy()
                            actor.destroy()
                            world.tick()
                    if len(episodes) >= max_episodes:
                        break
                if len(episodes) >= max_episodes:
                    break
            if len(episodes) >= max_episodes:
                break
    except Exception as error:
        dump_new(run_root / "incomplete.json", {"schema": "carla-continuous-pilot-incomplete-v1",
            "status": "INCOMPLETE", "reason": type(error).__name__ + ": " + str(error),
            "captured_frames": frames, "completed_episodes": len(episodes),
            "image_bytes": bytes_used, "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        world.apply_settings(original)
    report = {"schema": "carla-continuous-lane-pilot-v1", "status": "CAPTURED",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "claim_scope": "CARLA pilot only; not real-world accuracy",
              "map": road_map.name, "carla_version": client.get_server_version(),
              "physics_enabled": True, "per_frame_set_transform": False,
              "camera": CAMERA, "fixed_delta_seconds": DT_S,
              "frame_count": frames, "episode_count": len(episodes), "episodes": episodes,
              "image_bytes": bytes_used, "elapsed_seconds": time.monotonic() - started,
              "route_inventory_sha256": sha(run_root / "route_inventory.json"),
              "warning_enabled": False}
    dump_new(run_root / "capture_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--max-episodes", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(capture(args.run_root.resolve(), host=args.host, port=args.port,
                             max_bytes=args.max_bytes, max_seconds=args.max_seconds,
                             max_episodes=args.max_episodes)))


if __name__ == "__main__":
    main()
