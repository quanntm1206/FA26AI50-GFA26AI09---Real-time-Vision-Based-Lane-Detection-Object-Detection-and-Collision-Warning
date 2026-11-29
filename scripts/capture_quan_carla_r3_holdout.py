"""Capture predeclared Town10HD R3 holdout; no threshold/model fitting.

24 continuous episodes, same camera and frozen geometry contract as the pilot,
new map/routes and two weather conditions. Hard disk/time caps; no resume or
silent overwrite. Incomplete runs are explicitly marked as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from queue import Queue
import time

from adas_baselines.lane.curve_geometry import CurveGeometryError, footprint_clearance_to_boundary
from scripts.capture_quan_carla_continuous_pilot import (
    CAMERA, DT_S, FRAMES, MANEUVERS, SIDES, frame_image, marking, target_control,
)
from scripts.capture_quan_carla_metric import boundary_world_points, transform_point


MAP_NAME = "Town10HD_Opt"
ROUTES = (("straight", 20, 10.0), ("curve_a", 10, 35.0), ("curve_b", 5, 30.0))
WEATHERS = ("clear_noon", "cloudy_sunset")
MAX_BYTES = 10_000_000_000
MAX_SECONDS = 7200
EPISODES = tuple({
    "episode_id": f"{scenario}__{side}__{maneuver}__w{weather}",
    "map": MAP_NAME, "scenario": scenario, "road_id": road, "station_m": station,
    "side": side, "maneuver": maneuver, "weather": weather,
    "seed": 211, "control_variant": "pilot_211_lagged_18",
} for scenario, road, station in ROUTES for side in SIDES
  for maneuver in MANEUVERS for weather in WEATHERS)


def target_frame(index: int, maneuver: str) -> int:
    if maneuver not in MANEUVERS or index < 0:
        raise ValueError("invalid frame or maneuver")
    return max(0, index - 18) if maneuver == "cross" else index


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_new(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def validate_route_review(path: Path) -> dict:
    review = json.loads(path.read_text(encoding="utf-8"))
    if review.get("schema") != "quan-r3-route-agent-review-v1" or review.get("map") != MAP_NAME:
        raise RuntimeError("R3 route review schema/map mismatch")
    routes = review.get("routes", [])
    if {r["name"] for r in routes} != {name for name, _, _ in ROUTES}:
        raise RuntimeError("R3 route review coverage mismatch")
    for route in routes:
        if not route.get("agent_visual_reviewed") or route.get("human_verified") is not False:
            raise RuntimeError("R3 route image has not been agent-reviewed with human gate pending")
        if sha(Path(route["image_path"])) != route["image_sha256"]:
            raise RuntimeError(f"route probe image hash mismatch: {route['name']}")
    return review


def capture(run_root: Path, route_review_path: Path, *, host: str, port: int,
            max_bytes: int, max_seconds: int) -> dict:
    import carla

    if run_root.exists():
        raise RuntimeError(f"run root exists; choose a new run_id: {run_root}")
    if min(max_bytes, max_seconds) <= 0:
        raise ValueError("resource caps must be positive")
    review = validate_route_review(route_review_path)
    started = time.monotonic()
    client = carla.Client(host, port)
    client.set_timeout(90)
    if client.get_server_version() != "0.9.16":
        raise RuntimeError("CARLA server version mismatch")
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith("/" + MAP_NAME):
        raise RuntimeError(f"expected {MAP_NAME}, got {road_map.name}")
    inventory = []
    for scenario, road, station in ROUTES:
        wp = road_map.get_waypoint_xodr(road, -1, station)
        if wp is None or wp.is_junction:
            raise RuntimeError(f"route unavailable/junction: {scenario}/{road}/{station}")
        inventory.append({"scenario": scenario, "road_id": road, "lane_id": -1,
                          "start_s_m": station, "left": marking(wp.left_lane_marking),
                          "right": marking(wp.right_lane_marking),
                          "visual_review": "agent_only; not framewise human ground truth"})
    old_settings = world.get_settings()
    old_weather = world.get_weather()
    frames = bytes_used = 0
    completed = []
    run_root.mkdir(parents=True)
    dump_new(run_root / "route_inventory.json", {"map": road_map.name, "routes": inventory,
                                                  "route_review_sha256": sha(route_review_path),
                                                  "metadata_is_not_human_ground_truth": True})
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT_S
        world.apply_settings(settings)
        bp = world.get_blueprint_library().find("vehicle.audi.a2")
        camera_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(CAMERA["width"]))
        camera_bp.set_attribute("image_size_y", str(CAMERA["height"]))
        camera_bp.set_attribute("fov", str(CAMERA["fov_deg"]))
        camera_bp.set_attribute("sensor_tick", "0.0")
        for ep in EPISODES:
            if time.monotonic() - started >= max_seconds:
                raise RuntimeError("R3_TIME_CAP_REACHED")
            weather = (carla.WeatherParameters.ClearNoon if ep["weather"] == "clear_noon"
                       else carla.WeatherParameters.CloudySunset)
            world.set_weather(weather)
            start = road_map.get_waypoint_xodr(ep["road_id"], -1, ep["station_m"])
            if start is None:
                raise RuntimeError(f"R3 seeded start missing: {ep['episode_id']}")
            pose = start.transform
            pose.location.z += 0.2
            actor = world.try_spawn_actor(bp, pose)
            if actor is None:
                raise RuntimeError(f"R3 vehicle spawn failed: {ep['episode_id']}")
            camera = None
            try:
                actor.set_simulate_physics(True)
                mount = carla.Transform(
                    carla.Location(x=CAMERA["mount_x_m"], y=CAMERA["mount_y_m"], z=CAMERA["mount_z_m"]),
                    carla.Rotation(pitch=CAMERA["mount_pitch_deg"]),
                )
                camera = world.spawn_actor(camera_bp, mount, attach_to=actor)
                queue: Queue = Queue()
                camera.listen(queue.put)
                for _ in range(8):
                    actor.apply_control(carla.VehicleControl(brake=1.0))
                    frame_image(world, queue)
                episode_count = 0
                for index in range(FRAMES):
                    if time.monotonic() - started >= max_seconds:
                        raise RuntimeError("R3_TIME_CAP_REACHED")
                    pos = actor.get_location()
                    on_road = road_map.get_waypoint(pos, project_to_road=True,
                                                    lane_type=carla.LaneType.Driving)
                    if on_road is None or on_road.road_id != ep["road_id"]:
                        raise RuntimeError(f"R3 route left reference road: {ep['episode_id']}/{index}")
                    reference = road_map.get_waypoint_xodr(ep["road_id"], -1, on_road.s)
                    if reference is None:
                        raise RuntimeError(f"R3 reference lane lost: {ep['episode_id']}/{index}")
                    velocity = actor.get_velocity()
                    speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                    actor.apply_control(target_control(carla, actor, reference, side=ep["side"],
                                                       maneuver=ep["maneuver"],
                                                       frame=target_frame(index, ep["maneuver"]),
                                                       speed=speed, seed=ep["seed"]))
                    image = frame_image(world, queue)
                    pose_now = actor.get_transform()
                    inverse = pose_now.get_inverse_matrix()
                    bbox = actor.bounding_box
                    footprint = [[x + bbox.location.x, -(y + bbox.location.y)]
                                 for x in (-bbox.extent.x, bbox.extent.x)
                                 for y in (-bbox.extent.y, bbox.extent.y)]
                    boundaries = {}
                    signed = {}
                    for boundary_side in SIDES:
                        world_points = boundary_world_points(
                            carla, road_map, reference, boundary_side,
                            distances=tuple(i * 0.25 for i in range(-32, 81)),
                        )
                        local = [transform_point(inverse, p) for p in world_points]
                        xy = [[p[0], -p[1]] for p in local]
                        try:
                            signed[boundary_side] = -footprint_clearance_to_boundary(
                                xy, footprint, side=boundary_side)
                        except CurveGeometryError:
                            signed[boundary_side] = None
                        boundaries[boundary_side] = [[p.x, p.y, p.z] for p in world_points]
                    sample = f"{ep['episode_id']}__f{index:03d}"
                    image_path = run_root / "images" / (sample + ".png")
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image.save_to_disk(str(image_path))
                    bytes_used += image_path.stat().st_size
                    if bytes_used >= max_bytes:
                        raise RuntimeError("R3_DISK_CAP_REACHED")
                    row = {"sample_id": sample, "episode_id": ep["episode_id"],
                           "frame_index": index, "scenario": ep["scenario"],
                           "side": ep["side"], "maneuver": ep["maneuver"],
                           "seed": ep["seed"], "weather": ep["weather"],
                           "control_variant": ep["control_variant"],
                           "carla_frame": image.frame, "timestamp_ns": round(image.timestamp * 1e9),
                           "image_path": str(image_path), "image_sha256": sha(image_path),
                           "pose_world": {"location": [pose_now.location.x, pose_now.location.y, pose_now.location.z],
                                          "rotation": [pose_now.rotation.pitch, pose_now.rotation.yaw, pose_now.rotation.roll]},
                           "camera_inverse_matrix": camera.get_transform().get_inverse_matrix(),
                           "reference_road_id": ep["road_id"], "reference_lane_id": -1,
                           "reference_s_m": reference.s, "speed_mps": speed,
                           "ego_footprint_vehicle_m": footprint,
                           "boundary_world_points_m": boundaries,
                           "ground_truth_signed_intrusion_m": signed,
                           "marking_metadata": {"left": marking(reference.left_lane_marking),
                                                "right": marking(reference.right_lane_marking)}}
                    dump_new(run_root / "records" / (sample + ".json"), row)
                    frames += 1
                    episode_count += 1
                completed.append({"episode_id": ep["episode_id"], "frames": episode_count,
                                  "weather": ep["weather"], "scenario": ep["scenario"],
                                  "side": ep["side"], "maneuver": ep["maneuver"]})
                print(json.dumps({"episode": ep["episode_id"], "frames_total": frames,
                                  "bytes_total": bytes_used}), flush=True)
            finally:
                if camera is not None:
                    camera.stop()
                    camera.destroy()
                actor.destroy()
                world.tick()
        if frames != len(EPISODES) * FRAMES:
            raise RuntimeError("R3 capture coverage mismatch")
        report = {"schema": "carla-r3-town10hd-holdout-v1", "status": "CAPTURE_COMPLETE",
                  "claim_scope": "unseen CARLA map/route/weather; no road or legal accuracy",
                  "map": road_map.name, "carla_version": client.get_server_version(),
                  "physics_enabled": True, "per_frame_set_transform": False,
                  "camera": CAMERA, "fixed_delta_seconds": DT_S,
                  "frame_count": frames, "episode_count": len(completed), "episodes": completed,
                  "image_bytes": bytes_used, "elapsed_seconds": time.monotonic() - started,
                  "route_inventory_sha256": sha(run_root / "route_inventory.json"),
                  "route_review_sha256": sha(route_review_path),
                  "warning_enabled": False,
                  "limitations": ["Scripted lagged crossing, not naturalistic driving",
                                  "Town10HD map and route metadata are not human marking ground truth",
                                  "Weather conditions share the same map and driving policy"]}
        dump_new(run_root / "capture_report.json", report)
        return report
    except Exception as error:
        dump_new(run_root / "capture_incomplete.json",
                 {"status": "INCOMPLETE", "error_type": type(error).__name__,
                  "error": str(error), "frames_saved": frames,
                  "episodes_complete": len(completed), "image_bytes": bytes_used,
                  "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        world.set_weather(old_weather)
        world.apply_settings(old_settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--route-review", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    result = capture(args.run_root, args.route_review, host=args.host, port=args.port,
                     max_bytes=args.max_bytes, max_seconds=args.max_seconds)
    print(json.dumps({"status": result["status"], "frames": result["frame_count"],
                      "bytes": result["image_bytes"], "elapsed_seconds": result["elapsed_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
