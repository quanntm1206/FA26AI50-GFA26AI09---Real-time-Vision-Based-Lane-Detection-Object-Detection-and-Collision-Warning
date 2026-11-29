"""Continuous paired CARLA capture for visual wheel/marking annotation.

Third-person frames are label-only. Do not use them, CARLA pose, or map geometry
as predictor inputs. Each run is immutable and bounded by protocol caps.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import cv2
import numpy as np
from pathlib import Path
from queue import Empty, Queue
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.capture_quan_carla_continuous_pilot import CAMERA, marking, world_right, wrap


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def lateral_goal(frame: int, maneuver: str) -> float:
    if maneuver == "stay":
        return 0.0
    magnitude = 0.65 if maneuver == "approach" else 2.35
    if frame < 40:
        return magnitude * frame / 40.0
    if frame < 55:
        return magnitude
    return magnitude * max(0.0, (79 - frame) / 24.0)


def vehicle_control(carla, actor, waypoint, *, side: str, maneuver: str, frame: int,
                    speed: float):
    offset = lateral_goal(frame, maneuver)
    ahead = waypoint.next(5.0)
    aim = ahead[0] if ahead else waypoint
    rx, ry = world_right(aim.transform.rotation.yaw)
    direction = -1.0 if side == "left" else 1.0
    goal_x = aim.transform.location.x + direction * offset * rx
    goal_y = aim.transform.location.y + direction * offset * ry
    pose = actor.get_transform()
    error = wrap(math.atan2(goal_y - pose.location.y,
                            goal_x - pose.location.x) - math.radians(pose.rotation.yaw))
    steer = max(-0.42, min(0.42, 1.3 * error))
    target_speed = 4.2
    throttle = max(0.0, min(0.65, 0.48 + 0.12 * (target_speed - speed)))
    brake = min(0.5, 0.18 * (speed - target_speed)) if speed > target_speed + 0.5 else 0.0
    return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)


def paired_tick(world, queues: dict[str, Queue], *, timeout_s: float = 30.0):
    frame = world.tick()
    images = {}
    for name, queue in queues.items():
        while True:
            try:
                image = queue.get(timeout=timeout_s)
            except Empty as exc:
                raise RuntimeError(f"{name} camera timeout for CARLA frame {frame}") from exc
            if image.frame == frame:
                images[name] = image
                break
            if image.frame > frame:
                raise RuntimeError(f"{name} skipped CARLA frame {frame}: got {image.frame}")
    if len({image.frame for image in images.values()}) != 1:
        raise RuntimeError("paired sensor frame mismatch")
    if abs(images["onboard"].timestamp - images["third"].timestamp) > 1e-6:
        raise RuntimeError("paired sensor timestamp mismatch")
    return images


def camera_blueprint(world, *, width: int, height: int, fov: float,
                     sensor_id: str = "sensor.camera.rgb"):
    bp = world.get_blueprint_library().find(sensor_id)
    for key, value in (("image_size_x", width), ("image_size_y", height),
                       ("fov", fov), ("sensor_tick", 0.0)):
        bp.set_attribute(key, str(value))
    return bp


def capture(protocol_path: Path, run_root: Path, *, split: str, host: str, port: int,
            max_episodes: int | None = None, sensor_suite: bool = False,
            only_maneuver: str | None = None, aux_oblique: bool = False) -> dict:
    import carla

    if run_root.exists():
        raise FileExistsError(f"refuse to overwrite run root: {run_root}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    cfg = protocol["capture"]
    if split not in {"development", "test"}:
        raise ValueError("split must be development or test")
    if protocol["preflight"]["rule"] and not (protocol_path.parent / "preflight_review.json").is_file():
        raise RuntimeError("view preflight is missing")
    review = json.loads((protocol_path.parent / "preflight_review.json").read_text(encoding="utf-8"))
    if sensor_suite:
        if review.get("sensor_inputs_pass") is not True:
            raise RuntimeError("semantic/depth preflight gate failed")
    elif review.get("selected_view") != "side_near" or review.get("side_near_clear", 0) < review.get("required_clear", 11):
        raise RuntimeError("third-view preflight gate failed")
    if only_maneuver is not None and only_maneuver not in cfg["maneuvers"]:
        raise ValueError("only_maneuver not in locked protocol")
    if aux_oblique and not sensor_suite:
        raise ValueError("aux_oblique requires sensor_suite")
    map_key = "development_map" if split == "development" else "test_map"
    route_key = "development_routes" if split == "development" else "test_routes"
    seed = cfg["development_seed"] if split == "development" else cfg["test_seed"]
    client = carla.Client(host, port)
    client.set_timeout(90)
    world = client.get_world()
    if not world.get_map().name.endswith("/" + cfg[map_key]):
        raise RuntimeError(f"expected {cfg[map_key]}, got {world.get_map().name}")
    road_map = world.get_map()
    inventory = []
    for route in cfg[route_key]:
        wp = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], route["station_m"])
        if wp is None or wp.lane_width <= 0:
            raise RuntimeError(f"missing route: {route['name']}")
        inventory.append({**route, "lane_width_m": wp.lane_width,
                          "left": marking(wp.left_lane_marking),
                          "right": marking(wp.right_lane_marking),
                          "visual_marking_review": "pending"})
    started = time.monotonic()
    bytes_used = 0
    frame_count = 0
    episodes = []
    run_root.mkdir(parents=True)
    dump_new(run_root / "route_inventory.json", {"schema": "carla-wheel-route-inventory-v1",
             "map": road_map.name, "source": "CARLA map metadata, NOT visual ground truth",
             "routes": inventory})
    original = world.get_settings()
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg["fixed_delta_seconds"]
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        vehicle_bp = world.get_blueprint_library().find(cfg["vehicle"])
        for route in cfg[route_key]:
            for side in cfg["sides"]:
                for maneuver in cfg["maneuvers"]:
                    if only_maneuver is not None and maneuver != only_maneuver:
                        continue
                    if max_episodes is not None and len(episodes) >= max_episodes:
                        break
                    episode_id = f"{split}__{route['name']}__{side}__{maneuver}__s{seed}"
                    wp = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], route["station_m"])
                    pose = wp.transform
                    pose.location.z += 0.2
                    actor = world.try_spawn_actor(vehicle_bp, pose)
                    if actor is None:
                        raise RuntimeError(f"vehicle spawn failed: {episode_id}")
                    cameras = []
                    try:
                        actor.set_simulate_physics(True)
                        front_bp = camera_blueprint(world, width=CAMERA["width"],
                                                    height=CAMERA["height"], fov=CAMERA["fov_deg"])
                        front = world.spawn_actor(front_bp, carla.Transform(
                            carla.Location(x=CAMERA["mount_x_m"], y=CAMERA["mount_y_m"],
                                           z=CAMERA["mount_z_m"]),
                            carla.Rotation(pitch=CAMERA["mount_pitch_deg"])), attach_to=actor)
                        cameras.append(front)
                        sign = -1 if side == "left" else 1
                        side_bp = camera_blueprint(world, width=1024, height=768, fov=90)
                        third = world.spawn_actor(side_bp, carla.Transform(
                            carla.Location(x=0.5, y=sign * 3.0, z=4.0),
                            carla.Rotation(pitch=-50.0, yaw=-sign * 90.0)), attach_to=actor)
                        cameras.append(third)
                        queues = {"onboard": Queue(), "third": Queue()}
                        front.listen(queues["onboard"].put)
                        third.listen(queues["third"].put)
                        if sensor_suite:
                            mount = carla.Transform(carla.Location(x=0.5, y=sign * 3.0, z=4.0),
                                                    carla.Rotation(pitch=-50.0, yaw=-sign * 90.0))
                            for name, sensor_id in (("semantic", "sensor.camera.semantic_segmentation"),
                                                    ("depth", "sensor.camera.depth")):
                                sensor = world.spawn_actor(camera_blueprint(
                                    world, width=1024, height=768, fov=90, sensor_id=sensor_id),
                                    mount, attach_to=actor)
                                cameras.append(sensor)
                                queues[name] = Queue()
                                sensor.listen(queues[name].put)
                        if aux_oblique:
                            for view, x, yaw in (("front_oblique", 2.4, 140.0),
                                                 ("rear_oblique", -2.4, 40.0)):
                                mount = carla.Transform(
                                    carla.Location(x=x, y=sign * 2.4, z=1.3),
                                    carla.Rotation(pitch=-17.0, yaw=-sign * yaw))
                                for kind, sensor_id in (("rgb", "sensor.camera.rgb"),
                                                        ("semantic", "sensor.camera.semantic_segmentation")):
                                    name = f"{view}_{kind}"
                                    sensor = world.spawn_actor(camera_blueprint(
                                        world, width=1024, height=768, fov=90, sensor_id=sensor_id),
                                        mount, attach_to=actor)
                                    cameras.append(sensor)
                                    queues[name] = Queue()
                                    sensor.listen(queues[name].put)
                        for _ in range(8):
                            actor.apply_control(carla.VehicleControl(brake=1.0))
                            paired_tick(world, queues)
                        for index in range(cfg["frames_per_episode"]):
                            if time.monotonic() - started > cfg["max_seconds"]:
                                raise RuntimeError("TIME_CAP_REACHED")
                            on_road = road_map.get_waypoint(actor.get_location(), project_to_road=True,
                                                            lane_type=carla.LaneType.Driving)
                            if on_road is None or on_road.road_id != route["road_id"]:
                                raise RuntimeError(f"reference road lost: {episode_id}/{index}")
                            reference = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], on_road.s)
                            if reference is None:
                                raise RuntimeError(f"reference lane lost: {episode_id}/{index}")
                            v = actor.get_velocity()
                            speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                            actor.apply_control(vehicle_control(carla, actor, reference, side=side,
                                                                maneuver=maneuver, frame=index, speed=speed))
                            images = paired_tick(world, queues)
                            sample_id = f"{episode_id}__f{index:03d}"
                            paths = {}
                            for name, image in images.items():
                                if name in {"semantic", "depth"} or name.endswith("_semantic"):
                                    continue
                                path = run_root / "frames" / name / f"{sample_id}.png"
                                path.parent.mkdir(parents=True, exist_ok=True)
                                image.save_to_disk(str(path))
                                bytes_used += path.stat().st_size
                                paths[name] = {"path": str(path), "sha256": sha256(path),
                                               "carla_frame": image.frame,
                                               "timestamp_ns": round(image.timestamp * 1e9)}
                            if sensor_suite:
                                semantic_raw = np.frombuffer(images["semantic"].raw_data, dtype=np.uint8)
                                depth_raw = np.frombuffer(images["depth"].raw_data, dtype=np.uint8)
                                if semantic_raw.size != 1024 * 768 * 4 or depth_raw.size != semantic_raw.size:
                                    raise RuntimeError("sensor raw size mismatch")
                                tags = semantic_raw.reshape(768, 1024, 4)[:, :, 2]
                                if not np.any(tags == 14):
                                    raise RuntimeError("CAR_SEMANTIC_MISSING")
                                pixels = depth_raw.reshape(768, 1024, 4)
                                red, green, blue = (pixels[:, :, i].astype(np.uint32) for i in (2, 1, 0))
                                depth_m = 1000.0 * (red + 256 * green + 65536 * blue) / 16777215.0
                                tag_path = run_root / "frames" / "semantic_tags" / f"{sample_id}.png"
                                depth_path = run_root / "frames" / "depth" / f"{sample_id}.npz"
                                tag_path.parent.mkdir(parents=True, exist_ok=True)
                                depth_path.parent.mkdir(parents=True, exist_ok=True)
                                if not cv2.imwrite(str(tag_path), tags):
                                    raise RuntimeError("cannot save semantic tags")
                                np.savez_compressed(depth_path, depth_m=depth_m.astype(np.float32))
                                for name, path in (("semantic_tags", tag_path), ("depth", depth_path)):
                                    bytes_used += path.stat().st_size
                                    paths[name] = {"path": str(path), "sha256": sha256(path),
                                                   "carla_frame": images["semantic" if name == "semantic_tags" else "depth"].frame,
                                                   "timestamp_ns": round(images["semantic" if name == "semantic_tags" else "depth"].timestamp * 1e9)}
                            if aux_oblique:
                                for view in ("front_oblique", "rear_oblique"):
                                    image = images[f"{view}_semantic"]
                                    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
                                    if raw.size != 1024 * 768 * 4:
                                        raise RuntimeError("oblique semantic raw size mismatch")
                                    tags = raw.reshape(768, 1024, 4)[:, :, 2]
                                    # An oblique view can be blocked by roadside
                                    # geometry. Preserve the frame as unknown
                                    # evidence; do not synthesize a car mask.
                                    car_visible = bool(np.any(tags == 14))
                                    path = run_root / "frames" / f"{view}_tags" / f"{sample_id}.png"
                                    path.parent.mkdir(parents=True, exist_ok=True)
                                    if not cv2.imwrite(str(path), tags):
                                        raise RuntimeError(f"cannot save {view} semantic tags")
                                    bytes_used += path.stat().st_size
                                    paths[f"{view}_tags"] = {
                                        "path": str(path), "sha256": sha256(path),
                                        "car_visible": car_visible,
                                        "carla_frame": image.frame,
                                        "timestamp_ns": round(image.timestamp * 1e9)}
                            if bytes_used > cfg["max_bytes"]:
                                raise RuntimeError("DISK_CAP_REACHED")
                            dump_new(run_root / "annotation_inputs" / f"{sample_id}.json",
                                     {"sample_id": sample_id, "episode_id": episode_id, "frame_index": index,
                                      "split": split, "route": route["name"], "side": side,
                                      "maneuver": maneuver, "images": paths,
                                       "ground_truth_source": ("none; simulator-assisted third-person sensor inputs"
                                                               if sensor_suite else "none; visually annotate third-person RGB")})
                            # Oracle evidence is isolated from annotation inputs. Never fit from it.
                            transform = actor.get_transform()
                            dump_new(run_root / "sealed_oracle" / f"{sample_id}.json",
                                     {"sample_id": sample_id,
                                      "vehicle_pose": {"location": [transform.location.x, transform.location.y,
                                                                     transform.location.z],
                                                       "rotation": [transform.rotation.pitch,
                                                                    transform.rotation.yaw,
                                                                    transform.rotation.roll]},
                                      "reference_s_m": reference.s, "lane_width_m": reference.lane_width,
                                      "vehicle_bbox_extent_m": [actor.bounding_box.extent.x,
                                                                actor.bounding_box.extent.y],
                                      "source": "CARLA pose/metadata; audit only after visual labels freeze"})
                            frame_count += 1
                        episodes.append({"episode_id": episode_id, "frames": cfg["frames_per_episode"],
                                         "bytes_used_so_far": bytes_used})
                        print(f"{episode_id}: {cfg['frames_per_episode']} frames", flush=True)
                    finally:
                        for camera in cameras:
                            camera.stop()
                            camera.destroy()
                        actor.destroy()
                        world.tick()
                if max_episodes is not None and len(episodes) >= max_episodes:
                    break
            if max_episodes is not None and len(episodes) >= max_episodes:
                break
    except Exception as exc:
        dump_new(run_root / "incomplete.json", {"schema": "carla-wheel-capture-incomplete-v1",
                 "status": "incomplete", "reason": type(exc).__name__ + ": " + str(exc),
                 "frames": frame_count, "episodes": len(episodes), "bytes": bytes_used})
        raise
    finally:
        world.apply_settings(original)
    report = {"schema": "carla-wheel-visual-capture-v1", "status": "captured",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": ("continuous CARLA synchronized RGB/semantic/depth; third-person label-only"
                               if sensor_suite else "continuous CARLA paired RGB; third-person label-only"),
              "protocol_sha256": sha256(protocol_path), "preflight_sha256": sha256(protocol_path.parent / "preflight_review.json"),
              "map": road_map.name, "carla_version": client.get_server_version(),
              "split": split, "seed": seed, "frame_count": frame_count,
              "episode_count": len(episodes), "episodes": episodes,
              "physics_enabled": True, "per_frame_set_transform": False,
              "paired_timestamp_tolerance_ns": 1000, "image_bytes": bytes_used,
               "elapsed_seconds": time.monotonic() - started, "warnings_enabled": False,
               "simulator_assisted": sensor_suite,
               "aux_oblique": aux_oblique}
    dump_new(run_root / "capture_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2002)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--sensor-suite", action="store_true")
    parser.add_argument("--only-maneuver", choices=("stay", "approach", "cross_return"))
    parser.add_argument("--aux-oblique", action="store_true")
    args = parser.parse_args()
    result = capture(args.protocol, args.run_root, split=args.split,
                     host=args.host, port=args.port, max_episodes=args.max_episodes,
                     sensor_suite=args.sensor_suite, only_maneuver=args.only_maneuver,
                     aux_oblique=args.aux_oblique)
    print(json.dumps({"status": result["status"], "frames": result["frame_count"],
                      "episodes": result["episode_count"]}))


if __name__ == "__main__":
    main()
