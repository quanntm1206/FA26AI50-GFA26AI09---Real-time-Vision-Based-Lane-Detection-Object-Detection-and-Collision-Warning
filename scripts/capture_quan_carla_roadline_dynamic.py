"""Bounded Town04 development capture of synchronized moving RGB/RoadLine/depth.

Research-only second-source paint diagnostic. Not physical GT, not a warning
release test, and never use this script on the sealed Town10HD holdout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Queue
import time

import numpy as np

from scripts.capture_quan_carla_continuous_pilot import CAMERA, marking, target_control
from scripts.probe_quan_carla_roadline import (
    ROADLINE_TAG, SENSOR_DOC, _bgra, _sha, decode_depth_m, decode_roadline_mask,
    matched_frame,
)


MAP_NAME = "Town04_Opt"
ROAD_ID = 5
STATION_M = 15.0


def validate_route(map_name: str, road_id: int, station_m: float) -> tuple[str, int, float]:
    if (map_name not in ("Town04_Opt", "Town05_Opt")
            or not isinstance(road_id, int) or isinstance(road_id, bool)
            or road_id < 0 or not isinstance(station_m, (int, float))
            or not math.isfinite(station_m) or station_m <= 0):
        raise ValueError("invalid or sealed route")
    return map_name, road_id, float(station_m)


def validate_weather(weather: str) -> str:
    if weather not in ("ClearNoon", "SoftRainSunset"):
        raise ValueError("weather must be a preselected supported preset")
    return weather


def validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be a nonnegative 31-bit integer")
    return seed


def validate_plan(frames: int, max_bytes: int, max_seconds: int,
                  side: str, maneuver: str) -> str:
    if not (1 <= frames <= 75) or min(max_bytes, max_seconds) <= 0:
        raise ValueError("invalid dynamic capture caps")
    if side not in ("left", "right") or maneuver not in ("stay", "cross"):
        raise ValueError("invalid side/maneuver")
    return f"{side}__{maneuver}"


def summarize_mask_depth(mask: np.ndarray, depth_m: np.ndarray) -> dict:
    if mask.ndim != 2 or mask.shape != depth_m.shape:
        raise ValueError("mask/depth shape mismatch")
    valid = mask & np.isfinite(depth_m) & (depth_m > 0) & (depth_m < 1000)
    values = depth_m[valid]
    return {
        "roadline_pixels": int(mask.sum()),
        "roadline_near_pixels": int(mask[2 * mask.shape[0] // 3:].sum()),
        "valid_roadline_depth_pixels": int(values.size),
        "roadline_depth_m_min": float(values.min()) if values.size else None,
        "roadline_depth_m_median": float(np.median(values)) if values.size else None,
        "roadline_depth_m_max": float(values.max()) if values.size else None,
    }


def decode_semantic_tags(raw: bytes, width: int, height: int) -> np.ndarray:
    """Raw CARLA semantic class ID; evaluator-only, never predictor input."""
    return _bgra(raw, width, height)[:, :, 2].copy()


def capture(run_root: Path, *, host: str, port: int, frames: int,
            side: str, maneuver: str, max_bytes: int, max_seconds: int,
            save_semantic_tags: bool = False, map_name: str = MAP_NAME,
            road_id: int = ROAD_ID, station_m: float = STATION_M,
             weather: str = "ClearNoon", seed: int = 201) -> dict:
    import carla
    from PIL import Image

    episode_id = validate_plan(frames, max_bytes, max_seconds, side, maneuver)
    map_name, road_id, station_m = validate_route(map_name, road_id, station_m)
    weather = validate_weather(weather)
    seed = validate_seed(seed)
    if run_root.exists():
        raise RuntimeError(f"run root exists: {run_root}")
    started = time.monotonic()
    client = carla.Client(host, port)
    client.set_timeout(30)
    if client.get_server_version() != "0.9.16":
        raise RuntimeError("CARLA server must be 0.9.16")
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith("/" + map_name):
        raise RuntimeError(f"configured map only: expected {map_name}, got {road_map.name}")
    waypoint = road_map.get_waypoint_xodr(road_id, -1, station_m)
    if waypoint is None or waypoint.is_junction:
        raise RuntimeError("Town04 curve route unavailable")
    old_settings = world.get_settings()
    old_weather = world.get_weather()
    actor = None
    sensors = []
    rows = []
    bytes_used = 0
    run_root.mkdir(parents=True)
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        world.set_weather(getattr(carla.WeatherParameters, weather))
        vehicle_bp = world.get_blueprint_library().find("vehicle.audi.a2")
        pose = waypoint.transform
        pose.location.z += 0.2
        actor = world.try_spawn_actor(vehicle_bp, pose)
        if actor is None:
            raise RuntimeError("vehicle spawn failed")
        actor.set_simulate_physics(True)
        mount = carla.Transform(
            carla.Location(x=CAMERA["mount_x_m"], y=CAMERA["mount_y_m"],
                           z=CAMERA["mount_z_m"]),
            carla.Rotation(pitch=CAMERA["mount_pitch_deg"]),
        )
        queues = {}
        for name, blueprint_id in (("rgb", "sensor.camera.rgb"),
                                   ("semantic", "sensor.camera.semantic_segmentation"),
                                   ("depth", "sensor.camera.depth")):
            blueprint = world.get_blueprint_library().find(blueprint_id)
            blueprint.set_attribute("image_size_x", str(CAMERA["width"]))
            blueprint.set_attribute("image_size_y", str(CAMERA["height"]))
            blueprint.set_attribute("fov", str(CAMERA["fov_deg"]))
            blueprint.set_attribute("sensor_tick", "0.0")
            sensor = world.spawn_actor(blueprint, mount, attach_to=actor)
            queue = Queue()
            sensor.listen(queue.put)
            sensors.append(sensor)
            queues[name] = queue
        for _ in range(8):
            actor.apply_control(carla.VehicleControl(brake=1.0))
            tick = world.tick()
            for queue in queues.values():
                matched_frame(queue, tick)
        for index in range(frames):
            if time.monotonic() - started >= max_seconds:
                raise RuntimeError("DYNAMIC_TIME_CAP_REACHED")
            pos = actor.get_location()
            on_road = road_map.get_waypoint(pos, project_to_road=True,
                                            lane_type=carla.LaneType.Driving)
            if on_road is None or on_road.road_id != road_id:
                raise RuntimeError(f"vehicle left reference road at index {index}")
            reference = road_map.get_waypoint_xodr(road_id, -1, on_road.s)
            if reference is None:
                raise RuntimeError(f"reference lane unavailable at index {index}")
            velocity = actor.get_velocity()
            speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            actor.apply_control(target_control(carla, actor, reference, side=side,
                                               maneuver=maneuver, frame=index,
                                                speed=speed, seed=seed))
            tick = world.tick()
            images = {name: matched_frame(queue, tick) for name, queue in queues.items()}
            width, height = images["rgb"].width, images["rgb"].height
            if any((image.frame, image.width, image.height) != (tick, width, height)
                   for image in images.values()):
                raise RuntimeError(f"sensor frame/resolution mismatch at index {index}")
            mask = decode_roadline_mask(images["semantic"].raw_data, width, height)
            tags = (decode_semantic_tags(images["semantic"].raw_data, width, height)
                    if save_semantic_tags else None)
            depth = decode_depth_m(images["depth"].raw_data, width, height)
            rgb = _bgra(images["rgb"].raw_data, width, height)[:, :, :3][:, :, ::-1]
            sample = f"{episode_id}__{index:03d}"
            image_path = run_root / (sample + "_rgb.png")
            mask_path = run_root / (sample + "_roadline_mask.png")
            depth_path = run_root / (sample + "_depth.npz")
            Image.fromarray(rgb).save(image_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            np.savez_compressed(depth_path, depth_m=depth.astype(np.float32))
            files = (image_path, mask_path, depth_path)
            if tags is not None:
                tags_path = run_root / (sample + "_semantic_tags.png")
                Image.fromarray(tags).save(tags_path)
                files += (tags_path,)
            bytes_used += sum(path.stat().st_size for path in files)
            if bytes_used > max_bytes:
                raise RuntimeError("DYNAMIC_DISK_CAP_REACHED")
            vehicle_pose = actor.get_transform()
            camera_pose = sensors[0].get_transform()
            rows.append({
                "sample_id": sample, "episode_id": episode_id, "frame_index": index,
                "carla_frame": tick, "timestamp_ns": round(images["rgb"].timestamp * 1e9),
                "scenario": "curve", "side": side, "maneuver": maneuver,
                "speed_mps": speed, "reference_s_m": reference.s,
                "reference_marking_metadata_not_gt": {
                    "left": marking(reference.left_lane_marking),
                    "right": marking(reference.right_lane_marking)},
                "vehicle_pose_world": {
                    "location": [vehicle_pose.location.x, vehicle_pose.location.y,
                                 vehicle_pose.location.z],
                    "rotation": [vehicle_pose.rotation.pitch, vehicle_pose.rotation.yaw,
                                 vehicle_pose.rotation.roll]},
                "camera_inverse_matrix": camera_pose.get_inverse_matrix(),
                "camera_world_transform": {
                    "location": [camera_pose.location.x, camera_pose.location.y,
                                 camera_pose.location.z],
                    "rotation": [camera_pose.rotation.pitch, camera_pose.rotation.yaw,
                                 camera_pose.rotation.roll]},
                **summarize_mask_depth(mask, depth),
                "files": {path.name: _sha(path) for path in files},
            })
        report = {
            "schema": ("quan-carla-roadline-depth-dynamic-v2" if save_semantic_tags
                       else "quan-carla-roadline-depth-dynamic-v1"),
            "status": "CAPTURE_COMPLETE" if len(rows) == frames else "INCOMPLETE",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "claim_scope": f"{map_name} CARLA scene sensor only; no independent road GT",
            "map": road_map.name, "carla_version": client.get_server_version(),
            "route": {"road_id": road_id, "lane_id": -1, "station_m": station_m},
            "weather": weather,
            "episode_id": episode_id, "seed": seed,
            "control_variant": f"pilot_seed_{seed}", "fixed_delta_seconds": 0.1,
            "camera": CAMERA, "semantic_tag": {
                "value": ROADLINE_TAG, "name": "RoadLine", "source": SENSOR_DOC},
            "full_semantic_tags_evaluator_only": save_semantic_tags,
            "frame_count": len(rows), "image_bytes": bytes_used,
            "elapsed_seconds": time.monotonic() - started,
            "rows": rows, "warning_enabled": False,
        }
        (run_root / "capture_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except Exception as error:
        (run_root / "capture_incomplete.json").write_text(json.dumps({
            "status": "INCOMPLETE", "error_type": type(error).__name__,
            "error": str(error), "frames_saved": len(rows), "image_bytes": bytes_used,
            "elapsed_seconds": time.monotonic() - started}, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        for sensor in sensors:
            sensor.stop()
            sensor.destroy()
        if actor is not None:
            actor.destroy()
        world.set_weather(old_weather)
        world.apply_settings(old_settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2003)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--maneuver", choices=("stay", "cross"), default="cross")
    parser.add_argument("--max-bytes", type=int, default=500_000_000)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--save-semantic-tags", action="store_true")
    parser.add_argument("--map-name", choices=("Town04_Opt", "Town05_Opt"), default=MAP_NAME)
    parser.add_argument("--road-id", type=int, default=ROAD_ID)
    parser.add_argument("--station-m", type=float, default=STATION_M)
    parser.add_argument("--weather", choices=("ClearNoon", "SoftRainSunset"),
                        default="ClearNoon")
    parser.add_argument("--seed", type=int, default=201)
    args = parser.parse_args()
    result = capture(args.run_root, host=args.host, port=args.port, frames=args.frames,
                     side=args.side, maneuver=args.maneuver,
                      max_bytes=args.max_bytes, max_seconds=args.max_seconds,
                      save_semantic_tags=args.save_semantic_tags,
                     map_name=args.map_name, road_id=args.road_id,
                     station_m=args.station_m, weather=args.weather, seed=args.seed)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "image_bytes": result["image_bytes"]}))
    return 0 if result["status"] == "CAPTURE_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
