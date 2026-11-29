"""Capture frozen CARLA lane-position frames and raw OpenDRIVE geometry.

Run with the separate CARLA client Python environment. This command does not
compute metrics or alter the frozen protocol/manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signed_center_right_m(side: str, lane_width_m: float, bbox_half_width_m: float,
                          bbox_center_right_m: float, target_intrusion_m: float) -> float:
    """CARLA-local rightward ego-center displacement for a signed intrusion."""
    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    if lane_width_m <= 0 or bbox_half_width_m <= 0:
        raise ValueError("lane and footprint widths must be positive")
    if side == "left":
        return -(lane_width_m / 2 - bbox_half_width_m + bbox_center_right_m + target_intrusion_m)
    return lane_width_m / 2 - bbox_half_width_m - bbox_center_right_m + target_intrusion_m


def world_right(yaw_deg: float) -> tuple[float, float]:
    yaw = math.radians(yaw_deg)
    return -math.sin(yaw), math.cos(yaw)


def transform_point(matrix: list[list[float]], point: Any) -> tuple[float, float, float]:
    vector = (point.x, point.y, point.z, 1.0)
    return tuple(sum(matrix[i][j] * vector[j] for j in range(4)) for i in range(3))


def boundary_world_points(carla: Any, road_map: Any, waypoint: Any, side: str,
                          *, distances: tuple[float, ...] = (-5.0, -2.5, 0.0, 2.5, 5.0, 7.5)) -> list[Any]:
    """Sample OpenDRIVE centerline, then offset by its lane width at each sample."""
    points = []
    for distance in distances:
        sample = road_map.get_waypoint_xodr(waypoint.road_id, waypoint.lane_id, waypoint.s + distance)
        if sample is None:
            continue
        location = sample.transform.location
        rx, ry = world_right(sample.transform.rotation.yaw)
        sign = -1.0 if side == "left" else 1.0
        points.append(carla.Location(
            x=location.x + sign * rx * sample.lane_width / 2,
            y=location.y + sign * ry * sample.lane_width / 2,
            z=location.z,
        ))
    if len(points) < 3:
        raise RuntimeError(f"insufficient OpenDRIVE boundary points for {waypoint.road_id}/{waypoint.s}")
    return points


def camera_image_for_tick(world: Any, image_queue: Queue, timeout_s: float = 30.0) -> Any:
    frame = world.tick()
    while True:
        try:
            image = image_queue.get(timeout=timeout_s)
        except Empty as error:
            raise RuntimeError(f"camera frame timeout after CARLA tick {frame}") from error
        if image.frame == frame:
            return image
        if image.frame > frame:
            raise RuntimeError(f"camera frame skipped: expected {frame}, got {image.frame}")


def capture(run_root: Path, host: str, port: int) -> dict[str, Any]:
    import carla  # installed only in the external CARLA client environment

    manifest = json.loads((run_root / "manifest.json").read_text(encoding="utf-8"))
    scenario_path = run_root / "manifests/scenarios.json"
    camera_path = run_root / "config/camera.json"
    vehicle_path = run_root / "config/vehicle.json"
    for path, expected in (
        (scenario_path, manifest["scenario_manifest_sha256"]),
        (camera_path, manifest["calibration_hash"]),
        (vehicle_path, manifest["vehicle_profile_sha256"]),
    ):
        if sha256(path) != expected:
            raise RuntimeError(f"frozen manifest hash mismatch: {path}")
    protocol = json.loads(scenario_path.read_text(encoding="utf-8"))
    camera_cfg = json.loads(camera_path.read_text(encoding="utf-8"))
    vehicle_cfg = json.loads(vehicle_path.read_text(encoding="utf-8"))
    client = carla.Client(host, port)
    client.set_timeout(90.0)
    if client.get_server_version() != manifest["carla_version"]:
        raise RuntimeError("CARLA server version differs from frozen manifest")
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith("/" + manifest["map"]):
        raise RuntimeError(f"CARLA map mismatch: {road_map.name}")
    original_settings = world.get_settings()
    vehicle = camera = None
    captured = resumed = 0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = manifest["fixed_delta_seconds"]
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        blueprint = world.get_blueprint_library().find(vehicle_cfg["blueprint"])
        first = protocol["routes"][0]
        first_wp = road_map.get_waypoint_xodr(first["road_id"], first["lane_id"], first["s_m"][0])
        if first_wp is None:
            raise RuntimeError("first frozen route waypoint not found")
        spawn = first_wp.transform
        spawn.location.z += 0.05
        vehicle = world.try_spawn_actor(blueprint, spawn)
        if vehicle is None:
            raise RuntimeError("ego vehicle spawn failed")
        vehicle.set_simulate_physics(False)
        bbox = vehicle.bounding_box
        for field, actual, expected in (
            ("bbox_extent_x_m", bbox.extent.x, vehicle_cfg["bbox_extent_x_m"]),
            ("bbox_extent_y_m", bbox.extent.y, vehicle_cfg["bbox_extent_y_m"]),
            ("bbox_location_x_m", bbox.location.x, vehicle_cfg["bbox_location_x_m"]),
            ("bbox_location_y_m", bbox.location.y, vehicle_cfg["bbox_location_y_m"]),
        ):
            if abs(actual - expected) > 0.001:
                raise RuntimeError(f"vehicle profile changed: {field}: {actual} vs {expected}")
        camera_bp = world.get_blueprint_library().find(camera_cfg["sensor"])
        camera_bp.set_attribute("image_size_x", str(camera_cfg["image_width"]))
        camera_bp.set_attribute("image_size_y", str(camera_cfg["image_height"]))
        camera_bp.set_attribute("fov", str(camera_cfg["fov_deg"]))
        camera_bp.set_attribute("sensor_tick", "0.0")
        mount = carla.Transform(
            carla.Location(x=camera_cfg["mount_x_m"], y=camera_cfg["mount_y_m"], z=camera_cfg["mount_z_m"]),
            carla.Rotation(pitch=camera_cfg["mount_pitch_deg_carla"], yaw=camera_cfg["mount_yaw_deg"],
                           roll=camera_cfg["mount_roll_deg"]),
        )
        camera = world.spawn_actor(camera_bp, mount, attach_to=vehicle)
        image_queue: Queue = Queue()
        camera.listen(image_queue.put)
        camera_image_for_tick(world, image_queue)
        for route in protocol["routes"]:
            for target_cm in protocol["offsets_cm"]:
                for side in protocol["sides"]:
                    for episode, station in enumerate(route["s_m"]):
                        wp = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], station)
                        if wp is None or wp.lane_width <= 0:
                            raise RuntimeError(f"frozen waypoint unavailable: {route['scenario']} s={station}")
                        left_world = boundary_world_points(carla, road_map, wp, "left")
                        right_world = boundary_world_points(carla, road_map, wp, "right")
                        dense_left_world = dense_right_world = None
                        if protocol.get("split_role") == "development":
                            dense_distances = tuple(index / 4 for index in range(-32, 49))
                            dense_left_world = boundary_world_points(
                                carla, road_map, wp, "left", distances=dense_distances)
                            dense_right_world = boundary_world_points(
                                carla, road_map, wp, "right", distances=dense_distances)
                        for frame_index in range(protocol["frames_per_episode"]):
                            offset_cm = target_cm + (frame_index - 1) * protocol["frame_step_lateral_cm"]
                            sample_id = f"{route['scenario']}__{side}__{target_cm:+04d}cm__e{episode}__f{frame_index}"
                            image_path = run_root / "ground_truth/images" / f"{sample_id}.png"
                            record_path = run_root / "ground_truth/records" / f"{sample_id}.json"
                            if image_path.is_file() and record_path.is_file():
                                old = json.loads(record_path.read_text(encoding="utf-8"))
                                if old.get("image_sha256") != sha256(image_path):
                                    raise RuntimeError(f"existing captured image hash mismatch: {sample_id}")
                                resumed += 1
                                continue
                            if image_path.exists() or record_path.exists():
                                raise RuntimeError(f"partial sample exists; no overwrite: {sample_id}")
                            transform = wp.transform
                            right_m = signed_center_right_m(
                                side, wp.lane_width, bbox.extent.y, bbox.location.y, offset_cm / 100.0)
                            rx, ry = world_right(transform.rotation.yaw)
                            transform.location.x += rx * right_m
                            transform.location.y += ry * right_m
                            transform.location.z += 0.05
                            vehicle.set_transform(transform)
                            # The first tick allows the attached camera to settle after teleport.
                            camera_image_for_tick(world, image_queue)
                            image = camera_image_for_tick(world, image_queue)
                            actor_transform = vehicle.get_transform()
                            inverse = actor_transform.get_inverse_matrix()
                            camera_transform = camera.get_transform()
                            camera_inverse = camera_transform.get_inverse_matrix()
                            left_vehicle = [transform_point(inverse, p) for p in left_world]
                            right_vehicle = [transform_point(inverse, p) for p in right_world]
                            corners = []
                            for x in (-bbox.extent.x, bbox.extent.x):
                                for y in (-bbox.extent.y, bbox.extent.y):
                                    corners.append((x + bbox.location.x, -(y + bbox.location.y)))
                            record = {
                                "sample_id": sample_id, "scenario": route["scenario"], "side": side,
                                "target_offset_cm": target_cm, "actual_frame_offset_cm": offset_cm,
                                "episode": episode, "frame_index": frame_index, "seed": protocol["seeds"][episode],
                                "carla_frame": image.frame, "timestamp_seconds": image.timestamp,
                                "map": road_map.name, "road_id": wp.road_id, "lane_id": wp.lane_id,
                                "station_s_m": wp.s, "lane_width_m": wp.lane_width,
                                "ego_transform": {"location": [actor_transform.location.x, actor_transform.location.y,
                                                                actor_transform.location.z],
                                                  "rotation": [actor_transform.rotation.pitch, actor_transform.rotation.yaw,
                                                               actor_transform.rotation.roll]},
                                "vehicle_bbox": {"location": [bbox.location.x, bbox.location.y, bbox.location.z],
                                                 "extent": [bbox.extent.x, bbox.extent.y, bbox.extent.z]},
                                "camera_transform": {"location": [camera_transform.location.x, camera_transform.location.y,
                                                                   camera_transform.location.z],
                                                     "rotation": [camera_transform.rotation.pitch, camera_transform.rotation.yaw,
                                                                  camera_transform.rotation.roll]},
                                "camera_inverse_matrix": camera_inverse,
                                "left_boundary_vehicle_points_m": left_vehicle,
                                "right_boundary_vehicle_points_m": right_vehicle,
                                "left_boundary_world_points_m": [[p.x, p.y, p.z] for p in left_world],
                                "right_boundary_world_points_m": [[p.x, p.y, p.z] for p in right_world],
                                "ego_footprint_vehicle_m": corners,
                                "ground_truth_source": "CARLA OpenDRIVE waypoint, lane width, actor transform, vehicle bounding box",
                            }
                            if dense_left_world is not None and dense_right_world is not None:
                                record["split_role"] = "development"
                                record["dense_left_boundary_vehicle_points_m"] = [
                                    transform_point(inverse, p) for p in dense_left_world]
                                record["dense_right_boundary_vehicle_points_m"] = [
                                    transform_point(inverse, p) for p in dense_right_world]
                                record["dense_left_boundary_world_points_m"] = [
                                    [p.x, p.y, p.z] for p in dense_left_world]
                                record["dense_right_boundary_world_points_m"] = [
                                    [p.x, p.y, p.z] for p in dense_right_world]
                            image_path.parent.mkdir(parents=True, exist_ok=True)
                            record_path.parent.mkdir(parents=True, exist_ok=True)
                            image.save_to_disk(str(image_path))
                            record["image_path"] = str(image_path)
                            record["image_sha256"] = sha256(image_path)
                            record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                            captured += 1
        observed = captured + resumed
        if observed != protocol["sample_count_expected"]:
            raise RuntimeError(f"capture coverage {observed}/{protocol['sample_count_expected']}")
        return {"status": "capture_complete", "captured": captured, "resumed": resumed,
                "observed": observed, "expected": protocol["sample_count_expected"],
                "map": road_map.name, "carla_version": client.get_server_version(),
                "synchronous_mode": True, "fixed_delta_seconds": settings.fixed_delta_seconds}
    finally:
        if camera is not None:
            camera.stop()
            camera.destroy()
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()
    result = capture(args.run_root, args.host, args.port)
    target = args.run_root / "ground_truth/capture_summary.json"
    if target.exists():
        raise RuntimeError(f"capture summary already exists: {target}")
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
