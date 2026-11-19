"""Small CARLA-only probe of rendered RoadLine tags paired with depth and RGB.

This is a second *simulator sensor* for paint visibility, not independent road
ground truth, physical calibration, or evidence for an APK warning.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import time

import numpy as np

from scripts.capture_quan_carla_continuous_pilot import CAMERA


ROADLINE_TAG = 24  # CARLA 0.9.16 ref_sensors, raw semantic tag in red channel.
SENSOR_DOC = "https://carla.readthedocs.io/en/0.9.16/ref_sensors/"


def _bgra(raw: bytes, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0 or len(raw) != width * height * 4:
        raise ValueError("raw image byte count/dimensions mismatch")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)


def decode_roadline_mask(raw: bytes, width: int, height: int) -> np.ndarray:
    return _bgra(raw, width, height)[:, :, 2] == ROADLINE_TAG


def decode_depth_m(raw: bytes, width: int, height: int) -> np.ndarray:
    bgra = _bgra(raw, width, height)
    red, green, blue = (bgra[:, :, i].astype(np.uint32) for i in (2, 1, 0))
    return 1000.0 * (red + 256 * green + 65536 * blue) / 16777215.0


def matched_frame(queue: Queue, target: int):
    while True:
        try:
            image = queue.get(timeout=20)
        except Empty as error:
            raise RuntimeError(f"sensor timeout at frame {target}") from error
        if image.frame == target:
            return image
        if image.frame > target:
            raise RuntimeError(f"sensor skipped frame {target}: got {image.frame}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(run_root: Path, *, host: str, port: int, map_name: str, road_id: int,
          station_m: float, frames: int, max_bytes: int, max_seconds: int) -> dict:
    import carla
    from PIL import Image

    if run_root.exists():
        raise RuntimeError(f"run root already exists: {run_root}")
    if min(frames, max_bytes, max_seconds) <= 0 or frames > 10:
        raise ValueError("invalid probe caps: 1..10 frames and positive bytes/time")
    started = time.monotonic()
    client = carla.Client(host, port)
    client.set_timeout(30)
    if client.get_server_version() != "0.9.16":
        raise RuntimeError("CARLA server must be 0.9.16")
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith("/" + map_name):
        raise RuntimeError(f"expected {map_name}, got {road_map.name}")
    waypoint = road_map.get_waypoint_xodr(road_id, -1, station_m)
    if waypoint is None or waypoint.is_junction:
        raise RuntimeError("probe route unavailable or at junction")
    pose = waypoint.transform
    forward = pose.get_forward_vector()
    camera_transform = carla.Transform(
        carla.Location(x=pose.location.x + CAMERA["mount_x_m"] * forward.x,
                       y=pose.location.y + CAMERA["mount_x_m"] * forward.y,
                       z=pose.location.z + CAMERA["mount_z_m"]),
        carla.Rotation(pitch=pose.rotation.pitch + CAMERA["mount_pitch_deg"],
                       yaw=pose.rotation.yaw, roll=pose.rotation.roll),
    )
    old_settings = world.get_settings()
    sensors = []
    rows = []
    run_root.mkdir(parents=True)
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        queues = {}
        for name, blueprint_id in (("rgb", "sensor.camera.rgb"),
                                   ("semantic", "sensor.camera.semantic_segmentation"),
                                   ("depth", "sensor.camera.depth")):
            blueprint = world.get_blueprint_library().find(blueprint_id)
            blueprint.set_attribute("image_size_x", str(CAMERA["width"]))
            blueprint.set_attribute("image_size_y", str(CAMERA["height"]))
            blueprint.set_attribute("fov", str(CAMERA["fov_deg"]))
            blueprint.set_attribute("sensor_tick", "0.0")
            sensor = world.spawn_actor(blueprint, camera_transform)
            queue = Queue()
            sensor.listen(queue.put)
            sensors.append(sensor)
            queues[name] = queue
        for index in range(frames + 2):
            if time.monotonic() - started > max_seconds:
                raise RuntimeError("PROBE_TIME_CAP_REACHED")
            tick = world.tick()
            images = {name: matched_frame(queue, tick) for name, queue in queues.items()}
            if index < 2:
                continue
            frame_id = index - 2
            width, height = images["rgb"].width, images["rgb"].height
            if any((image.width, image.height, image.frame) != (width, height, tick)
                   for image in images.values()):
                raise RuntimeError("sensor resolution/frame mismatch")
            mask = decode_roadline_mask(images["semantic"].raw_data, width, height)
            depth = decode_depth_m(images["depth"].raw_data, width, height)
            rgb = _bgra(images["rgb"].raw_data, width, height)[:, :, :3][:, :, ::-1]
            rgb_path = run_root / f"{frame_id:02d}_rgb.png"
            mask_path = run_root / f"{frame_id:02d}_roadline_mask.png"
            depth_path = run_root / f"{frame_id:02d}_depth.npz"
            overlay_path = run_root / f"{frame_id:02d}_overlay.png"
            Image.fromarray(rgb).save(rgb_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            np.savez_compressed(depth_path, depth_m=depth.astype(np.float32))
            overlay = rgb.copy()
            overlay[mask] = (np.array([255, 0, 255], dtype=np.uint16) +
                             overlay[mask].astype(np.uint16)) // 2
            Image.fromarray(overlay).save(overlay_path)
            files = (rgb_path, mask_path, depth_path, overlay_path)
            rows.append({"carla_frame": tick, "timestamp_s": images["rgb"].timestamp,
                         "roadline_pixels": int(mask.sum()),
                         "roadline_near_pixels": int(mask[2 * height // 3:].sum()),
                         "roadline_mid_pixels": int(mask[height // 3:2 * height // 3].sum()),
                         "roadline_far_pixels": int(mask[:height // 3].sum()),
                         "files": {path.name: _sha(path) for path in files}})
            if sum(path.stat().st_size for path in run_root.iterdir() if path.is_file()) > max_bytes:
                raise RuntimeError("PROBE_DISK_CAP_REACHED")
        report = {
            "schema": "quan-carla-roadline-depth-probe-v1",
            "status": "PROBE_COMPLETE" if any(r["roadline_pixels"] for r in rows) else "NO_ROADLINE_TAG",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "claim_scope": "CARLA-only rendered-paint diagnostic, not independent physical GT",
            "map": road_map.name, "carla_version": client.get_server_version(),
            "route": {"road_id": road_id, "lane_id": -1, "station_m": station_m},
            "camera": CAMERA, "camera_transform_world": {
                "location": [camera_transform.location.x, camera_transform.location.y,
                             camera_transform.location.z],
                "rotation": [camera_transform.rotation.pitch, camera_transform.rotation.yaw,
                             camera_transform.rotation.roll]},
            "semantic_tag": {"value": ROADLINE_TAG, "name": "RoadLine", "source": SENSOR_DOC},
            "frame_count": len(rows), "rows": rows,
            "elapsed_seconds": time.monotonic() - started,
            "warning_enabled": False,
        }
        (run_root / "probe_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except Exception as error:
        (run_root / "probe_incomplete.json").write_text(json.dumps({
            "status": "INCOMPLETE", "error_type": type(error).__name__,
            "error": str(error), "frames_saved": len(rows),
            "elapsed_seconds": time.monotonic() - started}, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        for sensor in sensors:
            sensor.stop()
            sensor.destroy()
        world.apply_settings(old_settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2003)
    parser.add_argument("--map-name", default="Town04_Opt")
    parser.add_argument("--road-id", type=int, default=5)
    parser.add_argument("--station-m", type=float, default=15.0)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--max-bytes", type=int, default=500_000_000)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args()
    report = probe(args.run_root, host=args.host, port=args.port, map_name=args.map_name,
                   road_id=args.road_id, station_m=args.station_m, frames=args.frames,
                   max_bytes=args.max_bytes, max_seconds=args.max_seconds)
    print(json.dumps({"status": report["status"], "frame_count": report["frame_count"],
                      "roadline_pixels": sum(row["roadline_pixels"] for row in report["rows"])}))
    return 0 if report["status"] == "PROBE_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
