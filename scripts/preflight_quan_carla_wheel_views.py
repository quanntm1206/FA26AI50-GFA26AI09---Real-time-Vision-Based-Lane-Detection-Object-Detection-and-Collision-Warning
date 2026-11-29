"""Capture locked Town04 pose snapshots for third-view *visibility* review only.

Recorded poses are deliberately replayed here; these frames must never be used
as continuous crossing evidence or predictor training labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue

import cv2
import numpy as np

FRAMES = (20, 32, 40, 48, 60, 72)
SIDES = ("left", "right")
VIEWS = {
    "side_near": (0.5, 3.0, 4.0, -50.0, 90.0),
    "front_oblique": (2.4, 2.4, 1.3, -17.0, 140.0),
    "rear_oblique": (-2.4, 2.4, 1.3, -17.0, 40.0),
}
CONTACT_VIEWS = {
    "front_wheel_side_low": (1.4, 2.2, 1.5, -28.0, 90.0),
    "front_wheel_side_high": (1.4, 2.8, 2.2, -43.0, 90.0),
    "front_wheel_forward": (2.5, 2.2, 1.5, -25.0, 140.0),
}
CURVE_LEFT_FRAMES = (12, 24, 26, 29, 30, 32, 42, 43, 48, 54)


def decode_semantic_tags(raw: bytes, width: int, height: int) -> np.ndarray:
    if len(raw) != width * height * 4:
        raise ValueError("raw semantic byte count mismatch")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[:, :, 2].copy()


def decode_roadline_mask(raw: bytes, width: int, height: int) -> np.ndarray:
    return decode_semantic_tags(raw, width, height) == 24


def decode_depth_m(raw: bytes, width: int, height: int) -> np.ndarray:
    if len(raw) != width * height * 4:
        raise ValueError("raw depth byte count mismatch")
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    red, green, blue = (bgra[:, :, i].astype(np.uint32) for i in (2, 1, 0))
    return 1000.0 * (red + 256 * green + 65536 * blue) / 16777215.0


def selected_ids() -> list[str]:
    return [f"development__straight__{side}__cross_return__s301__f{frame:03d}"
            for side in SIDES for frame in FRAMES]


def curve_left_contact_ids() -> list[str]:
    return [f"development__curve__left__cross_return__s301__f{frame:03d}"
            for frame in CURVE_LEFT_FRAMES]


def mount(carla, side: str, view: str, *, views: dict | None = None):
    views = VIEWS if views is None else views
    if side not in SIDES or view not in views:
        raise ValueError("invalid side/view")
    x, y, z, pitch, yaw = views[view]
    sign = -1 if side == "left" else 1
    return carla.Transform(carla.Location(x=x, y=sign * y, z=z),
                           carla.Rotation(pitch=pitch, yaw=-sign * yaw))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(source: Path, output: Path, *, host: str, port: int,
            sensor_suite: bool = False, contact_sweep: bool = False) -> dict:
    import carla

    if output.exists():
        raise FileExistsError(output)
    records = {}
    ids = curve_left_contact_ids() if contact_sweep else selected_ids()
    views = CONTACT_VIEWS if contact_sweep else VIEWS
    sides = ("left",) if contact_sweep else SIDES
    for sample_id in ids:
        path = source / "sealed_oracle" / f"{sample_id}.json"
        records[sample_id] = json.loads(path.read_text(encoding="utf-8"))
    client = carla.Client(host, port)
    client.set_timeout(90)
    world = client.get_world()
    if not world.get_map().name.endswith("/Town04_Opt"):
        raise RuntimeError("preflight requires Town04_Opt")
    old_settings = world.get_settings()
    output.mkdir(parents=True)
    actor = None
    sensors = []
    rows = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        actor_bp = world.get_blueprint_library().find("vehicle.audi.a2")
        first = records[ids[0]]["vehicle_pose"]
        loc = first["location"]
        actor = world.try_spawn_actor(actor_bp, carla.Transform(
            carla.Location(x=loc[0], y=loc[1], z=loc[2] + 1.0)))
        if actor is None:
            raise RuntimeError("vehicle spawn failed")
        actor.set_simulate_physics(False)
        for side in sides:
            for view in views:
                queues = {}
                kinds = ("rgb", "semantic", "depth") if sensor_suite else ("rgb",)
                for kind in kinds:
                    bp = world.get_blueprint_library().find(
                        "sensor.camera." + ("semantic_segmentation" if kind == "semantic" else kind))
                    for name, value in (("image_size_x", 1024), ("image_size_y", 768),
                                        ("fov", 90), ("sensor_tick", 0.0)):
                        bp.set_attribute(name, str(value))
                    sensor = world.spawn_actor(bp, mount(carla, side, view, views=views), attach_to=actor)
                    queue: Queue = Queue()
                    sensor.listen(queue.put)
                    sensors.append(sensor)
                    queues[kind] = queue
                # CARLA's first semantic frame after sensor spawn can omit the
                # attached vehicle even when RGB is already rendered. Warm up
                # every sensor before accepting a preflight sample.
                for _ in range(8):
                    warm_frame = world.tick()
                    for kind, queue in queues.items():
                        while True:
                            image = queue.get(timeout=30)
                            if image.frame == warm_frame:
                                break
                            if image.frame > warm_frame:
                                raise RuntimeError(f"{kind} skipped warm-up frame")
                for sample_id in ids:
                    if f"__{side}__" not in sample_id:
                        continue
                    pose = records[sample_id]["vehicle_pose"]
                    actor.set_transform(carla.Transform(
                        carla.Location(*pose["location"]), carla.Rotation(*pose["rotation"])))
                    for _ in range(2):
                        frame = world.tick()
                        images = {}
                        for kind, queue in queues.items():
                            while True:
                                try:
                                    image = queue.get(timeout=30)
                                except Empty as exc:
                                    raise RuntimeError(f"{kind} timeout at {frame}") from exc
                                if image.frame == frame:
                                    images[kind] = image
                                    break
                                if image.frame > frame:
                                    raise RuntimeError(f"{kind} skipped frame")
                        if len({(image.frame, image.timestamp, image.width, image.height)
                                for image in images.values()}) != 1:
                            raise RuntimeError("sensor frame/timestamp/resolution mismatch")
                    path = output / "images" / f"{view}__{sample_id}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    images["rgb"].save_to_disk(str(path))
                    row = {"sample_id": sample_id, "side": side, "view": view,
                           "image": str(path), "sha256": sha256(path),
                           "carla_frame": images["rgb"].frame,
                           "timestamp_ns": round(images["rgb"].timestamp * 1e9)}
                    if sensor_suite:
                        mask = decode_roadline_mask(images["semantic"].raw_data, 1024, 768)
                        tags = decode_semantic_tags(images["semantic"].raw_data, 1024, 768)
                        depth = decode_depth_m(images["depth"].raw_data, 1024, 768)
                        if not np.any(tags == 14):
                            raise RuntimeError(f"semantic CAR pixels missing: {sample_id} {view}")
                        mask_path = output / "semantic" / f"{view}__{sample_id}.png"
                        tags_path = output / "semantic_tags" / f"{view}__{sample_id}.png"
                        depth_path = output / "depth" / f"{view}__{sample_id}.npz"
                        mask_path.parent.mkdir(parents=True, exist_ok=True)
                        tags_path.parent.mkdir(parents=True, exist_ok=True)
                        depth_path.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255):
                            raise RuntimeError(f"cannot save semantic mask: {mask_path}")
                        if not cv2.imwrite(str(tags_path), tags):
                            raise RuntimeError(f"cannot save semantic tags: {tags_path}")
                        np.savez_compressed(depth_path, depth_m=depth.astype(np.float32))
                        row.update({"roadline_mask": str(mask_path), "roadline_mask_sha256": sha256(mask_path),
                                    "roadline_pixels": int(mask.sum()), "depth": str(depth_path),
                                    "semantic_tags": str(tags_path), "semantic_tags_sha256": sha256(tags_path),
                                    "depth_sha256": sha256(depth_path),
                                    "roadline_depth_median_m": (float(np.median(depth[mask])) if mask.any() else None),
                                    "simulator_assisted": True})
                    rows.append(row)
                for sensor in sensors:
                    sensor.stop()
                    sensor.destroy()
                sensors.clear()
    finally:
        for sensor in sensors:
            sensor.stop()
            sensor.destroy()
        if actor is not None:
            actor.destroy()
        world.apply_settings(old_settings)
    report = {"schema": "quan-wheel-view-preflight-v1", "status": "captured_unreviewed",
              "claim_scope": "Town04 pose snapshots for view visibility only; not continuous evidence",
              "simulator_assisted": sensor_suite, "warnings_enabled": False,
              "source": str(source), "rows": rows,
              "contact_sweep": contact_sweep,
              "view_mounts": views,
              "sample_ids": ids}
    (output / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2002)
    parser.add_argument("--sensor-suite", action="store_true")
    parser.add_argument("--curve-left-contact-sweep", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"status": capture(args.source, args.output,
                                         host=args.host, port=args.port,
                                         sensor_suite=args.sensor_suite,
                                         contact_sweep=args.curve_left_contact_sweep)["status"]}))


if __name__ == "__main__":
    main()
