"""Continuous physics/control capture for near-wheel crossing labels (Phase C) and Town05 evaluation (Phase E).

Per frame (synchronous, one world.tick): onboard RGB (predictor input), label-camera RGB + semantic (label tool only),
and sealed oracle geometry (pose, wheel-contact world point, reference boundary) written to sealed_oracle/ which the
labeler never reads. Control law, lateral goals and route handling are imported from the repo capture script.
Usage: python capture_ch.py --split development|test --run-root <new dir> [--port 2018] [--max-episodes N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"E:\Đồ án\FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance")
sys.path.insert(0, str(REPO))
from scripts.capture_quan_carla_wheel_visual import vehicle_control  # noqa: E402
from scripts.capture_quan_carla_continuous_pilot import marking, world_right  # noqa: E402

PROTOCOL = HERE / "protocol_ch_v5.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def label_mount(cfg: dict, side: str, key: str = "label_camera") -> dict:
    m = dict(cfg[key]["right"])
    if side == "left":
        m["y"], m["yaw"] = -m["y"], -m["yaw"]
    return m


def get_frame(q: Queue, frame: int, kind: str, timeout: float = 30.0):
    while True:
        try:
            img = q.get(timeout=timeout)
        except Empty as exc:
            raise RuntimeError(f"{kind} sensor timeout at frame {frame}") from exc
        if img.frame == frame:
            return img
        if img.frame > frame:
            raise RuntimeError(f"{kind} skipped frame {frame}")


def bgra(img) -> np.ndarray:
    return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)


def oracle_record(carla, actor, road_map, route, side, contact_local) -> dict:
    tf = actor.get_transform()
    contact = tf.transform(carla.Location(*contact_local))
    wp = road_map.get_waypoint(contact, project_to_road=True, lane_type=carla.LaneType.Driving)
    ref = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], wp.s) if wp else None
    rec = {"vehicle_location": [tf.location.x, tf.location.y, tf.location.z],
           "vehicle_rotation": [tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll],
           "contact_world": [contact.x, contact.y, contact.z], "reference_found": ref is not None}
    if ref is not None:
        rx, ry = world_right(ref.transform.rotation.yaw)
        sign = 1.0 if side == "right" else -1.0
        half = ref.lane_width / 2.0
        bx = ref.transform.location.x + sign * half * rx
        by = ref.transform.location.y + sign * half * ry
        # > 0: contact centre is beyond the query-side boundary (geometric crossing)
        d = ((contact.x - bx) * rx + (contact.y - by) * ry) * sign
        mk = ref.right_lane_marking if side == "right" else ref.left_lane_marking
        rec.update(boundary_world=[bx, by], lane_width_m=ref.lane_width, signed_beyond_boundary_m=d,
                   oracle_crossed=d > 0, marking=marking(mk), road_s=ref.s)
    return rec


def capture(split: str, run_root: Path, host: str, port: int, max_episodes: int | None) -> dict:
    import carla

    if run_root.exists():
        raise FileExistsError(f"refusing to overwrite {run_root}")
    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if proto["status"] != "locked_before_capture":
        raise RuntimeError("protocol not locked")
    cfg = proto["capture"]
    map_name = cfg["development_map"] if split == "development" else cfg["test_map"]
    routes = cfg["development_routes"] if split == "development" else cfg["test_routes"]
    seed = cfg["development_seed"] if split == "development" else cfg["test_seed"]
    client = carla.Client(host, port)
    client.set_timeout(120)
    world = client.get_world()
    if not world.get_map().name.endswith("/" + map_name):
        client.set_timeout(300)
        world = client.load_world(map_name)
        client.set_timeout(120)
    if not world.get_map().name.endswith("/" + map_name):
        raise RuntimeError(f"expected {map_name}, got {world.get_map().name}")
    road_map = world.get_map()
    run_root.mkdir(parents=True)
    original = world.get_settings()
    started, bytes_used = time.monotonic(), 0
    episodes = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = cfg["fixed_delta_seconds"]
        world.apply_settings(s)
        world.set_weather(getattr(carla.WeatherParameters, cfg["weather"]))
        lib = world.get_blueprint_library()
        vehicle_bp = lib.find(cfg["vehicle"])
        oc = cfg["onboard_camera"]
        lc = cfg["label_camera"]
        for route in routes:
            for side in cfg["sides"]:
                for maneuver in cfg["maneuvers"]:
                    if max_episodes is not None and len(episodes) >= max_episodes:
                        break
                    ep_id = f"{split}__{route['name']}__{side}__{maneuver}__s{seed}"
                    ep = {"episode_id": ep_id, "route": route["name"], "side": side, "maneuver": maneuver,
                          "frames": [], "status": "started"}
                    ep_dir = run_root / ep_id
                    actor, sensors = None, []
                    try:
                        wp = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], route["station_m"])
                        if wp is None:
                            raise RuntimeError("route waypoint missing")
                        pose = wp.transform
                        pose.location.z += 0.2
                        actor = world.try_spawn_actor(vehicle_bp, pose)
                        if actor is None:
                            raise RuntimeError("vehicle spawn failed")
                        actor.set_simulate_physics(True)

                        def cam(sensor_id, w, h, fov, tf):
                            bp = lib.find(sensor_id)
                            for k, v in (("image_size_x", w), ("image_size_y", h), ("fov", fov), ("sensor_tick", 0.0)):
                                bp.set_attribute(k, str(v))
                            sensor = world.spawn_actor(bp, tf, attach_to=actor)
                            sensors.append(sensor)
                            q: Queue = Queue()
                            sensor.listen(q.put)
                            return q

                        on_tf = carla.Transform(carla.Location(x=oc["x"], y=oc["y"], z=oc["z"]), carla.Rotation(pitch=oc["pitch"]))
                        m = label_mount(cfg, side)
                        lb_tf = carla.Transform(carla.Location(x=m["x"], y=m["y"], z=m["z"]), carla.Rotation(pitch=m["pitch"], yaw=m["yaw"]))
                        mi = label_mount(cfg, side, "label_camera_inner")
                        in_tf = carla.Transform(carla.Location(x=mi["x"], y=mi["y"], z=mi["z"]), carla.Rotation(pitch=mi["pitch"], yaw=mi["yaw"]))
                        mt = label_mount(cfg, side, "label_camera_third")
                        th_tf = carla.Transform(carla.Location(x=mt["x"], y=mt["y"], z=mt["z"]), carla.Rotation(pitch=mt["pitch"], yaw=mt["yaw"]))
                        tc = cfg["label_camera_third"]
                        queues = {"third_rgb": cam("sensor.camera.rgb", tc["width"], tc["height"], tc["fov_deg"], th_tf),
                                  "third_sem": cam("sensor.camera.semantic_segmentation", tc["width"], tc["height"], tc["fov_deg"], th_tf),
                                  "onboard": cam("sensor.camera.rgb", oc["width"], oc["height"], oc["fov_deg"], on_tf),
                                  "inner_rgb": cam("sensor.camera.rgb", lc["width"], lc["height"], lc["fov_deg"], in_tf),
                                  "inner_sem": cam("sensor.camera.semantic_segmentation", lc["width"], lc["height"], lc["fov_deg"], in_tf),
                                  "label_rgb": cam("sensor.camera.rgb", lc["width"], lc["height"], lc["fov_deg"], lb_tf),
                                  "label_sem": cam("sensor.camera.semantic_segmentation", lc["width"], lc["height"], lc["fov_deg"], lb_tf)}
                        for _ in range(8):
                            actor.apply_control(carla.VehicleControl(brake=1.0))
                            f = world.tick()
                            for k, q in queues.items():
                                get_frame(q, f, k)
                        for d in ("onboard", "label_rgb", "label_sem", "inner_rgb", "inner_sem", "third_rgb", "third_sem"):
                            (ep_dir / d).mkdir(parents=True, exist_ok=True)
                        (ep_dir / "sealed_oracle").mkdir(parents=True, exist_ok=True)
                        contact_local = cfg["front_wheel_contact_vehicle_m"][side]
                        for index in range(cfg["frames_per_episode"]):
                            if time.monotonic() - started > cfg["budget"]["max_seconds"]:
                                raise RuntimeError("TIME_BUDGET_REACHED")
                            here = road_map.get_waypoint(actor.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
                            ref = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"], here.s) if here else None
                            control_ref = ref or here
                            v = actor.get_velocity()
                            speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                            actor.apply_control(vehicle_control(carla, actor, control_ref, side=side, maneuver=maneuver,
                                                                frame=index, speed=speed))
                            f = world.tick()
                            imgs = {k: get_frame(q, f, k) for k, q in queues.items()}
                            stamps = {round(i.timestamp * 1e9) for i in imgs.values()}
                            if len(stamps) != 1:
                                raise RuntimeError("sensor timestamp mismatch")
                            stem = f"{index:03d}"
                            paths = {"onboard": ep_dir / "onboard" / f"{stem}.png",
                                     "label_rgb": ep_dir / "label_rgb" / f"{stem}.jpg",
                                     "label_sem": ep_dir / "label_sem" / f"{stem}.png",
                                     "inner_rgb": ep_dir / "inner_rgb" / f"{stem}.jpg",
                                     "inner_sem": ep_dir / "inner_sem" / f"{stem}.png",
                                     "third_rgb": ep_dir / "third_rgb" / f"{stem}.jpg",
                                     "third_sem": ep_dir / "third_sem" / f"{stem}.png"}
                            cv2.imwrite(str(paths["onboard"]), bgra(imgs["onboard"])[:, :, :3])
                            cv2.imwrite(str(paths["label_rgb"]), bgra(imgs["label_rgb"])[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 92])
                            cv2.imwrite(str(paths["label_sem"]), bgra(imgs["label_sem"])[:, :, 2].copy())
                            cv2.imwrite(str(paths["inner_rgb"]), bgra(imgs["inner_rgb"])[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 92])
                            cv2.imwrite(str(paths["inner_sem"]), bgra(imgs["inner_sem"])[:, :, 2].copy())
                            cv2.imwrite(str(paths["third_rgb"]), bgra(imgs["third_rgb"])[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 92])
                            cv2.imwrite(str(paths["third_sem"]), bgra(imgs["third_sem"])[:, :, 2].copy())
                            orc = oracle_record(carla, actor, road_map, route, side, contact_local)
                            (ep_dir / "sealed_oracle" / f"{stem}.json").write_text(json.dumps(orc) + "\n", encoding="utf-8")
                            bytes_used += sum(p.stat().st_size for p in paths.values())
                            if bytes_used > cfg["budget"]["max_bytes"]:
                                raise RuntimeError("BYTE_BUDGET_REACHED")
                            ep["frames"].append({"index": index, "carla_frame": f, "timestamp_ns": stamps.pop(),
                                                 "speed_mps": round(speed, 3),
                                                 "sha256": {k: sha256(p) for k, p in paths.items()},
                                                 "paths": {k: str(p.relative_to(run_root)) for k, p in paths.items()}})
                        ep["status"] = "captured"
                    except Exception as exc:  # record and continue with the next episode
                        ep["status"] = "failed"
                        ep["error"] = f"{type(exc).__name__}: {exc}"[:300]
                        if "BUDGET" in str(exc):
                            episodes.append(ep)
                            raise
                    finally:
                        for sensor in sensors:
                            sensor.stop()
                            sensor.destroy()
                        if actor is not None:
                            actor.destroy()
                        world.tick()
                    episodes.append(ep)
                    print(json.dumps({"episode": ep_id, "status": ep["status"], "frames": len(ep["frames"]),
                                      "error": ep.get("error")}), flush=True)
    finally:
        world.apply_settings(original)
        report = {"schema": "quan-near-wheel-continuous-capture-v4", "split": split, "map": road_map.name,
                  "protocol_sha256": sha256(PROTOCOL), "created_utc": datetime.now(timezone.utc).isoformat(),
                  "seed": seed, "episodes": episodes, "bytes": bytes_used,
                  "elapsed_s": round(time.monotonic() - started, 1), "warning": "OFF",
                  "sealed_oracle_note": "sealed_oracle/ must not be read before labels are locked"}
        (run_root / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("development", "test"), required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2018)
    ap.add_argument("--max-episodes", type=int)
    a = ap.parse_args()
    r = capture(a.split, a.run_root, a.host, a.port, a.max_episodes)
    print(json.dumps({"episodes": len(r["episodes"]), "captured": sum(e["status"] == "captured" for e in r["episodes"]),
                      "bytes": r["bytes"], "elapsed_s": r["elapsed_s"]}))


if __name__ == "__main__":
    main()
