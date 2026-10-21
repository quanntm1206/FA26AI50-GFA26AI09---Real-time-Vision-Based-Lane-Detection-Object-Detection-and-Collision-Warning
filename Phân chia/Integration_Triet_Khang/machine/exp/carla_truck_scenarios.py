"""CARLA straight-road lead-truck recorder for study E1.

Run with the CARLA 0.9.16 venv (Python 3.12), server already up:
  E:\\FA26AI71_Quan\\tools\\carla\\venv\\Scripts\\python.exe carla_truck_scenarios.py --out D:\\FA26AI71_e1\\carla

Writes tracks JSON plus RGB frames. Does not print image pixels.
No tractor-trailer blueprint in stock CARLA: the longest heavy truck is the container_rig proxy
when no blueprint id contains 'trailer'.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
from pathlib import Path


def _extent(actor):
    ext = actor.bounding_box.extent
    return float(ext.x), float(ext.y), float(ext.z)


def _list_vehicles(world):
    library = world.get_blueprint_library()
    rows = []
    spawn = world.get_map().get_spawn_points()[0]
    for bp in library.filter("vehicle.*"):
        actor = world.try_spawn_actor(bp, spawn)
        if actor is None:
            continue
        length, width, height = (2.0 * v for v in _extent(actor))
        base = bp.get_attribute("base_type").as_str() if bp.has_attribute("base_type") else ""
        rows.append({"id": bp.id, "base_type": base, "length_m": length, "width_m": width, "height_m": height})
        actor.destroy()
        world.tick()
    return rows


def _choose_blueprints(rows):
    trucks = [row for row in rows if row["base_type"] == "truck" or "truck" in row["id"] or "trailer" in row["id"] or "hgv" in row["id"]]
    trailers = [row for row in rows if "trailer" in row["id"]]
    box = next((row for row in trucks if "carlacola" in row["id"]), None)
    if box is None and trucks:
        box = min(trucks, key=lambda row: row["length_m"])
    if trailers:
        rig = max(trailers, key=lambda row: row["length_m"])
        proxy = False
    else:
        pool = [row for row in trucks if box is None or row["id"] != box["id"]] or trucks
        rig = max(pool, key=lambda row: (row["length_m"], row["height_m"]))
        proxy = True
    return box, rig, proxy


def _yaw_delta(map_, start, distance_m, step_m=10.0):
    wp = start
    yaws = [wp.transform.rotation.yaw]
    walked = 0.0
    while walked < distance_m:
        nxt = wp.next(step_m)
        if not nxt:
            break
        wp = nxt[0]
        yaws.append(wp.transform.rotation.yaw)
        walked += step_m
    if walked < distance_m * 0.8:
        return None
    # circular mean deviation of successive yaw steps
    jumps = []
    for left, right in zip(yaws, yaws[1:]):
        delta = (right - left + 180.0) % 360.0 - 180.0
        jumps.append(abs(delta))
    return max(jumps) if jumps else None


def _straight_starts(world, need, min_m=120.0):
    starts = []
    seen = set()
    for spawn in world.get_map().get_spawn_points():
        wp = world.get_map().get_waypoint(spawn.location, project_to_road=True)
        if wp is None:
            continue
        key = (round(wp.transform.location.x, 0), round(wp.transform.location.y, 0))
        if key in seen:
            continue
        peak = _yaw_delta(world.get_map(), wp, min_m)
        if peak is not None and peak < 4.0:
            seen.add(key)
            starts.append(spawn)
        if len(starts) >= need:
            break
    if len(starts) < 1:
        raise RuntimeError("no straight road longer than 120 m")
    return starts


def _advance(actor, map_, speed_mps, dt, z_off):
    wp = map_.get_waypoint(actor.get_location(), project_to_road=True)
    step = max(speed_mps * dt, 0.0)
    if step < 1e-3:
        return
    nxt = wp.next(step)
    if not nxt:
        return
    tf = nxt[0].transform
    tf.location.z += z_off
    actor.set_transform(tf)


def _bumper_ahead(ego, camera) -> float:
    """Metres from the camera to the ego front bumper along the ego forward axis."""
    ego_tf = ego.get_transform()
    forward = ego_tf.get_forward_vector()
    front = ego_tf.transform(ego.bounding_box.location)
    cam = camera.get_transform().location
    fx = front.x + forward.x * ego.bounding_box.extent.x
    fy = front.y + forward.y * ego.bounding_box.extent.y
    fz = front.z + forward.z * ego.bounding_box.extent.z
    return (fx - cam.x) * forward.x + (fy - cam.y) * forward.y + (fz - cam.z) * forward.z


def _gap_m(ego, lead):
    ego_tf = ego.get_transform()
    lead_tf = lead.get_transform()
    forward = ego_tf.get_forward_vector()
    ego_front = ego_tf.transform(ego.bounding_box.location)
    lead_rear = lead_tf.transform(lead.bounding_box.location)
    # rear face of the lead, assuming it faces the same way as ego
    lead_fwd = lead_tf.get_forward_vector()
    rear_x = lead_rear.x - lead_fwd.x * lead.bounding_box.extent.x
    rear_y = lead_rear.y - lead_fwd.y * lead.bounding_box.extent.y
    rear_z = lead_rear.z - lead_fwd.z * lead.bounding_box.extent.z
    front_x = ego_front.x + forward.x * ego.bounding_box.extent.x
    front_y = ego_front.y + forward.y * ego.bounding_box.extent.y
    front_z = ego_front.z + forward.z * ego.bounding_box.extent.z
    dx, dy, dz = rear_x - front_x, rear_y - front_y, rear_z - front_z
    return dx * forward.x + dy * forward.y + dz * forward.z


def project_box(vertices, cam_tf, focal_x, focal_y, width, height):
    """Project world-space vertices to an image box. Returns None if behind the camera.

    CARLA camera axes: x forward, y right, z up. Image axes: x right, y down.
    """
    forward = cam_tf.get_forward_vector()
    right = cam_tf.get_right_vector()
    up = cam_tf.get_up_vector()
    origin = cam_tf.location
    pts = []
    for vertex in vertices:
        dx = vertex.x - origin.x
        dy = vertex.y - origin.y
        dz = vertex.z - origin.z
        x = dx * forward.x + dy * forward.y + dz * forward.z
        y = dx * right.x + dy * right.y + dz * right.z
        z = dx * up.x + dy * up.y + dz * up.z
        if x <= 0.5:
            continue
        u = focal_x * (y / x) + width / 2.0
        v = focal_y * (-z / x) + height / 2.0
        pts.append((u, v))
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    box = [min(xs), min(ys), max(xs), max(ys)]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


def _focal(width, fov_deg):
    return (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def _clear_actors(world):
    for pattern in ("sensor.*", "vehicle.*"):
        for actor in list(world.get_actors().filter(pattern)):
            actor.destroy()
    world.tick()


def _spawn_lifted(world, bp, transform):
    import carla
    for dz in (0.2, 0.5, 1.0, 1.5, 2.0):
        lifted = carla.Transform(
            carla.Location(
                x=transform.location.x,
                y=transform.location.y,
                z=transform.location.z + dz,
            ),
            transform.rotation,
        )
        actor = world.try_spawn_actor(bp, lifted)
        if actor is not None:
            return actor
    return None


def run(out_dir: Path, host: str, port: int, town: str, limit: int = 0) -> dict:
    import carla

    out_dir.mkdir(parents=True, exist_ok=True)
    client = carla.Client(host, port)
    client.set_timeout(60.0)
    world = client.load_world(town)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    world.tick()
    rows = _list_vehicles(world)
    (out_dir / "blueprints.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    box_bp, rig_bp, proxy = _choose_blueprints(rows)
    choice = {
        "box_truck": box_bp,
        "container_rig": rig_bp,
        "container_rig_is_proxy": proxy,
        "note": "no tractor-trailer blueprint; container_rig is the longest/tallest other heavy truck" if proxy else "trailer blueprint used",
    }
    (out_dir / "blueprint_choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    starts = _straight_starts(world, 3, min_m=200.0)
    weathers = [
        ("ClearNoon", carla.WeatherParameters.ClearNoon),
        ("WetCloudyNoon", carla.WeatherParameters.WetCloudyNoon),
        ("HardRainNoon", carla.WeatherParameters.HardRainNoon),
    ]
    library = world.get_blueprint_library()
    ego_matches = list(library.filter("vehicle.lincoln.mkz_2017")) or list(library.filter("vehicle.tesla.model3"))
    if not ego_matches:
        raise RuntimeError("no ego blueprint")
    ego_bp = ego_matches[0]
    width, height, fov = 1280, 720, 90.0
    focal = _focal(width, fov)
    tracks = []
    camera_meta = None
    actors = []
    try:
        specs = []
        for group, chosen in (("box_truck", box_bp), ("container_rig", rig_bp)):
            for lead_mode in ("stopped", "slower"):
                for closing in (5.0, 8.0, 11.0):
                    for seed, (weather_name, weather) in enumerate(weathers):
                        specs.append((group, chosen, lead_mode, closing, seed, weather_name, weather))
        if limit > 0:
            specs = specs[:limit]
        for group, chosen, lead_mode, closing, seed, weather_name, weather in specs:
            world.set_weather(weather)
            _clear_actors(world)
            lead_speed = 0.0 if lead_mode == "stopped" else 5.0
            ego_speed = lead_speed + closing
            start_gap = min(80.0, closing * 10.0 + 12.0)
            ego = None
            for offset in range(len(starts)):
                start = starts[(seed + offset) % len(starts)]
                ego = _spawn_lifted(world, ego_bp, start)
                if ego is not None:
                    break
            if ego is None:
                raise RuntimeError("ego spawn failed")
            actors.append(ego)
            ego.set_simulate_physics(False)
            wp0 = world.get_map().get_waypoint(ego.get_location(), project_to_road=True)
            aligned = ego.get_transform()
            aligned.rotation = wp0.transform.rotation
            ego.set_transform(aligned)
            z_off = ego.get_location().z - wp0.transform.location.z
            ahead = wp0.next(start_gap)
            if not ahead:
                raise RuntimeError("lead spawn past the end of the lane")
            lead_tf = ahead[0].transform
            lead_tf.location.z = ego.get_location().z
            lead_bp = library.find(chosen["id"])
            lead = world.try_spawn_actor(lead_bp, lead_tf) or _spawn_lifted(world, lead_bp, lead_tf)
            if lead is None:
                raise RuntimeError(f"lead spawn failed for {chosen['id']}")
            actors.append(lead)
            lead.set_simulate_physics(False)
            cam_bp = library.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", str(width))
            cam_bp.set_attribute("image_size_y", str(height))
            cam_bp.set_attribute("fov", str(fov))
            cam_tf = carla.Transform(carla.Location(x=1.2, z=1.4), carla.Rotation(pitch=-5.0))
            camera = world.spawn_actor(cam_bp, cam_tf, attach_to=ego)
            actors.append(camera)
            q: queue.Queue = queue.Queue()
            camera.listen(q.put)
            world.tick()
            # drain the first frame so later frames match the tick
            q.get(timeout=5.0)
            run_id = f"{group}_{lead_mode}_c{int(closing)}_s{seed}_{weather_name}"
            frame_dir = out_dir / "frames" / run_id
            frame_dir.mkdir(parents=True, exist_ok=True)
            frames = []
            for index in range(100):
                _advance(lead, world.get_map(), lead_speed, 0.1, z_off)
                _advance(ego, world.get_map(), ego_speed, 0.1, z_off)
                world.tick()
                image = q.get(timeout=5.0)
                gap = _gap_m(ego, lead)
                verts = lead.bounding_box.get_world_vertices(lead.get_transform())
                box = project_box(verts, camera.get_transform(), focal, focal, width, height)
                image.save_to_disk(str(frame_dir / f"{index:04d}"))
                frames.append({
                    "t": round(index * 0.1, 3),
                    "gt_range_m": gap,
                    "box_xyxy": box,
                    "yaw_deg": 0.0,
                })
                if 0.0 < gap < 6.0:
                    break
            if not frames or frames[0]["gt_range_m"] < 8.0:
                raise RuntimeError(f"{run_id} started at gap {frames[0]['gt_range_m'] if frames else None}")
            bumper = _bumper_ahead(ego, camera)
            tracks.append({
                "track_id": run_id,
                "group": group,
                "blueprint": chosen["id"],
                "lead_mode": lead_mode,
                "closing_mps": closing,
                "lead_speed_mps": lead_speed,
                "weather": weather_name,
                "seed": seed,
                "proxy": proxy if group == "container_rig" else False,
                "frames": frames,
            })
            if camera_meta is None:
                camera_meta = {
                    "fx": focal, "fy": focal, "cx": width / 2.0, "cy": height / 2.0,
                    "image_width": width, "image_height": height,
                    "camera_height_m": 1.4,
                    "camera_pitch_deg": 5.0,  # positive pitch looks down in geometric.py; CARLA pitch is -5
                    "bumper_offset_m": bumper if bumper and bumper > 0 else 0.0,
                    "bbox_sigma_px": 2.0,
                    "town": town,
                    "fov_deg": fov,
                    "dt_s": 0.1,
                }
            (out_dir / "tracks_gt.json").write_text(
                json.dumps({"camera": camera_meta, "blueprint_choice": choice, "tracks": tracks}),
                encoding="utf-8",
            )
            print(f"saved {run_id} frames={len(frames)} gap0={frames[0]['gt_range_m']:.1f} gapN={frames[-1]['gt_range_m']:.1f}", flush=True)
            camera.stop()
            camera.destroy()
            actors.remove(camera)
            lead.destroy()
            actors.remove(lead)
            ego.destroy()
            actors.remove(ego)
            q = None
    finally:
        for actor in actors:
            try:
                actor.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original)
        except Exception:
            pass
    payload = {"camera": camera_meta, "blueprint_choice": choice, "tracks": tracks}
    (out_dir / "tracks_gt.json").write_text(json.dumps(payload), encoding="utf-8")
    return {"n_tracks": len(tracks), "proxy": proxy, "choice": choice}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N scenarios (0 = all)")
    args = parser.parse_args()
    if args.list_only:
        import carla
        client = carla.Client(args.host, args.port)
        client.set_timeout(30.0)
        world = client.get_world()
        rows = _list_vehicles(world)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "blueprints.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        box, rig, proxy = _choose_blueprints(rows)
        print(json.dumps({"box_truck": box, "container_rig": rig, "proxy": proxy}))
        return
    summary = run(args.out, args.host, args.port, args.town, limit=args.limit)
    print(json.dumps({"n_tracks": summary["n_tracks"], "proxy": summary["proxy"]}))


if __name__ == "__main__":
    main()
