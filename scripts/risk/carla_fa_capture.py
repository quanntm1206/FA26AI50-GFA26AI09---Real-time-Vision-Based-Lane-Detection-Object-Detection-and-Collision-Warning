"""CARLA false-alarm capture per carla_fa_protocol_v1 (FOLLOW / CUTIN / ADJPASS).

Reuses helpers from carla_fcw_capture.py. Lazy CARLA import inside run_fa_capture only.

  python scripts/risk/carla_fa_capture.py --protocol configs/risk/carla_fa_protocol_v1.json \\
      --out <dir> [--dry-run] [--resume]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path

_FCW = Path(__file__).resolve().with_name("carla_fcw_capture.py")
_spec = importlib.util.spec_from_file_location("carla_fcw_capture", _FCW)
_fcw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fcw)

_import_carla = _fcw._import_carla
_weather_by_name = _fcw._weather_by_name
build_camera_profile = _fcw.build_camera_profile
select_spawn_points = _fcw.select_spawn_points
_attach_rgb = _fcw._attach_rgb
_attach_semantic = _fcw._attach_semantic
_attach_collision = _fcw._attach_collision
_probe_spawn = _fcw._probe_spawn
wait_for_frame = _fcw.wait_for_frame
_write_jpeg = _fcw._write_jpeg
_velocity_norm = _fcw._velocity_norm
_actor_xyz = _fcw._actor_xyz
_actor_yaw = _fcw._actor_yaw
_actor_extent = _fcw._actor_extent
_bbox_entry = _fcw._bbox_entry
bumper_gap_m = _fcw.bumper_gap_m
_free_gb = _fcw._free_gb
sha256_file = _fcw.sha256_file
_blueprint_short = _fcw._blueprint_short
_lead_transform_ahead = _fcw._lead_transform_ahead
_is_large_map = _fcw._is_large_map
_large_map_warmup_ticks = _fcw._large_map_warmup_ticks
_configure_ego_bp_large_map = _fcw._configure_ego_bp_large_map
_apply_large_map_world_settings = _fcw._apply_large_map_world_settings
_stream_warmup_ego = _fcw._stream_warmup_ego

NOTE = "offline research analysis in simulation; not a real-vehicle safety system"
_INPATH_LAT_M = 1.8
_INPATH_MAX_M = 100.0


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v) == int(v) else str(v)


def build_fa_plan(protocol: dict) -> list[dict]:
    """Expand FA protocol into the locked 20-episode plan (pure; deterministic from seed)."""
    # seed is part of the protocol identity; plan expansion is fully determined by protocol.
    _ = int(protocol["carla"]["seed"])
    others = [str(x) for x in protocol["other_blueprints"]]
    weathers = list(protocol["weathers"])
    scenarios = protocol["scenarios"]
    episodes: list[dict] = []
    idx = 0

    # FOLLOW: 2 speeds x 2 gaps x 2 weathers = 8
    follow = scenarios["FOLLOW"]
    for ego_kmh in follow["ego_kmh"]:
        for gap in follow["start_gap_m"]:
            for weather in weathers:
                bp_id = others[idx % len(others)]
                short = _blueprint_short(bp_id)
                ep_name = (
                    f"ep{idx:03d}_FOLLOW_{weather['name']}_"
                    f"{int(ego_kmh)}kmh_{short}_g{_fmt_num(float(gap))}"
                )
                episodes.append({
                    "episode": ep_name,
                    "scenario": "FOLLOW",
                    "weather": weather,
                    "ego_kmh": float(ego_kmh),
                    "other_blueprint": bp_id,
                    "start_gap_m": float(gap),
                    "duration_s": float(follow["duration_s"]),
                })
                idx += 1

    # CUTIN: 2 speeds x 2 (delta,ahead) pairs x 2 weathers = 8
    cutin = scenarios["CUTIN"]
    deltas = list(cutin["other_kmh_delta"])
    aheads = list(cutin["lane_change_when_ahead_m"])
    for ego_kmh in cutin["ego_kmh"]:
        for delta, ahead in zip(deltas, aheads):
            for weather in weathers:
                bp_id = others[idx % len(others)]
                short = _blueprint_short(bp_id)
                ep_name = (
                    f"ep{idx:03d}_CUTIN_{weather['name']}_"
                    f"{int(ego_kmh)}kmh_{short}_a{_fmt_num(float(ahead))}"
                )
                episodes.append({
                    "episode": ep_name,
                    "scenario": "CUTIN",
                    "weather": weather,
                    "ego_kmh": float(ego_kmh),
                    "other_blueprint": bp_id,
                    "other_kmh_delta": float(delta),
                    "lane_change_when_ahead_m": float(ahead),
                    "duration_s": float(cutin["duration_s"]),
                })
                idx += 1

    # ADJPASS: 1 speed x 4 others, ClearNoon = 4
    adj = scenarios["ADJPASS"]
    clear = next(w for w in weathers if w["name"] == "ClearNoon")
    ego_kmh = float(adj["ego_kmh"][0])
    other_kmh = float(adj["other_kmh"][0])
    for bp_id in others:
        short = _blueprint_short(bp_id)
        ep_name = (
            f"ep{idx:03d}_ADJPASS_{clear['name']}_"
            f"{int(ego_kmh)}kmh_{short}"
        )
        episodes.append({
            "episode": ep_name,
            "scenario": "ADJPASS",
            "weather": clear,
            "ego_kmh": ego_kmh,
            "other_kmh": other_kmh,
            "other_blueprint": bp_id,
            "duration_s": float(adj["duration_s"]),
        })
        idx += 1

    return episodes


def _walk_waypoint(wp, distance_m: float):
    """Walk along lane by +distance_m (ahead) or -distance_m (behind)."""
    step = 2.0
    remaining = abs(float(distance_m))
    cur = wp
    ahead = distance_m >= 0.0
    while remaining > 1e-9:
        d = min(step, remaining)
        nxt = cur.next(d) if ahead else cur.previous(d)
        if not nxt:
            break
        cur = nxt[0]
        remaining -= d
    return cur


def _adjacent_lane_wp(wp):
    """Prefer left lane if it exists, else right. Returns (adj_wp, other_on_left)."""
    def same_dir(adj):  # get_left_lane() can return the opposite carriageway
        return adj is not None and str(adj.lane_type).endswith("Driving") and adj.lane_id * wp.lane_id > 0

    left = wp.get_left_lane()
    right = wp.get_right_lane()
    if same_dir(left):
        return left, True
    if same_dir(right):
        return right, False
    raise RuntimeError("no same-direction adjacent lane at spawn")


def _adjacent_transform(map_, spawn, along_m: float):
    """Transform in adjacent lane, ``along_m`` ahead (+) or behind (-) of spawn."""
    wp = map_.get_waypoint(spawn.location, project_to_road=True)
    adj, other_on_left = _adjacent_lane_wp(wp)
    dest = _walk_waypoint(adj, along_m)
    tf = dest.transform
    tf.location.z += 0.5
    return tf, other_on_left


def _inpath_lead(world, map_, ego):
    """Nearest in-path vehicle ahead: lateral <= 1.8 m from ego-lane centre, <= 100 m."""
    ego_loc = ego.get_location()
    wp = map_.get_waypoint(ego_loc, project_to_road=True)
    if wp is None:
        return None
    yaw = math.radians(wp.transform.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    rx, ry = -fy, fx
    ref_x, ref_y = wp.transform.location.x, wp.transform.location.y
    ego_x, ego_y = ego_loc.x, ego_loc.y

    best = None
    best_ahead = None
    for v in world.get_actors().filter("vehicle.*"):
        if v.id == ego.id:
            continue
        loc = v.get_location()
        ahead = (loc.x - ego_x) * fx + (loc.y - ego_y) * fy
        if ahead <= 0.0 or ahead > _INPATH_MAX_M:
            continue
        lat = abs((loc.x - ref_x) * rx + (loc.y - ref_y) * ry)
        if lat > _INPATH_LAT_M:
            continue
        if best is None or ahead < best_ahead:
            best = v
            best_ahead = ahead
    return best


def run_fa_capture(
    protocol: dict,
    out: Path,
    host: str,
    port: int,
    max_episodes: int | None,
    resume: bool = False,
) -> dict:
    carla = _import_carla()
    t0 = time.time()
    client = carla.Client(host, port)
    client.set_timeout(30.0)
    world = None
    original_settings = None
    actors: list = []
    frames_path = out / "frames.jsonl"
    frames_dir = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    episode_meta = []
    n_frames = 0
    done_rows: dict[str, list[dict]] = {}
    if resume and frames_path.is_file():
        with frames_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done_rows.setdefault(r["episode"], []).append(r)
    resumed: list[str] = []

    try:
        carla_cfg = protocol["carla"]
        client.set_timeout(180.0)
        world = client.get_world()
        if world.get_map().name.split("/")[-1] != carla_cfg["map"]:
            world = client.load_world(carla_cfg["map"])
        for a in (
            list(world.get_actors().filter("sensor.*"))
            + list(world.get_actors().filter("vehicle.*"))
            + list(world.get_actors().filter("walker.*"))
            + list(world.get_actors().filter("controller.*"))
        ):
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        client.set_timeout(30.0)
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(carla_cfg["fixed_delta_seconds"])
        _apply_large_map_world_settings(settings, protocol)
        world.apply_settings(settings)
        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(int(carla_cfg["seed"]))

        scored, _ = select_spawn_points(world, carla, protocol, None, None)
        bp_lib = world.get_blueprint_library()
        ego_bp_id = str(protocol["ego_blueprint"])
        ego_bp = bp_lib.filter(ego_bp_id)[0]
        _configure_ego_bp_large_map(ego_bp, protocol)
        large_map = _is_large_map(protocol)
        lm_warmup = _large_map_warmup_ticks(protocol) if large_map else 0
        plan = build_fa_plan(protocol)
        if max_episodes is not None:
            plan = plan[:max_episodes]
        other_bp_cache: dict[str, object] = {}

        selected_spawns = []
        skip_first = int(protocol.get("route_skip_first", 0))
        skipped = 0
        probe_report = {"candidates": [], "selected": [], "skipped": []}
        vehicle_bbox: dict[str, dict] = {}
        for road_id, lane_id, s, sp, wp in scored:
            ego = world.spawn_actor(ego_bp, sp)
            actors.append(ego)
            if large_map:
                _stream_warmup_ego(world, ego, sp, lm_warmup)
            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)
            sem = _attach_semantic(world, carla, ego, protocol)
            actors.append(sem)
            world.tick()
            while not sem.queue.empty():
                try:
                    sem.queue.get_nowait()
                except Exception:
                    break
            probe = _probe_spawn(
                world, carla, ego, sem, world.get_map(), sp, protocol["camera"]["mount_xyz_m"]
            )
            probe_report["candidates"].append({
                "road_id": road_id, "lane_id": lane_id, "s": s, **probe,
            })
            sem.stop()
            sem.destroy()
            actors.remove(sem)
            ego.destroy()
            actors.remove(ego)
            if probe["ok"]:
                if skipped < skip_first:
                    skipped += 1
                    probe_report["skipped"].append({
                        "road_id": road_id, "lane_id": lane_id, "s": s, **probe,
                    })
                else:
                    selected_spawns.append(sp)
                    probe_report["selected"].append({
                        "road_id": road_id, "lane_id": lane_id, "s": s, **probe,
                    })
            if len(selected_spawns) >= 4:
                break
        if not selected_spawns:
            raise RuntimeError("no spawn points passed route_rule road-fraction probe")

        record_every = int(carla_cfg["record_every_ticks"])
        dt = float(carla_cfg["fixed_delta_seconds"])
        base_seed = int(carla_cfg["seed"])

        for episode_idx, ep in enumerate(plan):
            if _free_gb(out) < 3.0:
                raise RuntimeError(
                    f"less than 3 GB free at {out}; stopping before episode {episode_idx}"
                )
            weather = ep["weather"]
            ego_kmh = float(ep["ego_kmh"])
            other_bp_id = ep["other_blueprint"]
            scenario = ep["scenario"]
            spawn = selected_spawns[episode_idx % len(selected_spawns)]
            ep_name = ep["episode"]
            duration_s = float(ep["duration_s"])

            if other_bp_id not in other_bp_cache:
                other_bp_cache[other_bp_id] = bp_lib.filter(other_bp_id)[0]
            other_bp = other_bp_cache[other_bp_id]

            if ep_name in done_rows:
                rows = done_rows[ep_name]
                n_imgs = len(list((frames_dir / ep_name).glob("*.jpg")))
                if n_imgs != len(rows):
                    raise RuntimeError(
                        f"resume: {ep_name} has {n_imgs} images but {len(rows)} rows"
                    )
                if other_bp_id not in vehicle_bbox:
                    tmp = world.spawn_actor(other_bp, spawn)
                    vehicle_bbox[other_bp_id] = _bbox_entry(tmp)
                    tmp.destroy()
                n_frames += len(rows)
                episode_meta.append({
                    "name": ep_name,
                    "scenario": scenario,
                    "n_frames": len(rows),
                    "collision": False,
                    "resumed_from_previous_run": True,
                })
                resumed.append(ep_name)
                continue

            map_ = world.get_map()
            other_on_left = True
            if scenario == "FOLLOW":
                other_tf = _lead_transform_ahead(map_, spawn, float(ep["start_gap_m"]))
            else:
                # CUTIN: 10 m behind ego front bumper; ADJPASS: 60 m ahead — both need a same-direction adjacent lane,
                # so try the selected spawns in order starting from this episode's one.
                along = -10.0 if scenario == "CUTIN" else 60.0
                for k in range(len(selected_spawns)):
                    cand = selected_spawns[(episode_idx + k) % len(selected_spawns)]
                    try:
                        other_tf, other_on_left = _adjacent_transform(map_, cand, along)
                    except RuntimeError:
                        continue
                    spawn = cand
                    break
                else:
                    raise RuntimeError(f"{ep_name}: no selected spawn has a same-direction adjacent lane")

            if large_map:
                # hero + stream warm-up before other vehicle and sensors
                ego = world.spawn_actor(ego_bp, spawn)
                actors.append(ego)
                _stream_warmup_ego(world, ego, spawn, lm_warmup)
                other = world.spawn_actor(other_bp, other_tf)
                actors.append(other)
            else:
                other = world.spawn_actor(other_bp, other_tf)
                ego = world.spawn_actor(ego_bp, spawn)
                actors.extend([other, ego])
            if other_bp_id not in vehicle_bbox:
                vehicle_bbox[other_bp_id] = _bbox_entry(other)
            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)

            world.set_weather(_weather_by_name(carla, weather["name"]))

            other.set_autopilot(True, tm.get_port())
            ego.set_autopilot(True, tm.get_port())
            tm.auto_lane_change(other, False)
            tm.auto_lane_change(ego, False)
            tm.ignore_lights_percentage(other, 100)
            tm.ignore_signs_percentage(other, 100)
            tm.ignore_lights_percentage(ego, 100)
            tm.ignore_signs_percentage(ego, 100)
            # ego does NOT ignore vehicles (keeps a safe gap)
            tm.set_desired_speed(ego, ego_kmh)

            if scenario == "FOLLOW":
                tm.set_desired_speed(other, ego_kmh)
            elif scenario == "CUTIN":
                tm.set_desired_speed(other, ego_kmh + float(ep["other_kmh_delta"]))
                tm.ignore_vehicles_percentage(other, 100)
            else:
                tm.set_desired_speed(other, float(ep["other_kmh"]))
                tm.auto_lane_change(other, False)

            rgb = _attach_rgb(world, carla, ego, protocol)
            actors.append(rgb)
            collision = _attach_collision(world, carla, ego)
            actors.append(collision)

            rows: list[dict] = []
            saved = 0
            collided = False
            cutin_done = False
            rng = random.Random(base_seed + episode_idx)
            next_lead_change_s = 8.0
            n_ticks = int(round(duration_s / dt))

            for tick in range(n_ticks):
                t_s = tick * dt

                if scenario == "FOLLOW" and t_s + 1e-9 >= next_lead_change_s:
                    factor = rng.uniform(0.80, 1.05)
                    tm.set_desired_speed(other, factor * ego_kmh)
                    next_lead_change_s += 8.0

                if scenario == "CUTIN" and not cutin_done:
                    gap = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(other), _actor_yaw(other), _actor_extent(other),
                    )
                    # other's rear ahead of ego front by threshold
                    if gap >= float(ep["lane_change_when_ahead_m"]):
                        # True = left; toward ego: from left lane -> right (False)
                        toward_left = not other_on_left
                        tm.force_lane_change(other, toward_left)
                        cutin_done = True

                frame_id = world.tick()
                ego_speed = _velocity_norm(ego)
                if collision.collided:
                    collided = True

                lead = _inpath_lead(world, map_, ego)
                if lead is None:
                    inpath_id = None
                    lead_speed = None
                    gt_gap = None
                else:
                    inpath_id = int(lead.id)
                    lead_speed = _velocity_norm(lead)
                    gt_gap = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                    )

                if tick % record_every != 0:
                    wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                else:
                    img = wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                    ep_dir = frames_dir / ep_name
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    frame_name = f"{saved:06d}.jpg"
                    frame_rel = f"frames/{ep_name}/{frame_name}"
                    dest = ep_dir / frame_name
                    _write_jpeg(img, dest)
                    if not dest.is_file():
                        raise RuntimeError(f"failed to save frame image: {dest}")
                    row = {
                        "episode": ep_name,
                        "frame_file": frame_rel,
                        "frame_id": f"{ep_name}_{saved:06d}",
                        "t_s": t_s,
                        "scenario": scenario,
                        "gt_speed_mps": ego_speed,
                        "inpath_actor_id": inpath_id,
                        "lead_speed_mps": lead_speed,
                        "gt_gap_m": gt_gap,
                        "weather": weather["name"],
                        "weather_adverse": bool(weather.get("adverse", False)),
                        "other_blueprint": other_bp_id,
                        "ego_kmh_target": ego_kmh,
                    }
                    rows.append(row)
                    saved += 1
                    n_frames += 1

                if collided:
                    break

            with frames_path.open("a", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            episode_meta.append({
                "name": ep_name,
                "scenario": scenario,
                "n_frames": len(rows),
                "collision": bool(collided),
            })

            rgb.stop()
            rgb.destroy()
            actors.remove(rgb)
            collision.stop()
            collision.destroy()
            actors.remove(collision)
            other.destroy()
            ego.destroy()
            actors.remove(other)
            actors.remove(ego)

        camera = build_camera_profile(protocol)
        with (out / "camera.json").open("w", encoding="utf-8") as f:
            json.dump(camera, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with (out / "vehicle_bbox.json").open("w", encoding="utf-8") as f:
            json.dump(vehicle_bbox, f, indent=1, ensure_ascii=False)
            f.write("\n")
        report = {
            "note": NOTE,
            "protocol_sha256": getattr(run_fa_capture, "_protocol_sha", None),
            "episodes": episode_meta,
            "n_episodes": len(episode_meta),
            "frames": n_frames,
            "wall_s": round(time.time() - t0, 3),
        }
        if resume:
            report["resumed_episodes_kept"] = resumed
        with (out / "capture_report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
            f.write("\n")
        return report
    finally:
        for a in list(actors):
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
                tm = client.get_trafficmanager()
                tm.set_synchronous_mode(False)
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the episode plan as JSON without connecting to CARLA",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted capture: keep completed episodes (rows in frames.jsonl)",
    )
    args = ap.parse_args(argv)

    with args.protocol.open(encoding="utf-8") as f:
        protocol = json.load(f)

    if args.dry_run:
        plan = build_fa_plan(protocol)
        if args.max_episodes is not None:
            plan = plan[: args.max_episodes]
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0

    if args.out.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {args.out}")
    if args.resume and (args.out / "capture_report.json").exists():
        raise SystemExit(
            f"{args.out} is complete (capture_report.json exists); nothing to resume"
        )

    run_fa_capture._protocol_sha = sha256_file(args.protocol)
    report = run_fa_capture(
        protocol, args.out, args.host, args.port, args.max_episodes, resume=args.resume,
    )
    print(json.dumps({
        "out": str(args.out),
        "n_episodes": report["n_episodes"],
        "frames": report["frames"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
