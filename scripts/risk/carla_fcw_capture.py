"""CARLA forward-collision (FCW) capture per carla_fcw_protocol_v1.

Reuses helpers from carla_safe_gap_capture.py. Lazy CARLA import inside
run_fcw_capture only.

  python scripts/risk/carla_fcw_capture.py --protocol configs/risk/carla_fcw_protocol_v1.json \\
      --out <dir> [--dry-run] [--resume]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

_CAPTURE = Path(__file__).resolve().with_name("carla_safe_gap_capture.py")
_spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", _CAPTURE)
_cap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cap)

_import_carla = _cap._import_carla
_weather_by_name = _cap._weather_by_name
build_camera_profile = _cap.build_camera_profile
select_spawn_points = _cap.select_spawn_points
_attach_rgb = _cap._attach_rgb
_attach_semantic = _cap._attach_semantic
_probe_spawn = _cap._probe_spawn
wait_for_frame = _cap.wait_for_frame
_write_jpeg = _cap._write_jpeg
_velocity_norm = _cap._velocity_norm
_actor_xyz = _cap._actor_xyz
_actor_yaw = _cap._actor_yaw
_actor_extent = _cap._actor_extent
_bbox_entry = _cap._bbox_entry
bumper_gap_m = _cap.bumper_gap_m
_free_gb = _cap._free_gb
sha256_file = _cap.sha256_file
_blueprint_short = _cap._blueprint_short

NOTE = "offline research analysis in simulation; not a real-vehicle safety system"


def _scenario_weathers(protocol: dict, weather_spec: str) -> list[dict]:
    if weather_spec == "both":
        return list(protocol["weathers"])
    return [w for w in protocol["weathers"] if w["name"] == weather_spec]


def _fmt_gap_brake(gap: float, brake: float) -> str:
    gap_s = str(int(gap)) if float(gap) == int(gap) else str(gap)
    brake_s = str(brake)
    return f"_g{gap_s}_b{brake_s}"


def build_fcw_plan(protocol: dict) -> list[dict]:
    """Expand protocol scenarios into the locked 51-episode FCW plan (no CARLA)."""
    leads = [str(x) for x in protocol["lead_blueprints"]]
    scenarios = protocol["scenarios"]
    episodes: list[dict] = []
    idx = 0

    for scenario_name, cfg in scenarios.items():
        weathers = _scenario_weathers(protocol, cfg["weathers"])
        ego_speeds = list(cfg["ego_kmh"])
        lead_kmh = float(cfg["lead_kmh"])
        cruise_s = cfg.get("cruise_s")
        is_ccrb = "follow_gap_m" in cfg

        if is_ccrb:
            gaps = list(cfg["follow_gap_m"])
            brakes = list(cfg["lead_brake"])
            for ego_kmh in ego_speeds:
                for gap in gaps:
                    for brake in brakes:
                        for bp_id in leads:
                            for weather in weathers:
                                short = _blueprint_short(bp_id)
                                suffix = _fmt_gap_brake(float(gap), float(brake))
                                ep_name = (
                                    f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                                    f"{int(ego_kmh)}kmh_{short}{suffix}"
                                )
                                episodes.append({
                                    "episode": ep_name,
                                    "scenario": scenario_name,
                                    "weather": weather,
                                    "ego_kmh": float(ego_kmh),
                                    "lead_kmh": lead_kmh,
                                    "lead_blueprint": bp_id,
                                    "follow_gap_m": float(gap),
                                    "lead_brake": float(brake),
                                    "cruise_s": float(cruise_s),
                                })
                                idx += 1
        else:
            initial_gap = float(cfg["initial_gap_m"])
            for ego_kmh in ego_speeds:
                for bp_id in leads:
                    for weather in weathers:
                        short = _blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": scenario_name,
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": lead_kmh,
                            "lead_blueprint": bp_id,
                            "initial_gap_m": initial_gap,
                            "lead_brake": None,
                            "cruise_s": None,
                        })
                        idx += 1
    return episodes


def _attach_collision(world, carla, ego):
    bp = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.collided = False

    def _on_collision(_event):
        sensor.collided = True

    sensor.listen(_on_collision)
    return sensor


def _lead_transform_ahead(map_, spawn, gap_m: float):
    wp = map_.get_waypoint(spawn.location, project_to_road=True)
    ahead = 0.0
    lead_wp = wp
    while ahead < float(gap_m):
        nxt = lead_wp.next(2.0)
        if not nxt:
            break
        lead_wp = nxt[0]
        ahead += 2.0
    lead_tf = lead_wp.transform
    lead_tf.location.z += 0.5
    return lead_tf


def run_fcw_capture(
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
        # map load can exceed the 30 s RPC timeout (resume after a crash timed out); reuse the map when already
        # loaded and clear leftover vehicles/sensors from an interrupted run.
        client.set_timeout(180.0)
        world = client.get_world()
        if world.get_map().name.split("/")[-1] != carla_cfg["map"]:
            world = client.load_world(carla_cfg["map"])
        else:
            for a in list(world.get_actors().filter("sensor.*")) + list(world.get_actors().filter("vehicle.*")):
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
        world.apply_settings(settings)
        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(int(carla_cfg["seed"]))

        scored, _ = select_spawn_points(world, carla, protocol, None, None)
        bp_lib = world.get_blueprint_library()
        ego_bp_id = str(protocol["ego_blueprint"])
        ego_bp = bp_lib.filter(ego_bp_id)[0]
        plan = build_fcw_plan(protocol)
        if max_episodes is not None:
            plan = plan[: max_episodes]
        lead_bp_cache: dict[str, object] = {}

        # road-fraction probe with temporary ego (no route_skip_first)
        selected_spawns = []
        skipped = 0
        probe_report = {"candidates": [], "selected": []}
        vehicle_bbox: dict[str, dict] = {}
        for road_id, lane_id, s, sp, wp in scored:
            ego = world.spawn_actor(ego_bp, sp)
            actors.append(ego)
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
            probe = _probe_spawn(world, carla, ego, sem, world.get_map(), sp, protocol["camera"]["mount_xyz_m"])
            probe_report["candidates"].append({
                "road_id": road_id, "lane_id": lane_id, "s": s, **probe,
            })
            sem.stop()
            sem.destroy()
            actors.remove(sem)
            ego.destroy()
            actors.remove(ego)
            if probe["ok"] and protocol.get("apply_route_skip") and skipped < int(protocol.get("route_skip_first", 0)):
                # v1/v2 protocols predate this flag: there route_skip_first was NOT applied (kept for reproducibility)
                skipped += 1
            elif probe["ok"]:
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
        max_episode_s = 45.0
        brake_extra_s = 15.0

        for episode_idx, ep in enumerate(plan):
            if _free_gb(out) < 3.0:
                raise RuntimeError(f"less than 3 GB free at {out}; stopping before episode {episode_idx}")
            weather = ep["weather"]
            ego_kmh = float(ep["ego_kmh"])
            lead_kmh = float(ep["lead_kmh"])
            lead_bp_id = ep["lead_blueprint"]
            scenario = ep["scenario"]
            spawn = selected_spawns[episode_idx % len(selected_spawns)]
            ep_name = ep["episode"]
            is_ccrb = scenario.startswith("CCRb")
            is_ccrs = scenario == "CCRs"

            if lead_bp_id not in lead_bp_cache:
                lead_bp_cache[lead_bp_id] = bp_lib.filter(lead_bp_id)[0]
            lead_bp = lead_bp_cache[lead_bp_id]

            if ep_name in done_rows:
                rows = done_rows[ep_name]
                n_imgs = len(list((frames_dir / ep_name).glob("*.jpg")))
                if n_imgs != len(rows):
                    raise RuntimeError(f"resume: {ep_name} has {n_imgs} images but {len(rows)} rows")
                if lead_bp_id not in vehicle_bbox:
                    tmp = world.spawn_actor(lead_bp, spawn)
                    vehicle_bbox[lead_bp_id] = _bbox_entry(tmp)
                    tmp.destroy()
                n_frames += len(rows)
                episode_meta.append({
                    "name": ep_name,
                    "scenario": scenario,
                    "n_frames": len(rows),
                    "collision": False,
                    "min_gap_m": min((r["gt_gap_m"] for r in rows), default=None),
                    "lead_decel_mps2": None,
                    "ego_speed_at_end_mps": rows[-1]["gt_speed_mps"] if rows else None,
                    "resumed_from_previous_run": True,
                })
                resumed.append(ep_name)
                continue

            if is_ccrb:
                spawn_gap = float(ep["follow_gap_m"]) + 10.0
            else:
                spawn_gap = float(ep["initial_gap_m"])

            map_ = world.get_map()
            lead_tf = _lead_transform_ahead(map_, spawn, spawn_gap)
            lead = world.spawn_actor(lead_bp, lead_tf)
            ego = world.spawn_actor(ego_bp, spawn)
            actors.extend([lead, ego])
            if lead_bp_id not in vehicle_bbox:
                vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)

            world.set_weather(_weather_by_name(carla, weather["name"]))

            if is_ccrs:
                lead.set_autopilot(False)
                lead.apply_control(carla.VehicleControl(hand_brake=True))
            else:
                lead.set_autopilot(True, tm.get_port())
                tm.set_desired_speed(lead, lead_kmh)
                tm.auto_lane_change(lead, False)
                tm.ignore_lights_percentage(lead, 100)
                tm.ignore_signs_percentage(lead, 100)

            ego.set_autopilot(True, tm.get_port())
            tm.set_desired_speed(ego, ego_kmh)
            tm.auto_lane_change(ego, False)
            tm.ignore_lights_percentage(ego, 100)
            tm.ignore_signs_percentage(ego, 100)
            if is_ccrb:
                tm.distance_to_leading_vehicle(ego, float(ep["follow_gap_m"]))
            else:
                tm.ignore_vehicles_percentage(ego, 100)

            rgb = _attach_rgb(world, carla, ego, protocol)
            actors.append(rgb)
            collision = _attach_collision(world, carla, ego)
            actors.append(collision)

            rows: list[dict] = []
            saved = 0
            min_gap = float("inf")
            collided = False
            cruise_s = float(ep["cruise_s"]) if is_ccrb else None
            braking = False
            brake_onset_s = None
            lead_speed_at_onset = None
            lead_speed_after = None
            lead_decel_elapsed = None
            ego_speed_end = 0.0
            n_ticks = int(round(max_episode_s / dt))

            for tick in range(n_ticks):
                t_s = tick * dt

                if is_ccrb and not braking and t_s + 1e-9 >= cruise_s:
                    braking = True
                    brake_onset_s = t_s
                    lead_speed_at_onset = _velocity_norm(lead)
                    lead.set_autopilot(False)
                    tm.ignore_vehicles_percentage(ego, 100)

                if is_ccrs:
                    lead.apply_control(carla.VehicleControl(hand_brake=True))
                elif is_ccrb and braking:
                    lead.apply_control(carla.VehicleControl(throttle=0.0, brake=float(ep["lead_brake"])))

                frame_id = world.tick()
                ego_speed_end = _velocity_norm(ego)
                gt_gap = bumper_gap_m(
                    _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                    _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                )
                if gt_gap < min_gap:
                    min_gap = gt_gap
                if collision.collided:
                    collided = True

                if is_ccrb and braking and lead_speed_at_onset is not None and brake_onset_s is not None:
                    elapsed_brake = t_s - brake_onset_s
                    if elapsed_brake <= 2.0 + 1e-9:
                        lead_speed_after = _velocity_norm(lead)
                        lead_decel_elapsed = elapsed_brake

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
                    if is_ccrb:
                        phase = "brake" if braking else "cruise"
                    else:
                        phase = "approach"
                    row = {
                        "episode": ep_name,
                        "frame_file": frame_rel,
                        "frame_id": f"{ep_name}_{saved:06d}",
                        "t_s": t_s,
                        "gt_speed_mps": ego_speed_end,
                        "lead_speed_mps": _velocity_norm(lead),
                        "gt_gap_m": gt_gap,
                        "weather": weather["name"],
                        "weather_adverse": bool(weather.get("adverse", False)),
                        "lead_blueprint": lead_bp_id,
                        "scenario": scenario,
                        "phase": phase,
                        "ego_kmh_target": ego_kmh,
                        "lead_kmh_target": lead_kmh,
                    }
                    rows.append(row)
                    saved += 1
                    n_frames += 1

                stop = collided or gt_gap <= 0.5
                if is_ccrb and braking and brake_onset_s is not None:
                    if t_s - brake_onset_s >= brake_extra_s - 1e-9:
                        stop = True
                if stop:
                    break

            lead_decel = None
            if (
                is_ccrb
                and lead_speed_at_onset is not None
                and lead_speed_after is not None
                and lead_decel_elapsed
                and lead_decel_elapsed > 1e-9
            ):
                lead_decel = (float(lead_speed_at_onset) - float(lead_speed_after)) / float(lead_decel_elapsed)

            with frames_path.open("a", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            episode_meta.append({
                "name": ep_name,
                "scenario": scenario,
                "n_frames": len(rows),
                "collision": bool(collided),
                "min_gap_m": None if min_gap == float("inf") else float(min_gap),
                "lead_decel_mps2": lead_decel,
                "ego_speed_at_end_mps": float(ego_speed_end),
            })

            rgb.stop()
            rgb.destroy()
            actors.remove(rgb)
            collision.stop()
            collision.destroy()
            actors.remove(collision)
            lead.destroy()
            ego.destroy()
            actors.remove(lead)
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
            "protocol_sha256": getattr(run_fcw_capture, "_protocol_sha", None),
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
        plan = build_fcw_plan(protocol)
        if args.max_episodes is not None:
            plan = plan[: args.max_episodes]
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0

    if args.out.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {args.out}")
    if args.resume and (args.out / "capture_report.json").exists():
        raise SystemExit(f"{args.out} is complete (capture_report.json exists); nothing to resume")

    run_fcw_capture._protocol_sha = sha256_file(args.protocol)
    report = run_fcw_capture(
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
