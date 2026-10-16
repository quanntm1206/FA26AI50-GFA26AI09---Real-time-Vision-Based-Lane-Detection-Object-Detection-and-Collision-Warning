"""CARLA forward-collision (FCW) capture per carla_fcw_protocol_v1.

Reuses helpers from carla_safe_gap_capture.py. Lazy CARLA import inside
run_fcw_capture only.

  python scripts/risk/carla_fcw_capture.py --protocol configs/risk/carla_fcw_protocol_v1.json \\
      --out <dir> [--dry-run] [--resume] [--episodes ...] [--brake-schedule <json>]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v) == int(v) else str(v)


def ped_trigger_dist_m(
    ego_kmh: float,
    ped_speed_kmh: float,
    ped_start_lateral_m: float,
    impact_offset_m: float = 0.0,
) -> float:
    """Distance before the crossing point at which the walker should start.

    trigger_dist_m = ego_speed * (ped_start_lateral_m - impact_offset_m) / ped_speed
    with speeds in m/s (equivalent to km/h ratio).
    """
    ego_mps = float(ego_kmh) / 3.6
    ped_mps = float(ped_speed_kmh) / 3.6
    if ped_mps <= 0.0:
        raise ValueError("ped_speed_kmh must be > 0")
    return ego_mps * (float(ped_start_lateral_m) - float(impact_offset_m)) / ped_mps


def parse_brake_schedule(
    raw: dict,
    known_episodes: set[str] | list[str] | None = None,
) -> dict[str, dict]:
    """Validate brake-schedule JSON: {episode: {t_brake_s, brake}} with brake in [0, 1]."""
    if not isinstance(raw, dict):
        raise ValueError("brake schedule must be a JSON object")
    known = set(known_episodes) if known_episodes is not None else None
    unknown: list[str] = []
    out: dict[str, dict] = {}
    for name, cfg in raw.items():
        if known is not None and name not in known:
            unknown.append(str(name))
            continue
        if not isinstance(cfg, dict):
            raise ValueError(f"brake schedule entry for {name!r} must be an object")
        if "t_brake_s" not in cfg or "brake" not in cfg:
            raise ValueError(f"brake schedule entry for {name!r} needs t_brake_s and brake")
        brake = float(cfg["brake"])
        if not (0.0 <= brake <= 1.0):
            raise ValueError(f"brake for {name!r} must be in [0, 1], got {brake}")
        out[str(name)] = {"t_brake_s": float(cfg["t_brake_s"]), "brake": brake}
    if unknown:
        raise ValueError(f"unknown episode names in brake schedule: {unknown}")
    return out


def _load_brake_schedule_arg(arg: str) -> dict:
    path = Path(arg)
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return json.loads(arg)


def _is_moto_scenario(name: str) -> bool:
    return name == "MOTO" or name.startswith("MOTO")


def _append_vehicle_hazard_episodes(
    episodes: list[dict],
    idx: int,
    scenario_name: str,
    cfg: dict,
    weathers: list[dict],
    leads: list[str],
) -> int:
    """CCR-style or MOTO-style combinatorial expansion."""
    ego_speeds = list(cfg["ego_kmh"])
    lead_kmh = float(cfg["lead_kmh"])
    cruise_s = cfg.get("cruise_s")
    is_brake_variant = "follow_gap_m" in cfg

    if is_brake_variant:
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
    return idx


def build_fcw_plan(protocol: dict) -> list[dict]:
    """Expand protocol scenarios into the FCW episode plan (no CARLA)."""
    scenarios = protocol["scenarios"]
    episodes: list[dict] = []
    idx = 0

    for scenario_name, cfg in scenarios.items():
        weathers = _scenario_weathers(protocol, cfg["weathers"])

        if scenario_name == "PED":
            walkers = [str(x) for x in protocol["walker_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            ped_speed_kmh = float(cfg["ped_speed_kmh"])
            ped_start_lateral_m = float(cfg["ped_start_lateral_m"])
            ped_cross_at_m = float(cfg["ped_cross_at_m"])
            impact_offset_m = float(cfg.get("impact_offset_m", 0.0))
            for ego_kmh in ego_speeds:
                trigger = ped_trigger_dist_m(
                    float(ego_kmh), ped_speed_kmh, ped_start_lateral_m, impact_offset_m,
                )
                for bp_id in walkers:
                    for weather in weathers:
                        short = _blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_PED_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": "PED",
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": 0.0,
                            "lead_blueprint": bp_id,
                            "ped_speed_kmh": ped_speed_kmh,
                            "ped_start_lateral_m": ped_start_lateral_m,
                            "ped_cross_at_m": ped_cross_at_m,
                            "impact_offset_m": impact_offset_m,
                            "trigger_dist_m": float(trigger),
                            "lead_brake": None,
                            "cruise_s": None,
                        })
                        idx += 1
            continue

        if scenario_name == "CUTIN_CLOSE":
            leads = [str(x) for x in protocol["lead_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            other_kmh_delta = float(cfg["other_kmh_delta"])
            other_ahead_m = float(cfg["other_ahead_m"])
            cut_gap_m = float(cfg["cut_gap_m"])
            other_brake = float(cfg["other_brake"])
            for ego_kmh in ego_speeds:
                for bp_id in leads:
                    for weather in weathers:
                        short = _blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_CUTIN_CLOSE_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}_c{_fmt_num(cut_gap_m)}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": "CUTIN_CLOSE",
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": float(ego_kmh) + other_kmh_delta,
                            "lead_blueprint": bp_id,
                            "other_kmh_delta": other_kmh_delta,
                            "other_ahead_m": other_ahead_m,
                            "cut_gap_m": cut_gap_m,
                            "other_brake": other_brake,
                            "lead_brake": None,
                            "cruise_s": None,
                        })
                        idx += 1
            continue

        if _is_moto_scenario(scenario_name):
            leads = [str(x) for x in protocol["moto_blueprints"]]
        else:
            leads = [str(x) for x in protocol["lead_blueprints"]]
        idx = _append_vehicle_hazard_episodes(
            episodes, idx, scenario_name, cfg, weathers, leads,
        )
    return episodes


def _attach_collision(world, carla, ego):
    bp = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.collided = False
    sensor.other_type_id = None

    def _on_collision(event):
        if sensor.collided:
            return
        sensor.collided = True
        try:
            sensor.other_type_id = event.other_actor.type_id
        except Exception:
            sensor.other_type_id = None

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


def _require_blueprint(bp_lib, bp_id: str):
    matches = bp_lib.filter(bp_id)
    if not matches:
        vehicles = sorted({bp.id for bp in bp_lib.filter("vehicle.*")})
        walkers = sorted({bp.id for bp in bp_lib.filter("walker.pedestrian.*")})
        raise RuntimeError(
            f"blueprint {bp_id!r} not found; available vehicle.*={vehicles}, "
            f"walker.pedestrian.*={walkers}"
        )
    return matches[0]


def _ped_transform(map_, spawn, ped_cross_at_m: float, ped_start_lateral_m: float):
    """Walker on the RIGHT of the ego lane at ped_cross_at_m ahead of spawn."""
    wp0 = map_.get_waypoint(spawn.location, project_to_road=True)
    cross_wp = _walk_waypoint(wp0, float(ped_cross_at_m))
    tf = cross_wp.transform
    right = tf.get_right_vector()
    lat = float(ped_start_lateral_m)
    tf.location.x += right.x * lat
    tf.location.y += right.y * lat
    tf.location.z += 0.1
    # Face left (toward lane): opposite of right
    left_yaw = math.degrees(math.atan2(-right.y, -right.x))
    tf.rotation.yaw = left_yaw
    return tf, cross_wp, right


def _signed_lateral_from_lane(map_, loc_xyz, lane_wp) -> float:
    """Signed lateral metres from lane centre (+ = right)."""
    right = lane_wp.transform.get_right_vector()
    dx = float(loc_xyz[0]) - lane_wp.transform.location.x
    dy = float(loc_xyz[1]) - lane_wp.transform.location.y
    return float(dx * right.x + dy * right.y)


def _longitudinal_gap_to_point(ego, point_xyz) -> float | None:
    """Gap from ego front bumper to point along ego forward; None if behind bumper."""
    ego_xyz = _actor_xyz(ego)
    yaw = math.radians(_actor_yaw(ego))
    fx, fy = math.cos(yaw), math.sin(yaw)
    extent_x = float(_actor_extent(ego)[0])
    proj = (float(point_xyz[0]) - ego_xyz[0]) * fx + (float(point_xyz[1]) - ego_xyz[1]) * fy
    gap = proj - extent_x
    if gap < 0.0:
        return None
    return float(gap)


def _velocity_along_yaw(actor, yaw_deg: float) -> float:
    v = actor.get_velocity()
    yaw = math.radians(float(yaw_deg))
    fx, fy = math.cos(yaw), math.sin(yaw)
    return float(v.x * fx + v.y * fy)


def _ego_lane_wp_near(map_, ego_wp, location):
    """Waypoint on the ego's lane nearest to location (for cut-in settle check)."""
    wp = map_.get_waypoint(location, project_to_road=True)
    if wp is not None and wp.road_id == ego_wp.road_id and wp.lane_id == ego_wp.lane_id:
        return wp
    if wp is not None:
        for adj in (wp.get_left_lane(), wp.get_right_lane()):
            if (
                adj is not None
                and adj.road_id == ego_wp.road_id
                and adj.lane_id == ego_wp.lane_id
            ):
                return adj
    return ego_wp


def _dist_to_ego_lane_centre(map_, ego, other) -> float:
    ego_wp = map_.get_waypoint(ego.get_location(), project_to_road=True)
    other_loc = other.get_location()
    lane_wp = _ego_lane_wp_near(map_, ego_wp, other_loc)
    right = lane_wp.transform.get_right_vector()
    dx = other_loc.x - lane_wp.transform.location.x
    dy = other_loc.y - lane_wp.transform.location.y
    return abs(float(dx * right.x + dy * right.y))


def pure_pursuit_steer(
    alpha_rad: float,
    lookahead_m: float,
    wheelbase_m: float = 2.8,
    max_steer_rad: float = math.radians(70),
    limit: float = 0.6,
) -> float:
    """Map heading error alpha to a clamped steer command in [-limit, limit]."""
    delta = math.atan2(2.0 * wheelbase_m * math.sin(alpha_rad), lookahead_m)
    return max(-limit, min(limit, delta / max_steer_rad))


def _empty_brake_meta(sched: dict | None) -> dict:
    return {
        "braked": False,
        "t_brake_s": None if sched is None else float(sched["t_brake_s"]),
        "brake": None if sched is None else float(sched["brake"]),
        "ego_decel_mps2_measured": None,
        "impact_speed_mps": None,
        "impact_rel_speed_mps": None,
        "collision_other_actor": None,
    }


def run_fcw_capture(
    protocol: dict,
    out: Path,
    host: str,
    port: int,
    max_episodes: int | None,
    resume: bool = False,
    brake_schedule: dict | None = None,
    episodes_filter: list[str] | None = None,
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
    sched_all = brake_schedule or {}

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

        probe_chain_m = float(protocol.get("probe_chain_m", 450))
        probe_ahead_m = protocol.get("probe_ahead_m", [0, 150, 300])
        spawn_take = int(protocol.get("spawn_take", 4))

        scored, _ = select_spawn_points(
            world, carla, protocol, None, None, probe_chain_m=probe_chain_m,
        )
        bp_lib = world.get_blueprint_library()
        ego_bp_id = str(protocol["ego_blueprint"])
        ego_bp = _require_blueprint(bp_lib, ego_bp_id)
        plan = build_fcw_plan(protocol)
        if episodes_filter is not None:
            wanted = set(episodes_filter)
            plan = [ep for ep in plan if ep["episode"] in wanted]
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
            probe = _probe_spawn(
                world, carla, ego, sem, world.get_map(), sp,
                protocol["camera"]["mount_xyz_m"],
                probe_ahead_m=probe_ahead_m,
            )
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
            if len(selected_spawns) >= spawn_take:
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
            is_ped = scenario == "PED"
            is_cutin = scenario == "CUTIN_CLOSE"
            # braking-lead variant (CCRb / MOTO with follow_gap_m + lead_brake)
            is_ccrb = ep.get("follow_gap_m") is not None and ep.get("lead_brake") is not None
            is_stationary_lead = (
                not is_ped and not is_cutin and not is_ccrb and lead_kmh == 0.0
            )
            sched = sched_all.get(ep_name)

            if lead_bp_id not in lead_bp_cache:
                lead_bp_cache[lead_bp_id] = _require_blueprint(bp_lib, lead_bp_id)
            lead_bp = lead_bp_cache[lead_bp_id]

            if ep_name in done_rows:
                rows = done_rows[ep_name]
                n_imgs = len(list((frames_dir / ep_name).glob("*.jpg")))
                if n_imgs != len(rows):
                    raise RuntimeError(f"resume: {ep_name} has {n_imgs} images but {len(rows)} rows")
                if lead_bp_id not in vehicle_bbox and not is_ped:
                    tmp = world.spawn_actor(lead_bp, spawn)
                    vehicle_bbox[lead_bp_id] = _bbox_entry(tmp)
                    tmp.destroy()
                n_frames += len(rows)
                meta = {
                    "name": ep_name,
                    "scenario": scenario,
                    "n_frames": len(rows),
                    "collision": False,
                    "min_gap_m": min((r["gt_gap_m"] for r in rows if r.get("gt_gap_m") is not None), default=None),
                    "lead_decel_mps2": None,
                    "ego_speed_at_end_mps": rows[-1]["gt_speed_mps"] if rows else None,
                    "resumed_from_previous_run": True,
                }
                meta.update(_empty_brake_meta(sched))
                episode_meta.append(meta)
                resumed.append(ep_name)
                continue

            map_ = world.get_map()
            other_on_left = True
            cross_wp = None
            ped_right = None
            lead = None
            walker = None

            if is_ped:
                ped_tf, cross_wp, ped_right = _ped_transform(
                    map_, spawn,
                    float(ep["ped_cross_at_m"]),
                    float(ep["ped_start_lateral_m"]),
                )
                walker = world.spawn_actor(lead_bp, ped_tf)
                ego = world.spawn_actor(ego_bp, spawn)
                actors.extend([walker, ego])
                hazard = walker
            elif is_cutin:
                for k in range(len(selected_spawns)):
                    cand = selected_spawns[(episode_idx + k) % len(selected_spawns)]
                    try:
                        other_tf, other_on_left = _adjacent_transform(
                            map_, cand, float(ep["other_ahead_m"]),
                        )
                    except RuntimeError:
                        continue
                    spawn = cand
                    break
                else:
                    raise RuntimeError(f"{ep_name}: no selected spawn has a same-direction adjacent lane")
                lead = world.spawn_actor(lead_bp, other_tf)
                ego = world.spawn_actor(ego_bp, spawn)
                actors.extend([lead, ego])
                if lead_bp_id not in vehicle_bbox:
                    vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                hazard = lead
            else:
                if is_ccrb:
                    spawn_gap = float(ep["follow_gap_m"]) + 10.0
                else:
                    spawn_gap = float(ep["initial_gap_m"])
                lead_tf = _lead_transform_ahead(map_, spawn, spawn_gap)
                lead = world.spawn_actor(lead_bp, lead_tf)
                ego = world.spawn_actor(ego_bp, spawn)
                actors.extend([lead, ego])
                if lead_bp_id not in vehicle_bbox:
                    vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                hazard = lead

            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)

            world.set_weather(_weather_by_name(carla, weather["name"]))

            if is_ped:
                walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
            elif is_stationary_lead:
                lead.set_autopilot(False)
                lead.apply_control(carla.VehicleControl(hand_brake=True))
            else:
                lead.set_autopilot(True, tm.get_port())
                tm.set_desired_speed(lead, lead_kmh)
                tm.auto_lane_change(lead, False)
                tm.ignore_lights_percentage(lead, 100)
                tm.ignore_signs_percentage(lead, 100)
                if is_cutin:
                    tm.ignore_vehicles_percentage(lead, 100)

            ego.set_autopilot(True, tm.get_port())
            tm.set_desired_speed(ego, ego_kmh)
            tm.auto_lane_change(ego, False)
            tm.ignore_lights_percentage(ego, 100)
            tm.ignore_signs_percentage(ego, 100)
            if is_ped:
                # TM otherwise slows/stops the ego for walkers -> pass 1 would not be "no reaction" (found on dev PED v1)
                tm.ignore_walkers_percentage(ego, 100)
            if is_ccrb:
                tm.distance_to_leading_vehicle(ego, float(ep["follow_gap_m"]))
            else:
                # CCR / MOTO approach, PED, CUTIN_CLOSE: ego does not react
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

            ego_braking = False
            ego_brake_onset_s = None
            ego_speed_at_brake = None
            ego_speed_after_brake = None
            ego_decel_elapsed = None
            slow_ticks = 0
            impact_speed_mps = None
            impact_rel_speed_mps = None
            collision_other_actor = None

            ped_walking = False
            cutin_forced = False
            cutin_braking = False
            cutin_done_s = None
            trigger_dist = float(ep["trigger_dist_m"]) if is_ped else None
            ped_speed_mps = float(ep["ped_speed_kmh"]) / 3.6 if is_ped else None

            for tick in range(n_ticks):
                t_s = tick * dt

                if is_ccrb and not braking and t_s + 1e-9 >= cruise_s:
                    braking = True
                    brake_onset_s = t_s
                    lead_speed_at_onset = _velocity_norm(lead)
                    lead.set_autopilot(False)
                    tm.ignore_vehicles_percentage(ego, 100)

                if is_ped and not ped_walking and cross_wp is not None:
                    gap_to_cross = _longitudinal_gap_to_point(
                        ego,
                        (cross_wp.transform.location.x, cross_wp.transform.location.y, cross_wp.transform.location.z),
                    )
                    # gap_to_cross is bumper-to-point; treat remaining approach distance via ego centre proj
                    ego_xyz = _actor_xyz(ego)
                    yaw = math.radians(_actor_yaw(ego))
                    fx, fy = math.cos(yaw), math.sin(yaw)
                    along = (
                        (cross_wp.transform.location.x - ego_xyz[0]) * fx
                        + (cross_wp.transform.location.y - ego_xyz[1]) * fy
                    )
                    if along <= trigger_dist + 1e-9:
                        ped_walking = True
                    _ = gap_to_cross  # kept for clarity; trigger uses along

                if is_cutin and lead is not None:
                    if not cutin_forced:
                        gap = bumper_gap_m(
                            _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                            _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                        )
                        if gap >= float(ep["cut_gap_m"]):
                            lead.set_autopilot(False)
                            cutin_forced = True
                            cutin_done_s = t_s
                    elif not cutin_braking:
                        if _dist_to_ego_lane_centre(map_, ego, lead) <= 0.8:
                            cutin_braking = True

                # hazard controls (before world tick)
                if is_ped:
                    if ped_walking:
                        left = carla.Vector3D(-ped_right.x, -ped_right.y, 0.0)
                        walker.apply_control(carla.WalkerControl(direction=left, speed=ped_speed_mps))
                    else:
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
                elif is_stationary_lead:
                    lead.apply_control(carla.VehicleControl(hand_brake=True))
                elif is_ccrb and braking:
                    lead.apply_control(carla.VehicleControl(throttle=0.0, brake=float(ep["lead_brake"])))
                elif is_cutin and cutin_forced:
                    other_loc = lead.get_location()
                    ego_wp = map_.get_waypoint(ego.get_location(), project_to_road=True)
                    lane_wp = _ego_lane_wp_near(map_, ego_wp, other_loc)
                    speed_mps = _velocity_norm(lead)
                    lookahead_m = max(6.0, 0.8 * speed_mps)
                    nxt = lane_wp.next(lookahead_m)
                    target_wp = nxt[0] if nxt else lane_wp
                    target_loc = target_wp.transform.location
                    fwd = lead.get_transform().get_forward_vector()
                    dx = float(target_loc.x - other_loc.x)
                    dy = float(target_loc.y - other_loc.y)
                    alpha = math.atan2(
                        float(fwd.x) * dy - float(fwd.y) * dx,
                        float(fwd.x) * dx + float(fwd.y) * dy,
                    )
                    steer = pure_pursuit_steer(alpha, lookahead_m)
                    if cutin_braking:
                        lead.apply_control(
                            carla.VehicleControl(
                                throttle=0.0,
                                steer=steer,
                                brake=float(ep["other_brake"]),
                            )
                        )
                    else:
                        v_target = (ego_kmh + float(ep["other_kmh_delta"])) / 3.6
                        throttle = max(0.0, min(0.75, 0.6 * (v_target - speed_mps)))
                        lead.apply_control(
                            carla.VehicleControl(throttle=throttle, steer=steer, brake=0.0)
                        )

                # pass-2 ego brake schedule
                if sched is not None and t_s + 1e-9 >= float(sched["t_brake_s"]):
                    if not ego_braking:
                        ego.set_autopilot(False)
                        ego_braking = True
                        ego_brake_onset_s = t_s
                        ego_speed_at_brake = _velocity_norm(ego)
                    ego.apply_control(
                        carla.VehicleControl(
                            throttle=0.0, brake=float(sched["brake"]), steer=0.0,
                        )
                    )

                frame_id = world.tick()
                ego_speed_end = _velocity_norm(ego)

                if is_ped:
                    w_xyz = _actor_xyz(walker)
                    gt_gap = _longitudinal_gap_to_point(ego, w_xyz)
                    lead_speed = _velocity_along_yaw(walker, _actor_yaw(ego))
                    ego_wp = map_.get_waypoint(ego.get_location(), project_to_road=True)
                    ped_lateral_m = _signed_lateral_from_lane(map_, w_xyz, ego_wp)
                else:
                    gt_gap = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                    )
                    lead_speed = _velocity_norm(lead)
                    ped_lateral_m = None
                    if is_cutin and _dist_to_ego_lane_centre(map_, ego, lead) > 1.0:
                        # not (yet) in the ego lane: no in-path gap (keeps GT TTC / stop condition meaningful)
                        gt_gap = None

                if gt_gap is not None and gt_gap < min_gap:
                    min_gap = gt_gap

                if collision.collided and not collided:
                    collided = True
                    impact_speed_mps = float(ego_speed_end)
                    impact_rel_speed_mps = float(ego_speed_end) - float(lead_speed)
                    collision_other_actor = collision.other_type_id
                elif collision.collided:
                    collided = True

                if is_ccrb and braking and lead_speed_at_onset is not None and brake_onset_s is not None:
                    elapsed_brake = t_s - brake_onset_s
                    if elapsed_brake <= 2.0 + 1e-9:
                        lead_speed_after = _velocity_norm(lead)
                        lead_decel_elapsed = elapsed_brake

                if ego_braking and ego_speed_at_brake is not None and ego_brake_onset_s is not None:
                    elapsed_ego = t_s - ego_brake_onset_s
                    if elapsed_ego <= 1.0 + 1e-9:
                        ego_speed_after_brake = ego_speed_end
                        ego_decel_elapsed = elapsed_ego

                if ego_braking:
                    if ego_speed_end < 0.1:
                        slow_ticks += 1
                    else:
                        slow_ticks = 0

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
                    elif is_cutin:
                        phase = "cutin" if cutin_forced else "approach"
                    elif is_ped:
                        phase = "cross" if ped_walking else "approach"
                    else:
                        phase = "approach"
                    row = {
                        "episode": ep_name,
                        "frame_file": frame_rel,
                        "frame_id": f"{ep_name}_{saved:06d}",
                        "t_s": t_s,
                        "gt_speed_mps": ego_speed_end,
                        "lead_speed_mps": lead_speed,
                        "gt_gap_m": gt_gap,
                        "weather": weather["name"],
                        "weather_adverse": bool(weather.get("adverse", False)),
                        "lead_blueprint": lead_bp_id,
                        "scenario": scenario,
                        "phase": phase,
                        "ego_kmh_target": ego_kmh,
                        "lead_kmh_target": lead_kmh,
                    }
                    if is_ped:
                        row["ped_lateral_m"] = ped_lateral_m
                    if brake_schedule is not None:
                        row["ego_braking"] = bool(ego_braking)
                    rows.append(row)
                    saved += 1
                    n_frames += 1

                if ego_braking and ego_brake_onset_s is not None:
                    stop = (
                        collided
                        or slow_ticks >= 10
                        or (t_s - ego_brake_onset_s >= brake_extra_s - 1e-9)
                    )
                else:
                    stop = collided or (gt_gap is not None and gt_gap <= 0.5)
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

            ego_decel = None
            if (
                ego_braking
                and ego_speed_at_brake is not None
                and ego_speed_after_brake is not None
                and ego_decel_elapsed
                and ego_decel_elapsed > 1e-9
            ):
                ego_decel = (float(ego_speed_at_brake) - float(ego_speed_after_brake)) / float(ego_decel_elapsed)

            with frames_path.open("a", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            meta = {
                "name": ep_name,
                "scenario": scenario,
                "n_frames": len(rows),
                "collision": bool(collided),
                "min_gap_m": None if min_gap == float("inf") else float(min_gap),
                "lead_decel_mps2": lead_decel,
                "ego_speed_at_end_mps": float(ego_speed_end),
                "braked": bool(ego_braking),
                "t_brake_s": None if sched is None else float(sched["t_brake_s"]),
                "brake": None if sched is None else float(sched["brake"]),
                "ego_decel_mps2_measured": ego_decel,
                "impact_speed_mps": impact_speed_mps,
                "impact_rel_speed_mps": impact_rel_speed_mps,
                "collision_other_actor": collision_other_actor,
            }
            if is_cutin:
                meta["cutin_done_s"] = cutin_done_s
            episode_meta.append(meta)

            rgb.stop()
            rgb.destroy()
            actors.remove(rgb)
            collision.stop()
            collision.destroy()
            actors.remove(collision)
            if hazard is not None:
                hazard.destroy()
                actors.remove(hazard)
            ego.destroy()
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
    ap.add_argument(
        "--episodes",
        nargs="+",
        default=None,
        help="run only these episode names (others skipped, not resumed)",
    )
    ap.add_argument(
        "--brake-schedule",
        default=None,
        help="JSON object or path: {episode: {t_brake_s, brake}} for pass-2 braking",
    )
    args = ap.parse_args(argv)

    with args.protocol.open(encoding="utf-8") as f:
        protocol = json.load(f)

    plan = build_fcw_plan(protocol)
    brake_sched = None
    if args.brake_schedule is not None:
        raw = _load_brake_schedule_arg(args.brake_schedule)
        known = {ep["episode"] for ep in plan}
        brake_sched = parse_brake_schedule(raw, known_episodes=known)

    if args.dry_run:
        if args.episodes is not None:
            wanted = set(args.episodes)
            plan = [ep for ep in plan if ep["episode"] in wanted]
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
        protocol, args.out, args.host, args.port, args.max_episodes,
        resume=args.resume,
        brake_schedule=brake_sched,
        episodes_filter=args.episodes,
    )
    print(json.dumps({
        "out": str(args.out),
        "n_episodes": report["n_episodes"],
        "frames": report["frames"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
