"""CARLA safe-gap capture per protocol (lazy carla import; offline research tooling).

Lead speed profile: cruise at target for ``cruise_s``, then brake (desired speed =
``max(10, v + brake_to_kmh_delta)``) for ``hold_s``, then restore the lead desired
speed to the cruise speed for the remainder of ``episode_s``.

  python scripts/risk/carla_safe_gap_capture.py --protocol <json> --rule <json> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import time
from pathlib import Path

import importlib.util
import sys as _sys
_GEOM = Path(__file__).resolve().with_name("carla_safe_gap_geometry.py")
_gspec = importlib.util.spec_from_file_location("carla_safe_gap_geometry", _GEOM)
_gmod = importlib.util.module_from_spec(_gspec)
_sys.modules["carla_safe_gap_geometry"] = _gmod
_gspec.loader.exec_module(_gmod)
bumper_gap_m = _gmod.bumper_gap_m
road_fraction = _gmod.road_fraction
sim_gps_series = _gmod.sim_gps_series

NOTE = "offline research analysis; not a real-vehicle safety system"

CAMERA_PROFILE_V1_KEYS = (
    "schema",
    "camera_id",
    "image_width",
    "image_height",
    "fx",
    "fy",
    "cx",
    "cy",
    "distortion_coefficients",
    "camera_height_m",
    "camera_pitch_deg",
    "camera_yaw_deg",
    "camera_roll_deg",
    "camera_offset_from_vehicle_center_m",
    "calibration_method",
    "calibration_error",
    "calibration_valid",
    "source",
)


def wait_for_frame(q, frame_id: int, timeout_s: float = 10.0):
    """Drain ``q`` until an item with ``.frame == frame_id``; drop older frames.

    Works with any object that has a ``.frame`` attribute. Raises ``RuntimeError``
    on timeout or if a newer frame arrives before the requested one.
    """
    deadline = time.monotonic() + float(timeout_s)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"timeout waiting for sensor frame {frame_id}")
        try:
            item = q.get(timeout=remaining)
        except queue.Empty as exc:
            raise RuntimeError(f"timeout waiting for sensor frame {frame_id}") from exc
        item_frame = int(item.frame)
        if item_frame == int(frame_id):
            return item
        if item_frame < int(frame_id):
            continue
        raise RuntimeError(
            f"missed sensor frame {frame_id}; got newer frame {item_frame}"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jpeg(img, dest: Path, quality: int = 92) -> None:
    """Encode a CARLA BGRA camera image as a real JPEG (save_to_disk writes PNG data regardless of the .jpg suffix)."""
    import cv2
    import numpy as np
    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))[:, :, :3]
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"jpeg encode failed for {dest}")
    dest.write_bytes(buf.tobytes())


def _free_gb(path: Path) -> float:
    import shutil
    return shutil.disk_usage(path).free / 1e9


def _import_carla():
    import carla  # noqa: WPS433 — lazy; capture-only
    return carla


def _weather_by_name(carla, name: str):
    presets = getattr(carla, "WeatherParameters", None)
    if presets is not None and hasattr(presets, name):
        return getattr(presets, name)
    # fallback ClearNoon-like
    return carla.WeatherParameters.ClearNoon


def _required_gap_from_rule(speed_kmh: float, rule: dict) -> float:
    from adas_baselines.risk.safe_gap import required_gap_m
    gap, _, _ = required_gap_m(float(speed_kmh) / 3.6, rule, adverse=False)
    assert gap is not None
    return float(gap)


def build_camera_profile(protocol: dict) -> dict:
    cam = protocol["camera"]
    w = int(cam["width"])
    h = int(cam["height"])
    fov = float(cam["fov_deg"])
    fx = fy = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    _mx, _my, mz = cam["mount_xyz_m"]
    return {
        "schema": "camera-profile-v1",
        "camera_id": "carla_safe_gap_v1",
        "image_width": w,
        "image_height": h,
        "fx": fx,
        "fy": fy,
        "cx": w / 2.0,
        "cy": h / 2.0,
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": float(mz),
        "camera_pitch_deg": -float(cam["pitch_deg"]),  # CARLA pitch < 0 = looking down; camera-profile-v1 pitch > 0 = looking down
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "CARLA exact pinhole",
        "calibration_error": 0.0,
        "calibration_valid": True,
        "source": "CARLA 0.9.16 Town04",
    }


def select_spawn_points(
    world, carla, protocol: dict, ego_bp, sem_bp, probe_chain_m: float = 450.0,
) -> tuple[list, list]:
    """Pick spawn points with a junction-free waypoint chain of at least probe_chain_m."""
    carla_cfg = protocol["carla"]
    chain_m = float(protocol.get("probe_chain_m", probe_chain_m))
    map_ = world.get_map()
    spawns = list(map_.get_spawn_points())
    scored = []
    for sp in spawns:
        wp = map_.get_waypoint(sp.location, project_to_road=True)
        if wp is None:
            continue
        # chain ahead without junction >= probe_chain_m (default 450 m)
        dist = 0.0
        cur = wp
        ok = True
        while dist < chain_m:
            nxt = cur.next(2.0)
            if not nxt:
                ok = False
                break
            cur = nxt[0]
            if cur.is_junction:
                ok = False
                break
            dist += 2.0
        if not ok:
            continue
        scored.append((wp.road_id, wp.lane_id, wp.s, sp, wp))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))

    # probe helpers created lazily by caller; here we only filter by waypoint chain
    # Full probe is done in run_capture with a temporary ego+camera
    return scored, spawns


def _semantic_tags(image):
    import numpy as np
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
        (image.height, image.width, 4)
    )
    return arr[:, :, 2]


def _probe_spawn(
    world, carla, ego, sem_cam, map_, spawn_tf, mount, probe_ahead_m=None,
) -> dict:
    aheads = (
        [float(x) for x in probe_ahead_m]
        if probe_ahead_m is not None
        else [0.0, 150.0, 300.0]
    )
    results = []
    wp0 = map_.get_waypoint(spawn_tf.location, project_to_road=True)
    for ahead_m in aheads:
        wp = wp0
        travelled = 0.0
        while travelled < ahead_m - 1e-6:
            nxt = wp.next(min(2.0, ahead_m - travelled))
            if not nxt:
                break
            step = min(2.0, ahead_m - travelled)
            wp = nxt[0]
            travelled += step
        tf = wp.transform
        tf.location.z += 0.5
        ego.set_transform(tf)
        frame_id = world.tick()
        image = wait_for_frame(sem_cam.queue, frame_id, timeout_s=10.0)
        if image is None:
            raise RuntimeError(f"no semantic image for probe frame {frame_id}")
        tags = _semantic_tags(image)
        frac = road_fraction(tags)
        results.append({"ahead_m": ahead_m, "road_fraction": frac})
    return {"ok": all(r["road_fraction"] >= 0.2 for r in results), "probes": results}


def _attach_rgb(world, carla, ego, protocol: dict):
    cam = protocol["camera"]
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(int(cam["width"])))
    bp.set_attribute("image_size_y", str(int(cam["height"])))
    bp.set_attribute("fov", str(float(cam["fov_deg"])))
    mx, my, mz = cam["mount_xyz_m"]
    tf = carla.Transform(
        carla.Location(x=float(mx), y=float(my), z=float(mz)),
        carla.Rotation(pitch=float(cam["pitch_deg"])),
    )
    sensor = world.spawn_actor(bp, tf, attach_to=ego)
    q: queue.Queue = queue.Queue()

    def _on_image(img):
        q.put(img)

    sensor.listen(_on_image)
    sensor.queue = q
    return sensor


def _attach_semantic(world, carla, ego, protocol: dict):
    cam = protocol["camera"]
    bp = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
    bp.set_attribute("image_size_x", str(int(cam["width"])))
    bp.set_attribute("image_size_y", str(int(cam["height"])))
    bp.set_attribute("fov", str(float(cam["fov_deg"])))
    mx, my, mz = cam["mount_xyz_m"]
    tf = carla.Transform(
        carla.Location(x=float(mx), y=float(my), z=float(mz)),
        carla.Rotation(pitch=float(cam["pitch_deg"])),
    )
    sensor = world.spawn_actor(bp, tf, attach_to=ego)
    q: queue.Queue = queue.Queue()

    def _on_image(img):
        q.put(img)

    sensor.listen(_on_image)
    sensor.queue = q
    return sensor


def _velocity_norm(actor) -> float:
    v = actor.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def _actor_extent(actor):
    bb = actor.bounding_box.extent
    return (float(bb.x), float(bb.y), float(bb.z))


def _actor_xyz(actor):
    loc = actor.get_transform().location
    return (float(loc.x), float(loc.y), float(loc.z))


def _actor_yaw(actor) -> float:
    return float(actor.get_transform().rotation.yaw)


def _actor_bbox_center_offset(actor):
    loc = actor.bounding_box.location
    return (float(loc.x), float(loc.y), float(loc.z))


def _blueprint_short(bp_id: str) -> str:
    return bp_id.rsplit(".", 1)[-1]


def _ego_blueprint_id(protocol: dict) -> str:
    return str(protocol.get("ego_blueprint") or "vehicle.tesla.model3")


def _default_lead_blueprint_id() -> str:
    return "vehicle.audi.tt"


def resolve_lead_blueprints(protocol: dict, bp_lib) -> tuple[list[str], list[str]]:
    """Return (available, missing) for ``protocol['lead_blueprints']`` via ``bp_lib.filter``."""
    ids = protocol.get("lead_blueprints")
    if not ids:
        return [], []
    available: list[str] = []
    missing: list[str] = []
    for bp_id in ids:
        if bp_lib.filter(bp_id):
            available.append(str(bp_id))
        else:
            missing.append(str(bp_id))
    return available, missing


def build_episode_plan_legacy(protocol: dict) -> list[dict]:
    """v2–v5 plan: weathers × speeds_kmh × gap_multipliers (outer weather).

    Episode names: ``ep{idx:03d}_{weather}_{speed}kmh_x{gap}`` (no blueprint suffix).
    """
    weathers = protocol["weathers"]
    speeds = protocol["speeds_kmh"]
    multipliers = protocol["gap_multipliers"]
    lead_bp = _default_lead_blueprint_id()
    episodes: list[dict] = []
    idx = 0
    for weather in weathers:
        for speed_kmh in speeds:
            for mult in multipliers:
                ep_name = f"ep{idx:03d}_{weather['name']}_{int(speed_kmh)}kmh_x{mult}"
                episodes.append({
                    "episode": ep_name,
                    "weather": weather,
                    "speed_kmh": speed_kmh,
                    "gap_multiplier": mult,
                    "lead_blueprint": lead_bp,
                })
                idx += 1
    return episodes


def build_episode_plan(
    protocol: dict,
    *,
    available_leads: list[str] | None = None,
    missing_leads: list[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Build the capture episode plan.

    Without ``lead_blueprints``: same order/names as ``build_episode_plan_legacy``.

    With ``lead_blueprints``: available leads (list order) × speeds × gaps; weather by
    episode-index parity (even → weathers[0], odd → weathers[1]); names end with
    ``_{short}`` where short is the blueprint id after the last dot.

    When ``available_leads`` is None (e.g. dry-run), all listed blueprints are treated
    as available. Returns ``(episodes, missing_lead_blueprints)``.
    """
    lead_bps = protocol.get("lead_blueprints")
    if not lead_bps:
        return build_episode_plan_legacy(protocol), []

    if available_leads is None:
        available = [str(x) for x in lead_bps]
        missing = list(missing_leads or [])
    else:
        available = [str(x) for x in available_leads]
        missing = list(missing_leads or [])

    weathers = protocol["weathers"]
    speeds = protocol["speeds_kmh"]
    multipliers = protocol["gap_multipliers"]
    episodes: list[dict] = []
    idx = 0
    for bp_id in available:
        short = _blueprint_short(bp_id)
        for speed_kmh in speeds:
            for mult in multipliers:
                weather = weathers[0] if idx % 2 == 0 else weathers[1]
                ep_name = (
                    f"ep{idx:03d}_{weather['name']}_{int(speed_kmh)}kmh_x{mult}_{short}"
                )
                episodes.append({
                    "episode": ep_name,
                    "weather": weather,
                    "speed_kmh": speed_kmh,
                    "gap_multiplier": mult,
                    "lead_blueprint": bp_id,
                })
                idx += 1
    return episodes, missing


def _bbox_entry(actor) -> dict:
    return {
        "extent_xyz": list(_actor_extent(actor)),
        "center_offset_xyz": list(_actor_bbox_center_offset(actor)),
    }


def run_capture(
    protocol: dict,
    rule: dict,
    out: Path,
    host: str,
    port: int,
    max_episodes: int | None,
    gps_sigma: float | None,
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

    sim_gps = protocol["sim_gps"]
    sigma = sim_gps.get("noise_sigma_mps")
    if not isinstance(sigma, (int, float)):
        if gps_sigma is None:
            raise SystemExit("--gps-sigma is required when protocol sim_gps.noise_sigma_mps is not numeric")
        sigma = float(gps_sigma)
    else:
        sigma = float(sigma)

    probe_report = {"candidates": [], "selected": []}
    episode_rows: dict[str, list[dict]] = {}
    n_frames = 0
    episode_meta = []
    # --resume after a client crash: episodes whose rows are in frames.jsonl (written only when an episode
    # completes) are kept; same episode index -> same spawn point and noise seed. Traffic-manager RNG state is
    # not restored, so resumed episodes are valid protocol data but not bit-identical to an uninterrupted run.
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
        ego_bp_id = _ego_blueprint_id(protocol)
        ego_bp = bp_lib.filter(ego_bp_id)[0]
        multi_lead = bool(protocol.get("lead_blueprints"))
        if multi_lead:
            available_leads, missing_leads = resolve_lead_blueprints(protocol, bp_lib)
        else:
            available_leads, missing_leads = [], []
        plan, missing_leads = build_episode_plan(
            protocol,
            available_leads=available_leads if multi_lead else None,
            missing_leads=missing_leads if multi_lead else None,
        )
        if max_episodes is not None:
            plan = plan[: max_episodes]
        lead_bp_cache: dict[str, object] = {}

        # road-fraction probe with temporary ego
        selected_spawns = []
        skip_first = int(protocol.get("route_skip_first", 0))
        skipped = 0
        vehicle_bbox: dict[str, dict] = {}
        for road_id, lane_id, s, sp, wp in scored:
            ego = world.spawn_actor(ego_bp, sp)
            actors.append(ego)
            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)
            sem = _attach_semantic(world, carla, ego, protocol)
            actors.append(sem)
            world.tick()  # allow sensor registration; drain before probe
            while not sem.queue.empty():
                try:
                    sem.queue.get_nowait()
                except queue.Empty:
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
            if probe["ok"]:
                if skipped < skip_first:
                    skipped += 1
                    probe_report.setdefault("skipped", []).append({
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

        lead_prof = protocol["lead_profile"]
        record_every = int(carla_cfg["record_every_ticks"])
        dt = float(carla_cfg["fixed_delta_seconds"])
        noise_seed = int(sim_gps["noise_seed"])

        for episode_idx, ep in enumerate(plan):
            if _free_gb(out) < 3.0:
                raise RuntimeError(f"less than 3 GB free at {out}; stopping before episode {episode_idx}")
            weather = ep["weather"]
            speed_kmh = ep["speed_kmh"]
            mult = ep["gap_multiplier"]
            lead_bp_id = ep["lead_blueprint"]
            spawn = selected_spawns[episode_idx % len(selected_spawns)]
            target_gap = float(mult) * _required_gap_from_rule(float(speed_kmh), rule)
            ep_name = ep["episode"]
            ep_seed = noise_seed + episode_idx

            if lead_bp_id not in lead_bp_cache:
                lead_bp_cache[lead_bp_id] = bp_lib.filter(lead_bp_id)[0]
            lead_bp = lead_bp_cache[lead_bp_id]

            if ep_name in done_rows:
                rows = done_rows[ep_name]
                n_imgs = len(list((frames_dir / ep_name).glob("*.jpg")))
                if n_imgs != len(rows):
                    raise RuntimeError(f"resume: {ep_name} has {n_imgs} images but {len(rows)} rows")
                if lead_bp_id not in vehicle_bbox:  # bbox of a lead model captured before the crash
                    tmp = world.spawn_actor(lead_bp, spawn)
                    vehicle_bbox[lead_bp_id] = _bbox_entry(tmp)
                    tmp.destroy()
                episode_rows[ep_name] = rows
                n_frames += len(rows)
                meta = {"episode": ep_name, "weather": weather["name"], "speed_kmh": speed_kmh,
                        "gap_multiplier": mult, "target_gap_m": target_gap, "n_frames": len(rows),
                        "noise_seed": ep_seed, "resumed_from_previous_run": True}
                if multi_lead:
                    meta["lead_blueprint"] = lead_bp_id
                episode_meta.append(meta)
                resumed.append(ep_name)
                continue

            # spawn lead 2*target_gap ahead
            map_ = world.get_map()
            wp = map_.get_waypoint(spawn.location, project_to_road=True)
            ahead = 0.0
            lead_wp = wp
            while ahead < 2.0 * target_gap:
                nxt = lead_wp.next(2.0)
                if not nxt:
                    break
                lead_wp = nxt[0]
                ahead += 2.0
            lead_tf = lead_wp.transform
            lead_tf.location.z += 0.5
            lead = world.spawn_actor(lead_bp, lead_tf)
            ego = world.spawn_actor(ego_bp, spawn)
            actors.extend([lead, ego])
            if lead_bp_id not in vehicle_bbox:
                vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)

            lead.set_autopilot(True, tm.get_port())
            ego.set_autopilot(True, tm.get_port())
            tm.set_desired_speed(lead, float(speed_kmh))
            tm.set_desired_speed(ego, float(speed_kmh))
            tm.distance_to_leading_vehicle(ego, float(target_gap))
            tm.auto_lane_change(lead, False)
            tm.auto_lane_change(ego, False)
            tm.ignore_lights_percentage(lead, 100)
            tm.ignore_signs_percentage(lead, 100)

            world.set_weather(_weather_by_name(carla, weather["name"]))
            rgb = _attach_rgb(world, carla, ego, protocol)
            actors.append(rgb)

            rows: list[dict] = []
            episode_s = float(lead_prof["episode_s"])
            cruise_s = float(lead_prof["cruise_s"])
            hold_s = float(lead_prof["hold_s"])
            brake_delta = float(lead_prof["brake_to_kmh_delta"])
            n_ticks = int(round(episode_s / dt))
            saved = 0
            cruise_speed = float(speed_kmh)
            for tick in range(n_ticks):
                t_s = tick * dt
                if t_s >= cruise_s and t_s < cruise_s + hold_s + 1e-9:
                    tm.set_desired_speed(lead, max(10.0, cruise_speed + brake_delta))
                elif t_s >= cruise_s + hold_s:
                    # restore lead desired speed to cruise after hold
                    tm.set_desired_speed(lead, cruise_speed)
                frame_id = world.tick()
                if tick % record_every != 0:
                    # non-recorded ticks must still drain the RGB queue
                    wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                    continue
                img = wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                # per-episode folder; NNNNNN = 0-based contiguous record index
                ep_dir = frames_dir / ep_name
                ep_dir.mkdir(parents=True, exist_ok=True)
                frame_name = f"{saved:06d}.jpg"
                frame_rel = f"frames/{ep_name}/{frame_name}"
                dest = ep_dir / frame_name
                _write_jpeg(img, dest)
                if not dest.is_file():
                    raise RuntimeError(f"failed to save frame image: {dest}")
                gt_gap = bumper_gap_m(
                    _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                    _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                )
                row = {
                    "episode": ep_name,
                    "frame_file": frame_rel,
                    "frame_id": f"{ep_name}_{saved:06d}",
                    "t_s": t_s,
                    "gt_speed_mps": _velocity_norm(ego),
                    "lead_speed_mps": _velocity_norm(lead),
                    "gt_gap_m": gt_gap,
                    "weather": weather["name"],
                    "weather_adverse": bool(weather.get("adverse", False)),
                    "speed_kmh_target": float(speed_kmh),
                    "gap_multiplier": float(mult),
                    "target_gap_m": target_gap,
                }
                if multi_lead:
                    row["lead_blueprint"] = lead_bp_id
                rows.append(row)
                saved += 1
                n_frames += 1

            # sim GPS per latency, rewrite rows
            t_list = [r["t_s"] for r in rows]
            v_list = [r["gt_speed_mps"] for r in rows]
            for lat in sim_gps["latencies_s"]:
                series = sim_gps_series(
                    t_list, v_list,
                    rate_hz=float(sim_gps["rate_hz"]),
                    latency_s=float(lat),
                    sigma_mps=sigma,
                    seed=ep_seed,
                )
                key = f"sim_gps_speed_mps_L{float(lat):g}"
                for r, val in zip(rows, series):
                    r[key] = val
            for r in rows:
                r["sim_gps_sigma_mps"] = sigma
                # primary latency convenience field
                prim = float(sim_gps.get("primary_latency_s", 0.5))
                r["sim_gps_speed_mps"] = r.get(f"sim_gps_speed_mps_L{prim:g}")

            episode_rows[ep_name] = rows
            with frames_path.open("a", encoding="utf-8") as f:  # incremental: completed episodes survive a crash
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            meta = {
                "episode": ep_name,
                "weather": weather["name"],
                "speed_kmh": speed_kmh,
                "gap_multiplier": mult,
                "target_gap_m": target_gap,
                "n_frames": len(rows),
                "noise_seed": ep_seed,
            }
            if multi_lead:
                meta["lead_blueprint"] = lead_bp_id
            episode_meta.append(meta)

            rgb.stop()
            rgb.destroy()
            actors.remove(rgb)
            lead.destroy()
            ego.destroy()
            actors.remove(lead)
            actors.remove(ego)

        camera = build_camera_profile(protocol)
        with (out / "camera.json").open("w", encoding="utf-8") as f:
            json.dump(camera, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with (out / "probe.json").open("w", encoding="utf-8") as f:
            json.dump(probe_report, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with (out / "vehicle_bbox.json").open("w", encoding="utf-8") as f:
            json.dump(vehicle_bbox, f, indent=1, ensure_ascii=False)
            f.write("\n")
        report = {
            "note": NOTE,
            "episodes": episode_meta,
            "n_episodes": len(episode_meta),
            "frames": n_frames,
            "protocol_sha256": getattr(run_capture, "_protocol_sha", None),
            "rule_sha256": getattr(run_capture, "_rule_sha", None),
            "timings": {"wall_s": round(time.time() - t0, 3)},
            "gps_sigma_mps": sigma,
        }
        if multi_lead:
            report["missing_lead_blueprints"] = missing_leads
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
    ap.add_argument("--rule", type=Path, default=Path("configs/risk/safe_gap_rule_v1.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--gps-sigma", type=float, default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the episode plan without connecting to CARLA",
    )
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted capture: keep completed episodes (rows in frames.jsonl)")
    args = ap.parse_args(argv)

    with args.protocol.open(encoding="utf-8") as f:
        protocol = json.load(f)

    if args.dry_run:
        plan, missing = build_episode_plan(protocol)
        if args.max_episodes is not None:
            plan = plan[: args.max_episodes]
        for ep in plan:
            print(ep["episode"])
        if missing:
            print(json.dumps({"missing_lead_blueprints": missing}, indent=1), file=_sys.stderr)
        print(json.dumps({"n_episodes": len(plan), "dry_run": True}, indent=1))
        return 0

    if args.out.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {args.out}")
    if args.resume and (args.out / "capture_report.json").exists():
        raise SystemExit(f"{args.out} is complete (capture_report.json exists); nothing to resume")

    run_capture._protocol_sha = sha256_file(args.protocol)
    run_capture._rule_sha = sha256_file(args.rule)
    import sys
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from adas_baselines.risk.safe_gap import load_rule
    rule = load_rule(args.rule)

    report = run_capture(
        protocol, rule, args.out, args.host, args.port, args.max_episodes, args.gps_sigma,
        resume=args.resume,
    )
    print(json.dumps({
        "out": str(args.out),
        "n_episodes": report["n_episodes"],
        "frames": report["frames"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
