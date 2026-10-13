"""Reusable CARLA safe-gap scenario helpers (lazy ``carla`` import; research tooling only).

Thin layer over ``carla_safe_gap_capture.py`` (loaded via importlib, behaviour unchanged):
same camera mount, weather presets, lead-speed profile and traffic-manager speed controller.
Used by ``tools/carla_live_client.py``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_capture():
    name = "carla_safe_gap_capture"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / "carla_safe_gap_capture.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_cap = _load_capture()
build_camera_profile = _cap.build_camera_profile
wait_for_frame = _cap.wait_for_frame
bumper_gap_m = _cap.bumper_gap_m  # re-exported from carla_safe_gap_geometry
_attach_rgb = _cap._attach_rgb
_attach_semantic = _cap._attach_semantic
_weather_by_name = _cap._weather_by_name
_import_carla = _cap._import_carla
_velocity_norm = _cap._velocity_norm
_actor_extent = _cap._actor_extent
_actor_xyz = _cap._actor_xyz
_actor_yaw = _cap._actor_yaw
_probe_spawn = _cap._probe_spawn
select_spawn_points = _cap.select_spawn_points
_required_gap_from_rule = _cap._required_gap_from_rule


def load_protocol(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def episode_spec(protocol: dict, episode_index: int, rule: dict | None = None) -> dict:
    """Episode ``episode_index`` in capture order (weather > speed > gap multiplier)."""
    combos = [
        (w, s, m)
        for w in protocol["weathers"]
        for s in protocol["speeds_kmh"]
        for m in protocol["gap_multipliers"]
    ]
    idx = int(episode_index)
    if not 0 <= idx < len(combos):
        raise ValueError(f"episode_index {idx} out of range 0..{len(combos) - 1}")
    weather, speed, mult = combos[idx]
    spec = {
        "episode_index": idx,
        "episode": f"ep{idx:03d}_{weather['name']}_{int(speed)}kmh_x{mult}",
        "weather": weather["name"],
        "weather_adverse": bool(weather.get("adverse", False)),
        "speed_kmh": float(speed),
        "gap_multiplier": float(mult),
        "target_gap_m": None,
    }
    if rule is not None:
        spec["target_gap_m"] = float(mult) * _required_gap_from_rule(float(speed), rule)
    return spec


@dataclass
class SyncWorld:
    carla: object
    client: object
    world: object
    tm: object
    original_settings: object
    dt: float


def setup_sync_world(client, protocol: dict) -> SyncWorld:
    """Load the protocol map and switch world + traffic manager to synchronous mode."""
    carla = _import_carla()
    cfg = protocol["carla"]
    client.set_timeout(120.0)
    world = client.get_world()
    # an interrupted previous client can leave the server in synchronous mode (load_world then times out
    # waiting for a tick): go back to async first, and reuse the world when the map is already loaded
    settings = world.get_settings()
    if settings.synchronous_mode:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        client.get_trafficmanager().set_synchronous_mode(False)
    if not world.get_map().name.split("/")[-1].startswith(str(cfg["map"])):
        world = client.load_world(cfg["map"])
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(cfg["fixed_delta_seconds"])
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(int(cfg["seed"]))
    return SyncWorld(carla, client, world, tm, original, float(cfg["fixed_delta_seconds"]))


def select_spawns(sw: SyncWorld, protocol: dict, max_points: int = 4, probe: bool = True) -> list:
    """Capture-style spawn selection: waypoint chain filter + road-fraction probe + route_skip_first.

    ``probe=False`` skips the (slow) semantic road-fraction probe and only applies the waypoint
    chain filter and ``route_skip_first``.
    """
    scored, _ = select_spawn_points(sw.world, sw.carla, protocol, None, None)
    if not probe:
        skip = int(protocol.get("route_skip_first", 0))
        sel = [sp for _r, _l, _s, sp, _w in scored[skip:skip + max_points]]
        if not sel:
            raise RuntimeError("no spawn points available")
        return sel
    ego_bp = sw.world.get_blueprint_library().filter("vehicle.tesla.model3")[0]
    skip_first = int(protocol.get("route_skip_first", 0))
    skipped, selected = 0, []
    for _road, _lane, _s, sp, _wp in scored:
        ego = sw.world.spawn_actor(ego_bp, sp)
        sem = _attach_semantic(sw.world, sw.carla, ego, protocol)
        try:
            sw.world.tick()
            while not sem.queue.empty():
                sem.queue.get_nowait()
            probe = _probe_spawn(sw.world, sw.carla, ego, sem, sw.world.get_map(), sp,
                                 protocol["camera"]["mount_xyz_m"])
        finally:
            for a in (sem, ego):
                try:
                    if hasattr(a, "stop"):
                        a.stop()
                    a.destroy()
                except Exception:
                    pass
        if probe["ok"]:
            if skipped < skip_first:
                skipped += 1
            else:
                selected.append(sp)
        if len(selected) >= max_points:
            break
    if not selected:
        raise RuntimeError("no spawn points passed route_rule road-fraction probe")
    return selected


@dataclass
class EpisodeActors:
    spec: dict
    ego: object
    lead: object
    rgb: object
    actors: list = field(default_factory=list)
    target_gap_m: float = 0.0


def spawn_episode(sw: SyncWorld, protocol: dict, spec: dict, spawn, rule: dict) -> EpisodeActors:
    """Spawn lead (2x target gap ahead) + ego + RGB camera, same controller setup as the capture."""
    carla, world, tm = sw.carla, sw.world, sw.tm
    speed_kmh = float(spec["speed_kmh"])
    target_gap = float(spec["gap_multiplier"]) * _required_gap_from_rule(speed_kmh, rule)
    bp_lib = world.get_blueprint_library()
    ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
    lead_bp = bp_lib.filter("vehicle.audi.tt")[0]

    wp = world.get_map().get_waypoint(spawn.location, project_to_road=True)
    ahead, lead_wp = 0.0, wp
    while ahead < 2.0 * target_gap:
        nxt = lead_wp.next(2.0)
        if not nxt:
            break
        lead_wp = nxt[0]
        ahead += 2.0
    lead_tf = lead_wp.transform
    lead_tf.location.z += 0.5

    actors: list = []
    try:
        lead = world.spawn_actor(lead_bp, lead_tf)
        actors.append(lead)
        ego = world.spawn_actor(ego_bp, spawn)
        actors.append(ego)
        lead.set_autopilot(True, tm.get_port())
        ego.set_autopilot(True, tm.get_port())
        tm.set_desired_speed(lead, speed_kmh)
        tm.set_desired_speed(ego, speed_kmh)
        tm.distance_to_leading_vehicle(ego, float(target_gap))
        tm.auto_lane_change(lead, False)
        tm.auto_lane_change(ego, False)
        tm.ignore_lights_percentage(lead, 100)
        tm.ignore_signs_percentage(lead, 100)
        world.set_weather(_weather_by_name(carla, spec["weather"]))
        rgb = _attach_rgb(world, carla, ego, protocol)
        actors.append(rgb)
    except Exception:
        destroy_actors(actors)
        raise
    return EpisodeActors(spec, ego, lead, rgb, actors, target_gap)


def lead_speed_command(sw: SyncWorld, protocol: dict, ep: EpisodeActors, t_s: float) -> None:
    """Capture lead profile: cruise, brake for hold_s, then restore cruise speed."""
    prof = protocol["lead_profile"]
    cruise_s, hold_s = float(prof["cruise_s"]), float(prof["hold_s"])
    cruise = float(ep.spec["speed_kmh"])
    if cruise_s <= t_s < cruise_s + hold_s + 1e-9:
        sw.tm.set_desired_speed(ep.lead, max(10.0, cruise + float(prof["brake_to_kmh_delta"])))
    elif t_s >= cruise_s + hold_s:
        sw.tm.set_desired_speed(ep.lead, cruise)


def tick(sw: SyncWorld, ep: EpisodeActors, timeout_s: float = 10.0):
    """Advance one world tick and return (frame_id, carla RGB image)."""
    frame_id = sw.world.tick()
    return frame_id, wait_for_frame(ep.rgb.queue, frame_id, timeout_s=timeout_s)


def image_to_bgr(img):
    """CARLA BGRA image -> HxWx3 uint8 BGR array."""
    import numpy as np

    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
    return np.ascontiguousarray(arr[:, :, :3])


def gt_snapshot(ep: EpisodeActors) -> dict:
    """Ground truth: ego speed norm and bumper-to-bumper gap (same definitions as the capture)."""
    gap = bumper_gap_m(
        _actor_xyz(ep.ego), _actor_yaw(ep.ego), _actor_extent(ep.ego),
        _actor_xyz(ep.lead), _actor_yaw(ep.lead), _actor_extent(ep.lead),
    )
    return {"gt_speed_mps": _velocity_norm(ep.ego), "gt_gap_m": gap}


def destroy_actors(actors: list) -> None:
    for a in reversed(list(actors)):
        try:
            if hasattr(a, "stop"):
                a.stop()
            a.destroy()
        except Exception:
            pass
    actors.clear()


def cleanup(sw: SyncWorld | None, ep: EpisodeActors | None = None) -> None:
    """Destroy episode actors and restore async mode / original world settings."""
    if ep is not None:
        destroy_actors(ep.actors)
    if sw is None:
        return
    try:
        sw.world.apply_settings(sw.original_settings)
    except Exception:
        pass
    try:
        sw.tm.set_synchronous_mode(False)
    except Exception:
        pass
