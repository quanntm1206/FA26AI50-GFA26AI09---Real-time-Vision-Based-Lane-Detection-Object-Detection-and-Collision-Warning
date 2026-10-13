"""CARLA adverse-weather emergency-braking scenarios (P4 protocol).

Pure helpers are testable without CARLA; ``carla`` is imported lazily inside
``run_capture`` only.

  python scripts/risk/carla_adverse_braking.py --protocol <p4 json> \
      --rule configs/risk/safe_gap_rule_v1.json --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

NOTE = "offline research analysis; not a real-vehicle safety system"
G = 9.81
VEHICLE_ORDER = ("ego", "lead")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(float(x) for x in xs)
    if q <= 0:
        return float(xs[0])
    if q >= 100:
        return float(xs[-1])
    k = (len(xs) - 1) * (q / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(xs[lo])
    t = k - lo
    return float(xs[lo] * (1.0 - t) + xs[hi] * t)


def policy_gap_m(policy: str, v_mps: float, rule: dict) -> float:
    """Gap (m) required by ``policy`` at speed ``v_mps``."""
    from adas_baselines.risk.safe_gap import required_gap_m

    law, _, _ = required_gap_m(float(v_mps), rule, adverse=False)
    if law is None:
        raise ValueError("required_gap_m returned None for policy gap")
    law = float(law)
    name = str(policy)
    if name == "law_dry":
        return law
    if name == "double":
        return 2.0 * law
    if name == "stop_wet":
        v = float(v_mps)
        stop = v * 1.5 + (v * v) / (2.0 * 0.5 * G)
        return max(law, stop)
    raise ValueError(f"unknown policy: {policy}")


def effective_mu(v_mps: float, d_brake_m: float) -> float:
    """Effective tyre friction from brake distance: mu = v^2 / (2 g d)."""
    d = float(d_brake_m)
    if d <= 0:
        raise ValueError("d_brake_m must be positive")
    v = float(v_mps)
    return (v * v) / (2.0 * G * d)


def run_grid(protocol: dict) -> list[dict]:
    """Ordered list of 162 policy-run specs (friction x speed x reaction x policy x scenario)."""
    frictions = list(protocol["friction"]["conditions"].keys())
    speeds = [float(x) for x in protocol["speeds_kmh"]]
    reactions = [float(x) for x in protocol["reaction_time_s"]]
    policies = list(protocol["policies"].keys())
    scenarios = list(protocol["scenarios"].keys())
    out: list[dict] = []
    for friction in frictions:
        for speed_kmh in speeds:
            for reaction_s in reactions:
                for policy in policies:
                    for scenario in scenarios:
                        out.append({
                            "friction": friction,
                            "speed_kmh": speed_kmh,
                            "reaction_time_s": reaction_s,
                            "policy": policy,
                            "scenario": scenario,
                        })
    return out


def calibration_grid(protocol: dict) -> list[dict]:
    """18 (vehicle x friction x speed) specs each with 3 repeats -> 54 items."""
    frictions = list(protocol["friction"]["conditions"].keys())
    speeds = [float(x) for x in protocol["speeds_kmh"]]
    out: list[dict] = []
    for vehicle in VEHICLE_ORDER:
        for friction in frictions:
            for speed_kmh in speeds:
                for repeat in range(3):
                    out.append({
                        "vehicle": vehicle,
                        "friction": friction,
                        "speed_kmh": speed_kmh,
                        "repeat": repeat,
                    })
    return out


def summarise(results: list[dict], protocol: dict) -> dict:
    """Per condition x policy stats, ACCEPTABLE flags, and preferred policy."""
    frictions = list(protocol["friction"]["conditions"].keys())
    policies = list(protocol["policies"].keys())

    by_cp: dict[tuple[str, str], list[dict]] = {}
    for r in results:
        key = (str(r["friction"]), str(r["policy"]))
        by_cp.setdefault(key, []).append(r)

    per_condition_policy: dict[str, dict[str, dict]] = {}
    for friction in frictions:
        per_condition_policy[friction] = {}
        for policy in policies:
            rows = by_cp.get((friction, policy), [])
            collisions = sum(1 for r in rows if r.get("collided"))
            min_gaps = [float(r["min_gap"]) for r in rows if r.get("min_gap") is not None]
            impacts = [float(r["impact_speed_kmh"]) for r in rows if r.get("collided")]
            gaps = [float(r["policy_gap"]) for r in rows if r.get("policy_gap") is not None]
            acceptable = collisions == 0 and len(rows) > 0
            per_condition_policy[friction][policy] = {
                "n": len(rows),
                "collisions": collisions,
                "min_gap_p0": _pct(min_gaps, 0),
                "min_gap_p50": _pct(min_gaps, 50),
                "max_impact_speed_kmh": max(impacts) if impacts else 0.0,
                "ACCEPTABLE": acceptable,
                "mean_policy_gap_m": (sum(gaps) / len(gaps)) if gaps else None,
            }

    preferred: dict[str, dict] = {}
    for friction in frictions:
        acceptable_pols = [
            p for p in policies
            if per_condition_policy[friction][p]["ACCEPTABLE"]
        ]
        if acceptable_pols:
            def _rank(p: str, fr: str = friction) -> tuple[float, int]:
                mean_g = per_condition_policy[fr][p]["mean_policy_gap_m"]
                return (
                    float("inf") if mean_g is None else float(mean_g),
                    policies.index(p),
                )
            best = min(acceptable_pols, key=_rank)
            preferred[friction] = {"policy": best, "extra_gap_needed_m": 0.0}
        else:
            needed_vals: list[float] = []
            for r in results:
                if str(r["friction"]) != friction:
                    continue
                if r.get("collided"):
                    pg = float(r.get("policy_gap", 0.0) or 0.0)
                    mg = float(r.get("min_gap", 0.0) or 0.0)
                    needed_vals.append(pg - mg)
                else:
                    needed_vals.append(0.0)
            preferred[friction] = {
                "policy": "none",
                "extra_gap_needed_m": max(needed_vals) if needed_vals else 0.0,
            }

    return {
        "note": NOTE,
        "per_condition_policy": per_condition_policy,
        "preferred_policy": preferred,
    }


def _import_carla():
    import carla  # noqa: WPS433 -- lazy; capture-only
    return carla


def _weather_by_name(carla, name: str):
    presets = getattr(carla, "WeatherParameters", None)
    if presets is not None and hasattr(presets, name):
        return getattr(presets, name)
    return carla.WeatherParameters.ClearNoon


def _velocity_norm(actor) -> float:
    v = actor.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def _forward_unit(actor) -> tuple[float, float, float]:
    yaw = math.radians(actor.get_transform().rotation.yaw)
    return math.cos(yaw), math.sin(yaw), 0.0


def _set_target_velocity(carla, actor, speed_mps: float) -> None:
    fx, fy, fz = _forward_unit(actor)
    actor.set_target_velocity(carla.Vector3D(fx * speed_mps, fy * speed_mps, fz * speed_mps))


def _actor_extent_x(actor) -> float:
    return float(actor.bounding_box.extent.x)


def _apply_friction_scale(vehicle, scale: float) -> list[float]:
    """Scale every wheel tire_friction by scale relative to current defaults; return defaults."""
    pc = vehicle.get_physics_control()
    defaults: list[float] = []
    wheels = list(pc.wheels)
    for i, w in enumerate(wheels):
        defaults.append(float(w.tire_friction))
        w.tire_friction = float(w.tire_friction) * float(scale)
        wheels[i] = w
    pc.wheels = wheels
    vehicle.apply_physics_control(pc)
    return defaults


def _waypoint_ahead(map_, start_wp, distance_m: float):
    travelled = 0.0
    cur = start_wp
    step = 2.0
    while travelled < distance_m - 1e-6:
        nxt = cur.next(step)
        if not nxt:
            break
        cur = nxt[0]
        travelled += step
    return cur, travelled


def _select_long_route_spawn(world, carla, min_ahead_m: float = 600.0):
    map_ = world.get_map()
    spawns = list(map_.get_spawn_points())
    scored = []
    for sp in spawns:
        wp = map_.get_waypoint(sp.location, project_to_road=True)
        if wp is None:
            continue
        dist = 0.0
        cur = wp
        ok = True
        while dist < min_ahead_m:
            nxt = cur.next(2.0)
            if not nxt:
                ok = False
                break
            cur = nxt[0]
            if cur.is_junction:
                ok = False
                break
            dist += 2.0
        if ok:
            scored.append((wp.road_id, wp.lane_id, wp.s, sp, wp))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    if not scored:
        raise RuntimeError(f"no spawn with >= {min_ahead_m} m junction-free waypoints")
    return scored[0]


def _bumper_gap(ego, lead) -> float:
    """Approximate bumper-to-bumper gap along ego forward axis using extents."""
    et = ego.get_transform()
    lt = lead.get_transform()
    yaw = math.radians(et.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    dx = lt.location.x - et.location.x
    dy = lt.location.y - et.location.y
    center_dist = dx * fx + dy * fy
    return float(center_dist - _actor_extent_x(ego) - _actor_extent_x(lead))


def _place_pair_on_lane(map_, ego_wp, gap_m: float, ego_extent: float, lead_extent: float):
    """Transforms so bumper gap equals gap_m (centers separated by gap + extents)."""
    center_sep = float(gap_m) + float(ego_extent) + float(lead_extent)
    lead_wp, _ = _waypoint_ahead(map_, ego_wp, center_sep)
    ego_tf = ego_wp.transform
    ego_tf.location.z += 0.5
    lead_tf = lead_wp.transform
    lead_tf.location.z += 0.5
    return ego_tf, lead_tf


def _attach_collision(world, carla, ego):
    bp = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.collided = False
    sensor.impact_speed_kmh = 0.0

    def _on_collision(event):
        sensor.collided = True
        sensor.impact_speed_kmh = _velocity_norm(ego) * 3.6

    sensor.listen(_on_collision)
    return sensor


def _hold_speed(world, carla, actors_speeds: list[tuple], dt: float, hold_s: float = 2.0) -> None:
    n = int(round(hold_s / dt))
    for _ in range(n):
        for actor, v in actors_speeds:
            _set_target_velocity(carla, actor, v)
        world.tick()


def _full_brake(carla):
    return carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)


def _run_calibration_one(
    world,
    carla,
    bp,
    spawn_tf,
    friction_scale: float,
    speed_mps: float,
    dt: float,
) -> dict:
    vehicle = world.spawn_actor(bp, spawn_tf)
    try:
        defaults = _apply_friction_scale(vehicle, friction_scale)
        _hold_speed(world, carla, [(vehicle, speed_mps)], dt, hold_s=2.0)
        t0_loc = vehicle.get_transform().location
        vehicle.apply_control(_full_brake(carla))
        travelled = 0.0
        prev = t0_loc
        deadline = 30.0
        elapsed = 0.0
        while elapsed < deadline:
            world.tick()
            elapsed += dt
            loc = vehicle.get_transform().location
            travelled += math.sqrt(
                (loc.x - prev.x) ** 2 + (loc.y - prev.y) ** 2 + (loc.z - prev.z) ** 2
            )
            prev = loc
            if _velocity_norm(vehicle) < 0.1:
                break
        mu = effective_mu(speed_mps, travelled) if travelled > 1e-6 else None
        return {
            "brake_distance_m": travelled,
            "effective_mu": mu,
            "tire_friction_defaults": defaults,
        }
    finally:
        vehicle.destroy()


def _run_policy_one(
    world,
    carla,
    protocol: dict,
    rule: dict,
    spec: dict,
    ego_bp,
    lead_bp,
    obstacle_bp,
    spawn_entry,
    friction_scales: dict,
    weather_visuals: dict,
    dt: float,
) -> dict:
    map_ = world.get_map()
    _road_id, _lane_id, _s, spawn_tf, ego_wp = spawn_entry
    friction = str(spec["friction"])
    speed_kmh = float(spec["speed_kmh"])
    speed_mps = speed_kmh / 3.6
    reaction_s = float(spec["reaction_time_s"])
    policy = str(spec["policy"])
    scenario = str(spec["scenario"])
    gap = policy_gap_m(policy, speed_mps, rule)

    world.set_weather(_weather_by_name(carla, weather_visuals.get(friction, "ClearNoon")))

    tmp_ego = world.spawn_actor(ego_bp, spawn_tf)
    ego_ext = _actor_extent_x(tmp_ego)
    tmp_ego.destroy()
    tmp_lead = world.spawn_actor(lead_bp, spawn_tf)
    lead_ext = _actor_extent_x(tmp_lead)
    tmp_lead.destroy()

    ego_tf, lead_tf = _place_pair_on_lane(map_, ego_wp, gap, ego_ext, lead_ext)
    ego = world.spawn_actor(ego_bp, ego_tf)
    lead = world.spawn_actor(lead_bp, lead_tf)
    actors = [ego, lead]
    obstacle = None
    collision = None
    t_wall0 = time.time()

    try:
        ego_scale = float(friction_scales[friction])
        if scenario == "S2_lead_brake_better":
            lead_scale = float(friction_scales["dry"])
        else:
            lead_scale = ego_scale
        _apply_friction_scale(ego, ego_scale)
        _apply_friction_scale(lead, lead_scale)

        if scenario == "S3_stalled_obstacle":
            lead_wp0 = map_.get_waypoint(lead.get_transform().location, project_to_road=True)
            obs_wp, _ = _waypoint_ahead(map_, lead_wp0, 150.0)
            obs_tf = obs_wp.transform
            obs_tf.location.z += 0.5
            obstacle = world.spawn_actor(obstacle_bp, obs_tf)
            actors.append(obstacle)
            obstacle.set_simulate_physics(False)
            obstacle.apply_control(_full_brake(carla))

        collision = _attach_collision(world, carla, ego)
        actors.append(collision)

        hold_list = [(ego, speed_mps), (lead, speed_mps)]
        _hold_speed(world, carla, hold_list, dt, hold_s=2.0)

        gap_at_t0 = _bumper_gap(ego, lead)
        min_gap = gap_at_t0
        ego_prev = ego.get_transform().location
        lead_prev = lead.get_transform().location
        ego_stop_m = 0.0
        lead_stop_m = 0.0

        t0_fired = False
        elapsed = 0.0
        ego_brake_at = None
        impact_speed_kmh = 0.0

        if scenario in ("S1_lead_brake_equal", "S2_lead_brake_better"):
            t0_fired = True
            lead.apply_control(_full_brake(carla))
            ego_brake_at = reaction_s
            gap_at_t0 = _bumper_gap(ego, lead)
            min_gap = gap_at_t0

        deadline = 30.0
        while elapsed < deadline:
            if scenario == "S3_stalled_obstacle" and not t0_fired:
                _set_target_velocity(carla, ego, speed_mps)
                _set_target_velocity(carla, lead, speed_mps)
                lead_obs_gap = _bumper_gap(lead, obstacle)
                if lead_obs_gap <= gap + 0.5:
                    lt = lead.get_transform()
                    yaw = math.radians(lt.rotation.yaw)
                    rx, ry = -math.sin(yaw), math.cos(yaw)
                    lt.location.x += rx * 20.0
                    lt.location.y += ry * 20.0
                    lead.set_transform(lt)
                    lead.apply_control(_full_brake(carla))
                    lead.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    t0_fired = True
                    ego_brake_at = elapsed + reaction_s
                    gap_at_t0 = _bumper_gap(ego, obstacle)
                    min_gap = gap_at_t0
                    ego_prev = ego.get_transform().location
            elif t0_fired:
                if ego_brake_at is not None and elapsed + 1e-9 >= ego_brake_at:
                    ego.apply_control(_full_brake(carla))
                else:
                    _set_target_velocity(carla, ego, speed_mps)
                if scenario != "S3_stalled_obstacle":
                    lead.apply_control(_full_brake(carla))

            world.tick()
            elapsed += dt

            target = obstacle if (scenario == "S3_stalled_obstacle" and t0_fired) else lead
            g = _bumper_gap(ego, target)
            if g < min_gap:
                min_gap = g

            eloc = ego.get_transform().location
            ego_stop_m += math.sqrt(
                (eloc.x - ego_prev.x) ** 2 + (eloc.y - ego_prev.y) ** 2 + (eloc.z - ego_prev.z) ** 2
            )
            ego_prev = eloc
            if scenario != "S3_stalled_obstacle" or not t0_fired:
                lloc = lead.get_transform().location
                lead_stop_m += math.sqrt(
                    (lloc.x - lead_prev.x) ** 2
                    + (lloc.y - lead_prev.y) ** 2
                    + (lloc.z - lead_prev.z) ** 2
                )
                lead_prev = lloc

            if collision.collided:
                impact_speed_kmh = float(collision.impact_speed_kmh)
                break
            if t0_fired and _velocity_norm(ego) < 0.1:
                break

        return {
            **spec,
            "policy_gap": gap,
            "gap_at_t0": gap_at_t0,
            "min_gap": min_gap,
            "collided": bool(collision.collided),
            "impact_speed_kmh": impact_speed_kmh if collision.collided else 0.0,
            "ego_stop_distance_m": ego_stop_m,
            "lead_stop_distance_m": lead_stop_m,
            "wall_s": round(time.time() - t_wall0, 3),
        }
    finally:
        for a in actors:
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:
                pass


def run_capture(
    protocol: dict,
    rule: dict,
    out: Path,
    host: str = "127.0.0.1",
    port: int = 2000,
    max_runs: int | None = None,
    protocol_sha: str | None = None,
    rule_sha: str | None = None,
) -> dict:
    carla = _import_carla()
    t0 = time.time()
    client = carla.Client(host, port)
    client.set_timeout(30.0)
    world = None
    original_settings = None
    tire_defaults: dict[str, list[float]] = {}

    out.mkdir(parents=True, exist_ok=True)
    cal_path = out / "calibration.jsonl"
    runs_path = out / "runs.jsonl"

    try:
        carla_cfg = protocol["carla"]
        world = client.load_world(carla_cfg["map"])
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(carla_cfg["fixed_delta_seconds"])
        if hasattr(settings, "deterministic_ragdolls"):
            settings.deterministic_ragdolls = True
        world.apply_settings(settings)
        if hasattr(world, "set_pedestrians_seed"):
            world.set_pedestrians_seed(int(carla_cfg.get("seed", 0)))
        dt = float(carla_cfg["fixed_delta_seconds"])

        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.filter(str(protocol["vehicles"]["ego"]).split()[0])[0]
        lead_bp = bp_lib.filter(str(protocol["vehicles"]["lead"]).split()[0])[0]
        obs_name = str(protocol["vehicles"]["stalled_obstacle"]).split()[0]
        obstacle_bp = bp_lib.filter(obs_name)[0]

        spawn_entry = _select_long_route_spawn(world, carla, min_ahead_m=600.0)
        friction_scales = {k: float(v) for k, v in protocol["friction"]["conditions"].items()}
        weather_visuals = dict(protocol.get("weather_visuals", {}))

        for label, bp in (("ego", ego_bp), ("lead", lead_bp)):
            v = world.spawn_actor(bp, spawn_entry[3])
            pc = v.get_physics_control()
            tire_defaults[label] = [float(w.tire_friction) for w in pc.wheels]
            v.destroy()

        cal_specs = calibration_grid(protocol)
        with cal_path.open("w", encoding="utf-8") as cf:
            for cs in cal_specs:
                bp = ego_bp if cs["vehicle"] == "ego" else lead_bp
                scale = friction_scales[str(cs["friction"])]
                speed_mps = float(cs["speed_kmh"]) / 3.6
                row = _run_calibration_one(
                    world, carla, bp, spawn_entry[3], scale, speed_mps, dt,
                )
                rec = {**cs, **row, "note": NOTE}
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        specs = run_grid(protocol)
        if max_runs is not None:
            specs = specs[: max_runs]
        results: list[dict] = []
        with runs_path.open("w", encoding="utf-8") as rf:
            for spec in specs:
                row = _run_policy_one(
                    world, carla, protocol, rule, spec,
                    ego_bp, lead_bp, obstacle_bp, spawn_entry,
                    friction_scales, weather_visuals, dt,
                )
                row["note"] = NOTE
                results.append(row)
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = summarise(results, protocol)
        with (out / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, ensure_ascii=False)
            f.write("\n")

        n_cal = sum(1 for _ in cal_path.open(encoding="utf-8")) if cal_path.exists() else 0
        report = {
            "note": NOTE,
            "protocol_sha256": protocol_sha,
            "rule_sha256": rule_sha,
            "tire_friction_defaults": tire_defaults,
            "n_calibration": n_cal,
            "n_runs": len(results),
            "timings": {"wall_s": round(time.time() - t0, 3)},
        }
        with (out / "report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
            f.write("\n")
        return report
    finally:
        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--rule", type=Path, default=Path("configs/risk/safe_gap_rule_v1.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--max-runs", type=int, default=None)
    args = ap.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    with args.protocol.open(encoding="utf-8") as f:
        protocol = json.load(f)

    from adas_baselines.risk.safe_gap import load_rule
    rule = load_rule(args.rule)
    protocol_sha = sha256_file(args.protocol)
    rule_sha = sha256_file(args.rule)

    report = run_capture(
        protocol,
        rule,
        args.out,
        host=args.host,
        port=args.port,
        max_runs=args.max_runs,
        protocol_sha=protocol_sha,
        rule_sha=rule_sha,
    )
    print(json.dumps({
        "out": str(args.out),
        "n_runs": report.get("n_runs"),
        "n_calibration": report.get("n_calibration"),
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
