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
import sys
import time
from pathlib import Path

_CAPTURE = Path(__file__).resolve().with_name("carla_safe_gap_capture.py")
_spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", _CAPTURE)
_cap = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("carla_safe_gap_capture", _cap)
_spec.loader.exec_module(_cap)

_PURE = Path(__file__).resolve().with_name("carla_segment_pure.py")
_pspec = importlib.util.spec_from_file_location("carla_segment_pure", _PURE)
_pure = importlib.util.module_from_spec(_pspec)
sys.modules["carla_segment_pure"] = _pure
_pspec.loader.exec_module(_pure)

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

select_start_segment = _pure.select_start_segment
DEFAULT_EGO_START_OFFSET_M = _pure.DEFAULT_EGO_START_OFFSET_M
yaw_diff_deg = _pure.yaw_diff_deg
DEFAULT_MAX_YAW_DEV_DEG = _pure.DEFAULT_MAX_YAW_DEV_DEG
WaypointSample = _pure.WaypointSample
find_straight_segments = _pure.find_straight_segments

NOTE = "offline research analysis in simulation; not a real-vehicle safety system"
EPISODE_META_SIDECAR = "episode_meta.jsonl"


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


def _as_list(v) -> list:
    """Scalar -> [scalar]; list/tuple -> list (plan keys that may be a number or a list)."""
    return list(v) if isinstance(v, (list, tuple)) else [v]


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


def overlap_lateral_offset_m(overlap: float, ego_width_m: float) -> float:
    """Target lateral offset from ego lane centre for a given overlap fraction.

    Protocol overlaps e.g. [1.0, 0.5, -0.5] mean 100 %, 50 % right, 50 % left.
    offset = (1 - |overlap|) * ego_width * sign(overlap); overlap 0 -> full width to +right.
    """
    ov = float(overlap)
    width = float(ego_width_m)
    if ov == 0.0:
        return width
    sign = 1.0 if ov > 0.0 else -1.0
    return (1.0 - abs(ov)) * width * sign


def kinematic_decel_speed_mps(v0_mps: float, decel_mps2: float, t_s: float) -> float:
    """Exact kinematic profile v(t) = max(0, v0 - a*t) for the TARGET only."""
    return max(0.0, float(v0_mps) - float(decel_mps2) * float(t_s))


def brake_ramp_value(
    target_brake: float,
    t_s: float,
    t_brake_s: float,
    ramp_s: float = 0.0,
) -> float:
    """Pass-2 brake command; ramp_s=0 is a step to target_brake at t_brake_s."""
    if float(t_s) + 1e-9 < float(t_brake_s):
        return 0.0
    tb = float(target_brake)
    rs = float(ramp_s)
    if rs <= 0.0:
        return tb
    return tb * min(1.0, (float(t_s) - float(t_brake_s)) / rs)


def ped_impact_lateral_m(
    impact_point: float,
    ego_width_m: float,
    near_side_right: bool = True,
) -> float:
    """Signed lateral of CPNA impact point from ego centre (+ = right).

    impact_point is the fraction of ego width from the near side (0.25/0.5/0.75).
    """
    sign = 1.0 if near_side_right else -1.0
    return sign * (0.5 - float(impact_point)) * float(ego_width_m)


def ped_v2_lateral_start_m(
    ego_width_m: float,
    clearance_m: float = 2.0,
    near_side_right: bool = True,
) -> float:
    """Walker start lateral: clearance beyond the near-side edge of the ego bbox."""
    sign = 1.0 if near_side_right else -1.0
    return sign * (0.5 * float(ego_width_m) + float(clearance_m))


def ped_v2_d_impact_m(
    ego_kmh: float,
    ped_speed_kmh: float,
    ped_start_lateral_m: float,
    impact_point: float,
    ego_width_m: float,
    near_side_right: bool = True,
) -> float:
    """Ego travel distance while the walker reaches the impact lateral (constant speeds)."""
    v_ego = float(ego_kmh) / 3.6
    v_ped = float(ped_speed_kmh) / 3.6
    if v_ped <= 0.0:
        raise ValueError("ped_speed_kmh must be > 0")
    impact_lat = ped_impact_lateral_m(impact_point, ego_width_m, near_side_right)
    lat_travel = abs(float(ped_start_lateral_m) - impact_lat)
    return v_ego * (lat_travel / v_ped)


def ped_v2_trigger_time_s(
    ego_kmh: float,
    ped_speed_kmh: float,
    ped_cross_at_m: float,
    ped_start_lateral_m: float,
    impact_point: float,
    ego_width_m: float,
    near_side_right: bool = True,
) -> float:
    """Fixed sim time to start the walker: (ped_cross_at_m - d_impact) / v_ego."""
    v_ego = float(ego_kmh) / 3.6
    if v_ego <= 0.0:
        raise ValueError("ego_kmh must be > 0")
    d_impact = ped_v2_d_impact_m(
        ego_kmh, ped_speed_kmh, ped_start_lateral_m, impact_point, ego_width_m, near_side_right,
    )
    return (float(ped_cross_at_m) - d_impact) / v_ego


# Legacy discrete-dt early start (seconds before analytic t_trigger_s). Kept for
# reference / short-cross experiments only. Amendment_4 long ped_cross leaves
# ego_preroll_m=0, so applying this skews CPNA by ~ped_speed*early_s (~0.3 m) —
# see smoke v21f Town02 ep004. v2 PED runtime therefore uses early_s=0 always.
PED_TRIGGER_EARLY_S = 0.35


def ped_v2_ego_preroll_m(
    ego_kmh: float,
    t_trigger_s: float,
    warmup_s: float = 2.0,
    *,
    frame_s: float = 0.1,
) -> float:
    """Metres to start the ego further back so PED clears the Euro-NCAP window.

    When analytic ``t_trigger_s`` would start the walker at/before ``warmup_s + 1.0``,
    shift the ego origin back by ``v_ego * dt`` and lengthen ``ped_cross_at_m`` by the
    same amount so crossing geometry is unchanged. Target walk start is one frame
    after NCAP open (so amendment_1 ``phase==cross`` does not empty the window).
    Preroll episodes use ``early_s=0`` at runtime (early start skewed CPNA by ~0.3 m).
    """
    ncap_t0 = float(warmup_s) + 1.0
    target_trigger = ncap_t0 + float(frame_s)
    if float(t_trigger_s) + 1e-12 >= target_trigger:
        return 0.0
    v_ego = float(ego_kmh) / 3.6
    if v_ego <= 0.0:
        raise ValueError("ego_kmh must be > 0")
    return v_ego * (target_trigger - float(t_trigger_s))


def hazard_cam_xyz(ego_inv_matrix, hazard_xyz, mount_xyz, pitch_deg: float) -> list[float]:
    """amendment 65 GT: hazard point in the camera frame [x_fwd, y_left, z_up] (m).

    ego_inv_matrix = ego Transform.get_inverse_matrix() (4x4, world -> ego, CARLA x fwd / y right / z up);
    camera mounted at mount_xyz in the ego frame, pitched by pitch_deg (negative = down).
    """
    m = ego_inv_matrix
    wx, wy, wz = (float(v) for v in hazard_xyz)
    ex = m[0][0] * wx + m[0][1] * wy + m[0][2] * wz + m[0][3]
    ey = m[1][0] * wx + m[1][1] * wy + m[1][2] * wz + m[1][3]
    ez = m[2][0] * wx + m[2][1] * wy + m[2][2] * wz + m[2][3]
    x, y_left, z = ex - float(mount_xyz[0]), -(ey - float(mount_xyz[1])), ez - float(mount_xyz[2])
    th = math.radians(-float(pitch_deg))  # camera tilt down
    return [x * math.cos(th) - z * math.sin(th), y_left, x * math.sin(th) + z * math.cos(th)]


def ped_in_path(ped_lateral_m: float, ego_width_m: float, margin_m: float = 0.3) -> bool:
    """True when |lateral from ego centre| <= ego_width/2 + margin."""
    return abs(float(ped_lateral_m)) <= 0.5 * float(ego_width_m) + float(margin_m)


def _is_ped_scenario(name: str) -> bool:
    """True for walker-hazard scenarios: PED and PED_OBS (amendment 65)."""
    return str(name) in ("PED", "PED_OBS")


def lane_change_fraction(t_since_start_s: float, duration_s: float = 2.0) -> float:
    """Smooth (half-cosine) lateral progress 0 -> 1 over ``duration_s``; 0 before, 1 after."""
    d = float(duration_s)
    t = float(t_since_start_s)
    if d <= 0.0:
        return 1.0 if t >= 0.0 else 0.0
    tau = t / d
    if tau <= 0.0:
        return 0.0
    if tau >= 1.0:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * tau))


def lane_change_clear_time_s(fraction: float, duration_s: float = 2.0) -> float:
    """Inverse of ``lane_change_fraction``: time after lane-change start at ``fraction`` progress."""
    f = float(fraction)
    if not (0.0 < f < 1.0):
        raise ValueError(f"fraction must be in (0, 1), got {f}")
    return float(duration_s) * math.acos(1.0 - 2.0 * f) / math.pi


def reveal_geometry(
    v_ego_mps: float,
    lead_gap_m: float,
    reveal_ttc_s: float,
    lc_duration_s: float = 2.0,
    *,
    lc_start_s: float | None = None,
    warmup_s: float = 2.0,
    ego_width_m: float = 2.1,
    lead_width_m: float = 2.0,
    lane_width_m: float = 3.5,
    margin_m: float = 0.3,
    lead_length_m: float = 5.0,
) -> dict:
    """REVEAL (cut-out) kinematics, constant ego speed (amendment 65).

    The lead (``lead_gap_m`` bumper gap ahead, same speed) starts its half-cosine lane
    change at ``lc_start_s`` (default warm-up + 2.0 s, one second after the NCAP window
    opens). It has cleared the ego path when its lateral clearance
    ``lateral - lead_width/2 > ego_width/2 + margin`` (``t_reveal_planned_s``). At that
    moment the ego front bumper must be ``reveal_ttc_s * v_ego`` from the stationary car,
    so the stationary car's rear bumper stands ``stationary_gap_m = v * (t_reveal + ttc)``
    ahead of the ego front bumper at t = 0.
    """
    v = float(v_ego_mps)
    ttc = float(reveal_ttc_s)
    dur = float(lc_duration_s)
    if v <= 0.0:
        raise ValueError("v_ego_mps must be > 0")
    if ttc <= 0.0:
        raise ValueError("reveal_ttc_s must be > 0")
    if dur <= 0.0:
        raise ValueError("lc_duration_s must be > 0")
    need_lat = 0.5 * float(ego_width_m) + float(margin_m) + 0.5 * float(lead_width_m)
    frac = need_lat / float(lane_width_m)
    if not (0.0 < frac < 1.0):
        raise ValueError(
            f"lane width {lane_width_m} m too small for clearance {need_lat:.2f} m"
        )
    t_in_lc = lane_change_clear_time_s(frac, dur)
    start = float(lc_start_s) if lc_start_s is not None else float(warmup_s) + 2.0
    t_reveal = start + t_in_lc
    stationary_gap = v * (t_reveal + ttc)
    if stationary_gap <= float(lead_gap_m) + float(lead_length_m):
        raise ValueError("stationary car would stand inside / before the cut-out lead")
    return {
        "lc_start_s": float(start),
        "lc_duration_s": dur,
        "clear_fraction": float(frac),
        "t_clear_in_lc_s": float(t_in_lc),
        "t_reveal_planned_s": float(t_reveal),
        "t_collision_planned_s": float(t_reveal + ttc),
        "reveal_dist_m": float(v * ttc),
        "stationary_gap_m": float(stationary_gap),
        "lead_gap_m": float(lead_gap_m),
    }


def ped_obs_start_pose(
    ped_cross_at_m: float,
    *,
    parked_ext_x_m: float = 2.2,
    parked_half_width_m: float = 0.9,
    front_gap_m: float = 0.5,
    lane_width_m: float = 3.5,
    ego_width_m: float = 2.1,
    margin_m: float = 0.3,
    near_side_right: bool = True,
) -> dict:
    """PED_OBS (CPNC-like) layout in the lane frame (x along lane from ego origin, + lateral = right).

    The parked car's inner edge sits on the lane edge (outside the ego path); its front
    bumper is ``front_gap_m`` before the crossing point. The walker starts on the crossing
    line, ``front_gap_m`` ahead of the front bumper, at the parked car's centre lateral:
    inside its lateral silhouette, so the car hides it from the approaching ego.
    """
    sign = 1.0 if near_side_right else -1.0
    inner_edge = sign * 0.5 * float(lane_width_m)
    centre_lat = inner_edge + sign * float(parked_half_width_m)
    front_x = float(ped_cross_at_m) - float(front_gap_m)
    centre_x = front_x - float(parked_ext_x_m)
    ped_x = float(ped_cross_at_m)
    ped_lat = centre_lat
    hidden = bool(
        ped_x > front_x and abs(ped_lat - centre_lat) <= float(parked_half_width_m) + 1e-9
    )
    outside_path = bool(abs(inner_edge) >= 0.5 * float(ego_width_m) + float(margin_m) - 1e-9)
    return {
        "ped_x_m": ped_x,
        "ped_start_lateral_m": float(ped_lat),
        "parked_front_x_m": front_x,
        "parked_center_x_m": centre_x,
        "parked_center_lateral_m": float(centre_lat),
        "parked_inner_edge_lateral_m": float(inner_edge),
        "walker_hidden": hidden,
        "parked_outside_ego_path": outside_path,
    }


def cutin_trigger_met(gap_m: float, cut_gap_m: float, other_kmh_delta: float) -> bool:
    """Cut-in trigger: slower other vehicle (delta < 0) closes to cut_gap; faster one opens to it."""
    if float(other_kmh_delta) < 0.0:
        return float(gap_m) <= float(cut_gap_m)
    return float(gap_m) >= float(cut_gap_m)


def cutin_preroll_m(
    initial_gap_m: float,
    cut_gap_m: float,
    other_kmh_delta: float,
    t_trigger_min_s: float,
) -> float:
    """Extra distance to start a slower cut-in vehicle ahead so the trigger is >= t_trigger_min_s.

    Constant speeds: trigger time = (initial_gap - cut_gap) / closing. When that is
    shorter (or the gap is already <= cut_gap) the vehicle starts further ahead.
    """
    delta = float(other_kmh_delta)
    if delta >= 0.0:
        return 0.0
    closing_mps = -delta / 3.6
    needed_gap = float(cut_gap_m) + closing_mps * float(t_trigger_min_s)
    return max(0.0, needed_gap - float(initial_gap_m))


def oriented_bbox_overlap_xy(
    c1_xy: tuple[float, float],
    yaw1_deg: float,
    extent1_xy: tuple[float, float],
    c2_xy: tuple[float, float],
    yaw2_deg: float,
    extent2_xy: tuple[float, float],
) -> bool:
    """True when two oriented rectangles overlap in the xy plane (SAT).

    Centres are world xy; extents are half-sizes along local forward (x) and right (y).
    """
    def axes(yaw_deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
        r = math.radians(float(yaw_deg))
        c, s = math.cos(r), math.sin(r)
        return (c, s), (-s, c)  # forward, right

    def project(corners: list[tuple[float, float]], axis: tuple[float, float]) -> tuple[float, float]:
        dots = [p[0] * axis[0] + p[1] * axis[1] for p in corners]
        return min(dots), max(dots)

    def corners(
        cx: float, cy: float, yaw_deg: float, ex: float, ey: float,
    ) -> list[tuple[float, float]]:
        fwd, right = axes(yaw_deg)
        out: list[tuple[float, float]] = []
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            out.append((
                cx + sx * float(ex) * fwd[0] + sy * float(ey) * right[0],
                cy + sx * float(ex) * fwd[1] + sy * float(ey) * right[1],
            ))
        return out

    c1 = corners(float(c1_xy[0]), float(c1_xy[1]), yaw1_deg, extent1_xy[0], extent1_xy[1])
    c2 = corners(float(c2_xy[0]), float(c2_xy[1]), yaw2_deg, extent2_xy[0], extent2_xy[1])
    for axis in (*axes(yaw1_deg), *axes(yaw2_deg)):
        a0, a1 = project(c1, axis)
        b0, b1 = project(c2, axis)
        if a1 < b0 or b1 < a0:
            return False
    return True


def actors_bbox_overlap_xy(actor_a, actor_b) -> bool:
    """Oriented bounding-box overlap in xy using actor transforms + bbox extents."""
    def center_extent_yaw(actor):
        tf = actor.get_transform()
        bb = actor.bounding_box
        # World-space bbox centre (CARLA BoundingBox.location is actor-local).
        local = bb.location
        world = tf.transform(local)
        return (
            (float(world.x), float(world.y)),
            float(tf.rotation.yaw),
            (float(bb.extent.x), float(bb.extent.y)),
        )

    c1, y1, e1 = center_extent_yaw(actor_a)
    c2, y2, e2 = center_extent_yaw(actor_b)
    return oriented_bbox_overlap_xy(c1, y1, e1, c2, y2, e2)


# amendment 65: pass 2 must replay pass 1 exactly until the brake onset. The crash study switched the ego to a PI
# throttle loop whenever a brake schedule was set, which made the ego slow down long before t_brake (pre-brake gap
# off by up to 75 m vs pass 1). False = pass-2 ego uses the pass-1 speed hold until t_brake; the brake branch disables
# CV at the onset, so the braking itself is unchanged.
PASS2_PI_PREBRAKE = False


def pi_speed_control(
    v_meas_mps: float,
    v_target_mps: float,
    integral: float,
    dt: float,
    kp: float,
    ki: float,
) -> tuple[float, float, float]:
    """PI on speed -> (throttle, brake, new_integral), each command in [0, 1].

    Conditional-integration anti-windup: freeze the integrator when the unsaturated
    command is outside [-1, 1] and the error would push it further into saturation.
    """
    err = float(v_target_mps) - float(v_meas_mps)
    new_i = float(integral) + err * float(dt)
    u = float(kp) * err + float(ki) * new_i
    if u > 1.0 and err > 0.0:
        new_i = float(integral)
        u = 1.0
    elif u < -1.0 and err < 0.0:
        new_i = float(integral)
        u = -1.0
    else:
        u = max(-1.0, min(1.0, u))
    if u >= 0.0:
        return u, 0.0, new_i
    return 0.0, -u, new_i


def capture_report_is_complete(out: Path, plan: list[dict]) -> bool:
    """True only when capture_report.json lists every planned episode name.

    A rebuilt partial report (e.g. 2/184) must not count as done — resume must continue.
    """
    report_path = Path(out) / "capture_report.json"
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    planned = {str(ep["episode"]) for ep in plan}
    if not planned:
        return False
    have = {str(e.get("name")) for e in report.get("episodes", []) if e.get("name")}
    return planned <= have


def parse_brake_schedule(
    raw: dict,
    known_episodes: set[str] | list[str] | None = None,
) -> dict[str, dict]:
    """Validate brake-schedule JSON: {episode: {t_brake_s, brake[, ramp_s]}} with brake in [0, 1]."""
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
        entry = {"t_brake_s": float(cfg["t_brake_s"]), "brake": brake}
        ramp_s = float(cfg.get("ramp_s", 0.0))
        if ramp_s < 0.0:
            raise ValueError(f"ramp_s for {name!r} must be >= 0, got {ramp_s}")
        entry["ramp_s"] = ramp_s
        out[str(name)] = entry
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


def _fmt_overlap(overlap: float) -> str:
    # 1.0 -> ov100, 0.5 -> ov50, -0.5 -> ov-50
    pct = float(overlap) * 100.0
    if pct == int(pct):
        return f"ov{int(pct)}"
    return f"ov{_fmt_num(pct)}"


def _append_vehicle_hazard_episodes_v2(
    episodes: list[dict],
    idx: int,
    scenario_name: str,
    cfg: dict,
    weathers: list[dict],
    leads: list[str],
    ego_width_m: float,
) -> int:
    """v2 expansion: speeds x overlaps x (gaps x lead_decel) x leads x weathers."""
    ego_speeds = list(cfg["ego_kmh"])
    # amendment 65: lead_kmh_follow_ego -> the lead cruises at each episode's ego speed.
    follow_ego = bool(cfg.get("lead_kmh_follow_ego", False))
    lead_kmh = None if follow_ego else float(cfg["lead_kmh"])
    cruise_s = cfg.get("cruise_s")
    overlaps = [float(x) for x in cfg.get("overlaps", [1.0])]
    is_brake_variant = "follow_gap_m" in cfg

    if is_brake_variant:
        gaps = list(cfg["follow_gap_m"])
        decels = [float(x) for x in cfg["lead_decel_mps2"]]
        for ego_kmh in ego_speeds:
            for gap in gaps:
                for decel in decels:
                    for overlap in overlaps:
                        for bp_id in leads:
                            for weather in weathers:
                                short = _blueprint_short(bp_id)
                                gap_s = _fmt_num(float(gap))
                                ep_name = (
                                    f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                                    f"{int(ego_kmh)}kmh_{short}_g{gap_s}_a{_fmt_num(decel)}"
                                    f"_{_fmt_overlap(overlap)}"
                                )
                                episodes.append({
                                    "episode": ep_name,
                                    "scenario": scenario_name,
                                    "weather": weather,
                                    "ego_kmh": float(ego_kmh),
                                    "lead_kmh": float(ego_kmh) if follow_ego else lead_kmh,
                                    "lead_blueprint": bp_id,
                                    "follow_gap_m": float(gap),
                                    "lead_decel_mps2": float(decel),
                                    "lead_brake": None,
                                    "cruise_s": float(cruise_s),
                                    "overlap": float(overlap),
                                    "ego_width_m": float(ego_width_m),
                                })
                                idx += 1
    else:
        initial_gap = float(cfg["initial_gap_m"])
        for ego_kmh in ego_speeds:
            for overlap in overlaps:
                for bp_id in leads:
                    for weather in weathers:
                        short = _blueprint_short(bp_id)
                        ep_name = (
                            f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                            f"{int(ego_kmh)}kmh_{short}_{_fmt_overlap(overlap)}"
                        )
                        episodes.append({
                            "episode": ep_name,
                            "scenario": scenario_name,
                            "weather": weather,
                            "ego_kmh": float(ego_kmh),
                            "lead_kmh": float(ego_kmh) if follow_ego else lead_kmh,
                            "lead_blueprint": bp_id,
                            "initial_gap_m": initial_gap,
                            "lead_brake": None,
                            "lead_decel_mps2": None,
                            "cruise_s": None,
                            "overlap": float(overlap),
                            "ego_width_m": float(ego_width_m),
                        })
                        idx += 1
    return idx


def _build_fcw_plan_v2(protocol: dict) -> list[dict]:
    """capture_version 2 plan: speeds x overlaps x variants (+ PED impact_points)."""
    scenarios = protocol["scenarios"]
    episodes: list[dict] = []
    idx = 0
    ego_width_m = float(protocol.get("ego_width_m", 2.1))
    ped_clearance_m = float(protocol.get("ped_start_clearance_m", 2.0))
    near_side_right = bool(protocol.get("ped_near_side_right", True))
    warmup_s = float(protocol.get("warmup_s", 2.0))

    for scenario_name, cfg in scenarios.items():
        weathers = _scenario_weathers(protocol, cfg["weathers"])

        if _is_ped_scenario(scenario_name):
            is_obs = scenario_name == "PED_OBS"
            walkers = [str(x) for x in protocol["walker_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            ped_speed_kmh = float(cfg["ped_speed_kmh"])
            ped_cross_at_m = float(cfg["ped_cross_at_m"])
            impact_points = [float(x) for x in cfg.get("impact_points", [0.5])]
            width = float(cfg.get("ego_width_m", ego_width_m))
            obs_pose = None
            if is_obs:
                parked_bp = str(cfg["parked_blueprint"])
                parked_front_gap_m = float(cfg.get("parked_front_gap_m", 0.5))
                parked_half_width_m = float(cfg.get("parked_half_width_m", 0.9))
                obs_pose = ped_obs_start_pose(
                    ped_cross_at_m,
                    parked_half_width_m=parked_half_width_m,
                    front_gap_m=parked_front_gap_m,
                    lane_width_m=float(protocol.get("lane_width_m", 3.5)),
                    ego_width_m=width,
                    near_side_right=near_side_right,
                )
            if "ped_start_lateral_m" in cfg:
                start_lat = float(cfg["ped_start_lateral_m"])
            elif obs_pose is not None:
                start_lat = float(obs_pose["ped_start_lateral_m"])
            else:
                start_lat = ped_v2_lateral_start_m(width, ped_clearance_m, near_side_right)
            for ego_kmh in ego_speeds:
                for impact_point in impact_points:
                    d_impact = ped_v2_d_impact_m(
                        float(ego_kmh), ped_speed_kmh, start_lat, impact_point, width, near_side_right,
                    )
                    t_trigger = ped_v2_trigger_time_s(
                        float(ego_kmh), ped_speed_kmh, ped_cross_at_m, start_lat,
                        impact_point, width, near_side_right,
                    )
                    ego_preroll_m = ped_v2_ego_preroll_m(
                        float(ego_kmh), float(t_trigger), warmup_s,
                    )
                    ped_cross_eff = float(ped_cross_at_m) + float(ego_preroll_m)
                    if ego_preroll_m > 1e-12:
                        # One frame after NCAP open; runtime early_s disabled for preroll.
                        t_trigger = float(warmup_s) + 1.0 + 0.1
                    ip_pct = int(round(float(impact_point) * 100.0))
                    for bp_id in walkers:
                        for weather in weathers:
                            short = _blueprint_short(bp_id)
                            ep_name = (
                                f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                                f"{int(ego_kmh)}kmh_{short}_ip{ip_pct}"
                            )
                            ep_dict = {
                                "episode": ep_name,
                                "scenario": scenario_name,
                                "weather": weather,
                                "ego_kmh": float(ego_kmh),
                                "lead_kmh": 0.0,
                                "lead_blueprint": bp_id,
                                "ped_speed_kmh": ped_speed_kmh,
                                "ped_start_lateral_m": float(start_lat),
                                "ped_cross_at_m": float(ped_cross_eff),
                                "ego_preroll_m": float(ego_preroll_m),
                                "impact_point": float(impact_point),
                                "impact_offset_m": 0.0,
                                "d_impact_m": float(d_impact),
                                "t_trigger_s": float(t_trigger),
                                "trigger_dist_m": float(ego_kmh) / 3.6 * float(t_trigger),
                                "ego_width_m": width,
                                "ped_near_side_right": near_side_right,
                                "lead_brake": None,
                                "cruise_s": None,
                            }
                            if obs_pose is not None:
                                ep_dict.update({
                                    "parked_blueprint": parked_bp,
                                    "parked_front_gap_m": parked_front_gap_m,
                                    "parked_half_width_assumed_m": parked_half_width_m,
                                    "parked_center_lateral_m": float(start_lat),
                                    "parked_inner_edge_lateral_m": float(
                                        obs_pose["parked_inner_edge_lateral_m"]
                                    ),
                                })
                            episodes.append(ep_dict)
                            idx += 1
            continue

        if scenario_name in ("CUTIN_CLOSE", "MOTO_CUTIN"):
            if scenario_name == "MOTO_CUTIN":
                leads = [str(x) for x in protocol["moto_blueprints"]]
            else:
                leads = [str(x) for x in protocol["lead_blueprints"]]
            ego_speeds = list(cfg["ego_kmh"])
            # amendment 65: other_kmh_delta / cut_gap_m may be lists (cartesian product);
            # list mode adds _d<delta> to the name, scalar configs keep the old names.
            list_mode = isinstance(cfg["other_kmh_delta"], (list, tuple)) or isinstance(
                cfg["cut_gap_m"], (list, tuple)
            )
            deltas = [float(x) for x in _as_list(cfg["other_kmh_delta"])]
            cut_gaps = [float(x) for x in _as_list(cfg["cut_gap_m"])]
            other_ahead_m = float(cfg["other_ahead_m"])
            other_brake = float(cfg["other_brake"])
            for ego_kmh in ego_speeds:
                for other_kmh_delta in deltas:
                    for cut_gap_m in cut_gaps:
                        for bp_id in leads:
                            for weather in weathers:
                                short = _blueprint_short(bp_id)
                                suffix = f"_c{_fmt_num(cut_gap_m)}"
                                if list_mode:
                                    suffix += f"_d{_fmt_num(other_kmh_delta)}"
                                ep_name = (
                                    f"ep{idx:03d}_{scenario_name}_{weather['name']}_"
                                    f"{int(ego_kmh)}kmh_{short}{suffix}"
                                )
                                episodes.append({
                                    "episode": ep_name,
                                    "scenario": scenario_name,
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

        if scenario_name == "REVEAL":
            # cut-out: lead at ego speed lead_gap_m ahead leaves the ego lane and uncovers a
            # stationary car; hazard blueprint = the stationary car (GT rows refer to it).
            stationary_bps = [
                str(x) for x in (cfg.get("stationary_blueprints") or protocol["lead_blueprints"])
            ]
            cutout_bp = str(cfg.get("cutout_blueprint") or protocol["lead_blueprints"][0])
            lead_gap_m = float(cfg.get("lead_gap_m", 15.0))
            lc_duration_s = float(cfg.get("lc_duration_s", 2.0))
            lc_start_s = float(cfg["lc_start_s"]) if "lc_start_s" in cfg else warmup_s + 2.0
            for ego_kmh in list(cfg["ego_kmh"]):
                for reveal_ttc_s in [float(x) for x in _as_list(cfg["reveal_ttc_s"])]:
                    geo = reveal_geometry(
                        float(ego_kmh) / 3.6, lead_gap_m, reveal_ttc_s, lc_duration_s,
                        lc_start_s=lc_start_s,
                        ego_width_m=ego_width_m,
                        lead_width_m=float(cfg.get("lead_width_m", 2.0)),
                        lane_width_m=float(protocol.get("lane_width_m", 3.5)),
                    )
                    for bp_id in stationary_bps:
                        for weather in weathers:
                            short = _blueprint_short(bp_id)
                            ep_name = (
                                f"ep{idx:03d}_REVEAL_{weather['name']}_"
                                f"{int(ego_kmh)}kmh_{short}_r{_fmt_num(reveal_ttc_s)}"
                            )
                            episodes.append({
                                "episode": ep_name,
                                "scenario": "REVEAL",
                                "weather": weather,
                                "ego_kmh": float(ego_kmh),
                                # speed of the cut-out lead (= ego); the hazard is stationary
                                "lead_kmh": float(ego_kmh),
                                "lead_blueprint": bp_id,
                                "cutout_blueprint": cutout_bp,
                                "lead_gap_m": lead_gap_m,
                                "reveal_ttc_s": float(reveal_ttc_s),
                                "lc_start_s": geo["lc_start_s"],
                                "lc_duration_s": geo["lc_duration_s"],
                                "t_reveal_planned_s": geo["t_reveal_planned_s"],
                                "t_collision_planned_s": geo["t_collision_planned_s"],
                                "reveal_dist_m": geo["reveal_dist_m"],
                                "stationary_gap_m": geo["stationary_gap_m"],
                                "ego_width_m": ego_width_m,
                                "lead_brake": None,
                                "cruise_s": None,
                            })
                            idx += 1
            continue

        if _is_moto_scenario(scenario_name):
            leads = [str(x) for x in protocol["moto_blueprints"]]
        else:
            leads = [str(x) for x in protocol["lead_blueprints"]]
        idx = _append_vehicle_hazard_episodes_v2(
            episodes, idx, scenario_name, cfg, weathers, leads, ego_width_m,
        )
    return episodes


def build_fcw_plan(protocol: dict) -> list[dict]:
    """Expand protocol scenarios into the FCW episode plan (no CARLA)."""
    if int(protocol.get("capture_version", 1)) == 2:
        return _build_fcw_plan_v2(protocol)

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
            sensor.other_type_id = "unknown"
        if sensor.other_type_id is None:
            sensor.other_type_id = "unknown"

    sensor.listen(_on_collision)
    return sensor


# Large (tiled) maps stream tiles around the actor with role_name "hero".
# Docs: https://carla.readthedocs.io/en/latest/large_map_overview/
_LARGE_MAP_NAMES = frozenset({"Town12", "Town13", "Town15"})


def _is_large_map(protocol: dict) -> bool:
    if bool(protocol.get("large_map")):
        return True
    map_name = str(protocol.get("carla", {}).get("map", "")).split("/")[-1]
    return map_name in _LARGE_MAP_NAMES


def _large_map_warmup_ticks(protocol: dict) -> int:
    return int(protocol.get("large_map_warmup_ticks", 40))


def _configure_ego_bp_large_map(ego_bp, protocol: dict) -> None:
    if _is_large_map(protocol) and ego_bp.has_attribute("role_name"):
        ego_bp.set_attribute("role_name", "hero")


def _apply_large_map_world_settings(settings, protocol: dict) -> None:
    """Optional tile_stream_distance / actor_active_distance for large maps.

    See https://carla.readthedocs.io/en/latest/large_map_overview/
    """
    if not _is_large_map(protocol):
        return
    tsd = protocol.get("tile_stream_distance")
    if tsd is None:
        return
    tsd_f = float(tsd)
    settings.tile_stream_distance = tsd_f
    aad = protocol.get("actor_active_distance")
    if aad is not None:
        settings.actor_active_distance = float(aad)
    else:
        cur = float(getattr(settings, "actor_active_distance", tsd_f))
        settings.actor_active_distance = min(tsd_f, cur)


def _stream_warmup_ego(world, ego, pose, n_ticks: int) -> None:
    """Warm tile streaming around hero before spawning other actors / sensors.

    Not recorded (before t=0). Same in pass 1 and pass 2.
    See https://carla.readthedocs.io/en/latest/large_map_overview/
    """
    if n_ticks <= 0:
        return
    ego.set_simulate_physics(False)
    for _ in range(int(n_ticks)):
        world.tick()
    ego.set_transform(pose)
    ego.set_simulate_physics(True)


def _spawn_from_start_segment(map_, carla, segment: dict, offset_m: float = DEFAULT_EGO_START_OFFSET_M):
    """Ego start = segment start + offset_m along the same lane (protocol start_segments)."""
    road_id = int(segment["road_id"])
    lane_id = int(segment["lane_id"])
    s0 = float(segment["s_start"])
    wp = map_.get_waypoint_xodr(road_id, lane_id, s0)
    if wp is None:
        st = segment["start"]
        wp = map_.get_waypoint(
            carla.Location(x=float(st["x"]), y=float(st["y"]), z=float(st["z"])),
            project_to_road=True,
        )
    if wp is None:
        raise RuntimeError(
            f"start_segments: cannot resolve waypoint road={road_id} lane={lane_id} s={s0}"
        )
    dest = _walk_waypoint(wp, float(offset_m))
    tf = dest.transform
    tf.location.z += 0.5
    return tf


def _load_episode_meta_sidecar(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            meta = json.loads(line)
            out[str(meta["name"])] = meta
    return out


def _append_episode_meta_sidecar(path: Path, meta: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")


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


def _max_yaw_dev_ahead_m(map_, location, length_m: float, step_m: float = 2.0):
    """Max |yaw-yaw0| (deg) over the next ``length_m``, or None if chain breaks/junction.

    Used to reject PED probe spawns whose approach curves enough to blow the
    0.1 m ego_lateral gate over long ped_cross_at_m (smoke Town01/05 @ 90 m).
    """
    wp0 = map_.get_waypoint(location, project_to_road=True)
    if wp0 is None:
        return None
    yaw0 = float(wp0.transform.rotation.yaw)
    max_dev = 0.0
    travelled = 0.0
    cur = wp0
    need = float(length_m)
    step = float(step_m)
    while travelled + 1e-9 < need:
        d = min(step, need - travelled)
        nxt = cur.next(d)
        if not nxt:
            return None
        cur = nxt[0]
        if cur.is_junction:
            return None
        max_dev = max(max_dev, yaw_diff_deg(float(cur.transform.rotation.yaw), yaw0))
        travelled += d
    return float(max_dev)


# Hard reject for PED probe spawns (deg). Ranking still prefers lower yaw_dev.
# Proving-ground DEFAULT_MAX_YAW_DEV_DEG (2°) is too tight for map spawn probes
# (Town02 smoke has ~2–5° over 90 m yet tracks <0.01 m laterally).
PED_PROBE_MAX_YAW_DEV_DEG = 8.0


def _ped_plan_straight_need_m(plan: list[dict], margin_m: float = 5.0) -> float:
    """Metres of straight approach required for PED episodes in ``plan`` (0 if none)."""
    crosses = [
        float(ep.get("ped_cross_at_m") or 0.0)
        for ep in plan
        if _is_ped_scenario(ep.get("scenario"))
    ]
    if not crosses:
        return 0.0
    return max(crosses) + float(margin_m)


def _auto_ped_start_segments(map_, n_need: int, l_req_m: float) -> list[dict]:
    """Discover straight Driving-lane segments (no config edit) for PED smoke/test maps.

    Uses the same yaw-dev / length rules as the proving-ground probe so probe-spawn
    towns (01/02/05) get highway-like start_segments when the protocol omits them.
    """
    from collections import defaultdict

    wps = map_.generate_waypoints(2.0)
    groups: dict[tuple[int, int], list] = defaultdict(list)
    for wp in wps:
        if not str(wp.lane_type).endswith("Driving"):
            continue
        groups[(int(wp.road_id), int(wp.lane_id))].append(wp)

    found: list[dict] = []
    for key in sorted(groups.keys()):
        members = sorted(groups[key], key=lambda w: float(w.s))
        if not members:
            continue
        cur = members[0]
        chain: list = []
        seen: set[tuple[int, int, int]] = set()
        travelled = 0.0
        while cur is not None and travelled < 5000.0:
            sk = (int(cur.road_id), int(cur.lane_id), int(round(float(cur.s) * 100.0)))
            if sk in seen:
                break
            seen.add(sk)
            tf = cur.transform
            chain.append(
                WaypointSample(
                    road_id=int(cur.road_id),
                    lane_id=int(cur.lane_id),
                    s=float(cur.s),
                    x=float(tf.location.x),
                    y=float(tf.location.y),
                    z=float(tf.location.z),
                    yaw_deg=float(tf.rotation.yaw),
                    lane_width=float(cur.lane_width),
                    is_junction=bool(cur.is_junction),
                    lane_type=str(cur.lane_type).split(".")[-1],
                )
            )
            nxt = cur.next(1.0)
            if not nxt:
                break
            nxt0 = nxt[0]
            if int(nxt0.road_id) != int(cur.road_id) or int(nxt0.lane_id) != int(cur.lane_id):
                break
            travelled += 1.0
            cur = nxt0
        if len(chain) < 2:
            continue
        for seg in find_straight_segments(
            chain, l_req_m=float(l_req_m), max_yaw_dev_deg=DEFAULT_MAX_YAW_DEV_DEG,
        ):
            cleaned = {k: v for k, v in seg.items() if k != "_samples"}
            cleaned["segment_id"] = (
                f"r{cleaned['road_id']}_l{cleaned['lane_id']}_s{cleaned['s_start']:.1f}"
            )
            found.append(cleaned)
    found.sort(key=lambda s: (-float(s["length_m"]), int(s["road_id"]), int(s["lane_id"])))
    # Dedup by (road, lane, rounded s_start)
    out: list[dict] = []
    seen_seg: set[tuple[int, int, int]] = set()
    for seg in found:
        key = (int(seg["road_id"]), int(seg["lane_id"]), int(round(float(seg["s_start"]))))
        if key in seen_seg:
            continue
        seen_seg.add(key)
        out.append(seg)
        if len(out) >= int(n_need):
            break
    return out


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
    """Walker on the RIGHT of the ego lane at ped_cross_at_m ahead of spawn.

    Spawn z is raised (+1.0 m) so the walker does not embed in the sidewalk
    collision mesh (embedding + navmesh snap was relocating the centre by ~10 m).
    """
    wp0 = map_.get_waypoint(spawn.location, project_to_road=True)
    cross_wp = _walk_waypoint(wp0, float(ped_cross_at_m))
    tf = cross_wp.transform
    right = tf.get_right_vector()
    lat = float(ped_start_lateral_m)
    tf.location.x += right.x * lat
    tf.location.y += right.y * lat
    # Raise above mesh; settle loop re-pins transform with physics off.
    tf.location.z += 1.0
    # Face left (toward lane): opposite of right
    left_yaw = math.degrees(math.atan2(-right.y, -right.x))
    tf.rotation.yaw = left_yaw
    return tf, cross_wp, right


def _ped_obs_parked_transform(
    map_,
    spawn,
    ped_cross_at_m: float,
    parked_center_lateral_m: float,
    front_gap_m: float,
    parked_ext_x_m: float,
):
    """PED_OBS parked car: front bumper ``front_gap_m`` before the crossing point, kerb side.

    Same lane walk + right-vector offset as ``_ped_transform`` (walker is placed on the
    crossing line), heading = lane heading. z is raised; the spawn helper retries z.
    """
    wp0 = map_.get_waypoint(spawn.location, project_to_road=True)
    along_m = float(ped_cross_at_m) - float(front_gap_m) - float(parked_ext_x_m)
    park_wp = _walk_waypoint(wp0, along_m)
    tf = park_wp.transform
    right = tf.get_right_vector()
    lat = float(parked_center_lateral_m)
    tf.location.x += right.x * lat
    tf.location.y += right.y * lat
    tf.location.z += 0.5
    return tf


def _pick_spawn_with_adjacent_lane(map_, spawn, selected_spawns, episode_idx: int):
    """Spawn with a same-direction adjacent lane: ``spawn`` itself, else the next selected one."""
    cands = [spawn] + [
        selected_spawns[(episode_idx + k) % len(selected_spawns)]
        for k in range(len(selected_spawns))
    ]
    for cand in cands:
        wp = map_.get_waypoint(cand.location, project_to_road=True)
        try:
            _adjacent_lane_wp(wp)
        except RuntimeError:
            continue
        return cand
    raise RuntimeError("no start pose has a same-direction adjacent lane")


def _shift_to_bumper_gap(carla, world, ego, actor, target_gap_m: float, tol_m: float = 0.05) -> None:
    """One-shot correction: move ``actor`` along ego forward so the bumper gap equals the target."""
    cur = bumper_gap_m(
        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
        _actor_xyz(actor), _actor_yaw(actor), _actor_extent(actor),
    )
    if cur is None or abs(float(cur) - float(target_gap_m)) <= float(tol_m):
        return
    err = float(cur) - float(target_gap_m)
    fwd = ego.get_transform().get_forward_vector()
    loc = actor.get_location()
    actor.set_transform(carla.Transform(
        carla.Location(
            x=loc.x - float(fwd.x) * err,
            y=loc.y - float(fwd.y) * err,
            z=loc.z,
        ),
        actor.get_transform().rotation,
    ))
    world.tick()


def _spawn_walker(world, carla, bp, ped_tf):
    """Spawn walker with z retries; CARLA occasionally collides at the planned pose."""
    base_z = float(ped_tf.location.z)
    last_err: Exception | None = None
    for dz in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        tf = carla.Transform(
            carla.Location(
                x=float(ped_tf.location.x),
                y=float(ped_tf.location.y),
                z=base_z + float(dz),
            ),
            ped_tf.rotation,
        )
        try:
            walker = world.try_spawn_actor(bp, tf)
        except Exception as exc:  # noqa: BLE001 — surface last CARLA spawn error
            last_err = exc
            walker = None
        if walker is not None:
            return walker
        try:
            return world.spawn_actor(bp, tf)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        world.tick()
    raise RuntimeError(f"walker spawn failed after z-retries: {last_err}")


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


# Defaults when protocol has no lateral_ctrl block (do not edit configs).
# look-ahead kappa covers actuator lag; mild ff_scale; Stanley soft enough at 80 km/h.
DEFAULT_LATERAL_CTRL = {"k": 4.0, "eps": 2.0, "limit": 0.6, "ff_scale": 1.15}
# Warmup CV -> shadow PI (still under CV) -> disable CV + apply last shadow cmd.
SHADOW_HANDOVER_S = 0.5


def curvature_kappa_from_xy(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float,
) -> float:
    """Signed path curvature (1/m) at the middle of three xy samples; + = right turn.

    Menger curvature with sign from the right-handed z-cross in CARLA's UE frame
    (Y-right): positive when the path bends to the right.
    """
    ax, ay = float(x1) - float(x0), float(y1) - float(y0)
    bx, by = float(x2) - float(x1), float(y2) - float(y1)
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la < 1e-9 or lb < 1e-9:
        return 0.0
    # turn angle from segment a to b ( + = right in UE / CARLA)
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    dtheta = math.atan2(cross, dot)
    ds = 0.5 * (la + lb)
    if ds < 1e-9:
        return 0.0
    return float(dtheta / ds)


def curvature_feedforward_steer(
    kappa: float,
    wheelbase_m: float,
    max_steer_rad: float,
    limit: float = 0.6,
) -> float:
    """Kinematic-bicycle feed-forward steer: atan(L * kappa) / max_steer; + = right."""
    ms = float(max_steer_rad) if abs(float(max_steer_rad)) > 1e-12 else 1.0
    delta = math.atan(float(wheelbase_m) * float(kappa))
    return max(-float(limit), min(float(limit), delta / ms))


def stanley_correction_rad(
    heading_error_rad: float,
    cross_track_m: float,
    speed_mps: float,
    k: float = 4.0,
    eps: float = 2.0,
) -> float:
    """Stanley term (radians): heading_error + atan2(k * cross_track, v + eps).

    Sign convention + = right (same as pure_pursuit_steer). Caller should pass
    cross_track_m = -lateral_from_route when lateral is + = right of path.
    """
    return float(heading_error_rad) + math.atan2(
        float(k) * float(cross_track_m), float(speed_mps) + float(eps),
    )


def stanley_steer_cmd(
    kappa: float,
    heading_error_rad: float,
    cross_track_m: float,
    speed_mps: float,
    wheelbase_m: float,
    max_steer_rad: float,
    k: float = 4.0,
    eps: float = 2.0,
    limit: float = 0.6,
    ff_scale: float = 1.15,
) -> float:
    """Feed-forward curvature + Stanley correction, clamped to [-limit, limit]."""
    ms = float(max_steer_rad) if abs(float(max_steer_rad)) > 1e-12 else 1.0
    ff = float(ff_scale) * math.atan(float(wheelbase_m) * float(kappa))
    sc = stanley_correction_rad(heading_error_rad, cross_track_m, speed_mps, k=k, eps=eps)
    return max(-float(limit), min(float(limit), (ff + sc) / ms))


def offset_target_xy(wp_xy, right_xy, off):
    """Lateral offset of a waypoint xy along the lane right vector."""
    return (
        float(wp_xy[0]) + float(right_xy[0]) * float(off),
        float(wp_xy[1]) + float(right_xy[1]) * float(off),
    )


def _horizontal_speed(actor) -> float:
    """Horizontal (xy) speed in m/s — used for v2 speed hold / PI."""
    v = actor.get_velocity()
    return math.sqrt(float(v.x) * float(v.x) + float(v.y) * float(v.y))


def _build_lane_route(map_, location, step_m: float = 1.0, length_m: float = 600.0) -> list:
    """Fixed lane route: waypoints from spawn along the lane every step_m (first next())."""
    wp = map_.get_waypoint(location, project_to_road=True)
    if wp is None:
        return []
    route = [wp]
    cur = wp
    travelled = 0.0
    while travelled + step_m <= length_m + 1e-9:
        nxt = cur.next(float(step_m))
        if not nxt:
            break
        cur = nxt[0]
        route.append(cur)
        travelled += float(step_m)
    return route


def _route_nearest_index(route, loc_xyz) -> int:
    """Index of the route waypoint nearest to loc_xyz in the xy plane."""
    if not route:
        return 0
    x, y = float(loc_xyz[0]), float(loc_xyz[1])
    best_i, best_d = 0, float("inf")
    for i, wp in enumerate(route):
        dx = float(wp.transform.location.x) - x
        dy = float(wp.transform.location.y) - y
        d = dx * dx + dy * dy
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _signed_lateral_from_route(route, loc_xyz) -> float:
    """Signed lateral metres from the ego route (+ = right of route)."""
    if not route:
        return 0.0
    wp = route[_route_nearest_index(route, loc_xyz)]
    right = wp.transform.get_right_vector()
    dx = float(loc_xyz[0]) - float(wp.transform.location.x)
    dy = float(loc_xyz[1]) - float(wp.transform.location.y)
    return float(dx * right.x + dy * right.y)


def _route_pure_pursuit_steer(route, actor, lateral_offset_m: float = 0.0) -> float:
    """Pure-pursuit on a fixed precomputed route (v2: never get_waypoint for steering)."""
    if not route:
        return 0.0
    loc = actor.get_location()
    nearest = _route_nearest_index(route, (loc.x, loc.y, loc.z))
    speed_mps = _horizontal_speed(actor)
    lookahead_m = max(6.0, 0.8 * speed_mps)
    look_steps = max(1, int(round(lookahead_m)))
    target_wp = route[min(len(route) - 1, nearest + look_steps)]
    target_loc = target_wp.transform.location
    right = target_wp.transform.get_right_vector()
    tx, ty = offset_target_xy(
        (target_loc.x, target_loc.y),
        (right.x, right.y),
        lateral_offset_m,
    )
    fwd = actor.get_transform().get_forward_vector()
    dx = float(tx - loc.x)
    dy = float(ty - loc.y)
    alpha = math.atan2(
        float(fwd.x) * dy - float(fwd.y) * dx,
        float(fwd.x) * dx + float(fwd.y) * dy,
    )
    return pure_pursuit_steer(alpha, lookahead_m)


def _vehicle_wheelbase_max_steer(actor) -> tuple[float, float]:
    """Wheelbase (m) and max steer (rad) from CARLA vehicle physics.

    PythonAPI: actor.get_physics_control() -> VehiclePhysicsControl.wheels
    (list of WheelPhysicsControl); each has .position (Vector3D relative to CoM)
    and .max_steer_angle (degrees). Wheelbase = max(x) - min(x) over wheels;
    if the span looks like centimetres (> 20), convert to metres.
    """
    pc = actor.get_physics_control()
    wheels = list(pc.wheels)
    if not wheels:
        return 2.8, math.radians(70.0)
    xs = [float(w.position.x) for w in wheels]
    span = max(xs) - min(xs)
    wheelbase_m = span / 100.0 if span > 20.0 else span
    if wheelbase_m < 0.5:
        wheelbase_m = 2.8
    max_steer_deg = max(float(w.max_steer_angle) for w in wheels)
    if max_steer_deg < 1e-3:
        max_steer_deg = 70.0
    return float(wheelbase_m), math.radians(max_steer_deg)


def _route_kappa_at(route, index: int) -> float:
    """Signed curvature (1/m) at route[index] from neighbouring waypoints; + = right."""
    n = len(route)
    if n < 3:
        return 0.0
    i = max(1, min(int(index), n - 2))
    p0 = route[i - 1].transform.location
    p1 = route[i].transform.location
    p2 = route[i + 1].transform.location
    return curvature_kappa_from_xy(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y)


def _route_stanley_steer(
    route,
    actor,
    lateral_offset_m: float = 0.0,
    wheelbase_m: float = 2.8,
    max_steer_rad: float = math.radians(70.0),
    k: float = 4.0,
    eps: float = 2.0,
    limit: float = 0.6,
    ff_scale: float = 1.15,
) -> float:
    """Curvature feed-forward + Stanley on a fixed 1 m route (+ = right)."""
    if not route:
        return 0.0
    loc = actor.get_location()
    nearest = _route_nearest_index(route, (loc.x, loc.y, loc.z))
    wp = route[nearest]
    # Lateral of actor relative to the offset path (+ = right of path).
    right = wp.transform.get_right_vector()
    dx = float(loc.x) - float(wp.transform.location.x)
    dy = float(loc.y) - float(wp.transform.location.y)
    lateral = float(dx * right.x + dy * right.y) - float(lateral_offset_m)
    # Heading error: angle from vehicle forward to route tangent (+ = route to the right).
    fwd = actor.get_transform().get_forward_vector()
    rf = wp.transform.get_forward_vector()
    heading_err = math.atan2(
        float(fwd.x) * float(rf.y) - float(fwd.y) * float(rf.x),
        float(fwd.x) * float(rf.x) + float(fwd.y) * float(rf.y),
    )
    speed = _horizontal_speed(actor)
    # Speed-based kappa look-ahead (~0.4 s) to cover steering actuator lag.
    look_ahead = max(5, int(round(speed * 0.40)))
    kappa = _route_kappa_at(route, min(len(route) - 1, nearest + look_ahead))
    # Stanley cross-track: + means steer right; path is left of vehicle when lateral>0.
    return stanley_steer_cmd(
        kappa,
        heading_err,
        -lateral,
        speed,
        wheelbase_m,
        max_steer_rad,
        k=k,
        eps=eps,
        limit=limit,
        ff_scale=ff_scale,
    )


def _cruise_throttle_ff(speed_mps: float, kappa: float = 0.0) -> float:
    """Feed-forward throttle to preload PI integral after constant-velocity warmup.

    Optional |kappa| term covers extra drag on curved segments.
    """
    v = float(speed_mps)
    # Empirically matched to Model3 coast/drag under Town04 loads.
    base = 0.03 * v + 0.10 * (v / 10.0) ** 2 + 0.22
    curve = 0.35 * abs(float(kappa)) * max(v, 0.0)
    return max(0.0, min(1.0, base + curve))


def _preload_pi_integral(speed_mps: float, kappa: float, ki: float) -> float:
    """Integral state that reproduces feed-forward throttle at zero speed error."""
    if float(ki) <= 1e-12:
        return 0.0
    return _cruise_throttle_ff(speed_mps, kappa) / float(ki)


def _route_kappa_near_actor(route, actor) -> float:
    """Curvature at the actor's nearest route index (0 if no route)."""
    if not route:
        return 0.0
    i = _route_nearest_index(route, _actor_xyz(actor))
    return _route_kappa_at(route, i)


def _snap_actor_to_route(carla, actor, route, lateral_offset_m: float = 0.0) -> None:
    """Place actor on the route (xy + yaw) at the nearest waypoint, keeping z."""
    if not route:
        return
    loc = actor.get_location()
    nearest = _route_nearest_index(route, (loc.x, loc.y, loc.z))
    wp = route[nearest]
    right = wp.transform.get_right_vector()
    off = float(lateral_offset_m)
    tf = wp.transform
    actor.set_transform(carla.Transform(
        carla.Location(
            x=float(tf.location.x) + float(right.x) * off,
            y=float(tf.location.y) + float(right.y) * off,
            z=float(loc.z),
        ),
        tf.rotation,
    ))


def _enable_cv_local(carla, actor, speed_mps: float, scale: float = 1.0) -> None:
    """Constant velocity in LOCAL frame (CARLA PythonAPI: velocity is local-space m/s)."""
    actor.enable_constant_velocity(
        carla.Vector3D(float(speed_mps) * float(scale), 0.0, 0.0)
    )


def _cv_scale_for_target(meas_mps: float, target_mps: float, prev_scale: float) -> float:
    """Adapt CV command scale so measured horizontal speed matches target."""
    if target_mps <= 1e-6:
        return 1.0
    if meas_mps <= 0.5:
        return float(prev_scale)
    desired = float(prev_scale) * float(target_mps) / float(meas_mps)
    new = 0.80 * float(prev_scale) + 0.20 * desired
    return max(0.80, min(1.50, new))


def _set_forward_velocity(carla, actor, speed_mps: float) -> None:
    fwd = actor.get_transform().get_forward_vector()
    v = float(speed_mps)
    actor.set_target_velocity(carla.Vector3D(fwd.x * v, fwd.y * v, fwd.z * v))


def _hold_speed_mps(
    carla, actor, v_tgt: float, v_meas: float, scale: float, *, adapt: bool = True,
) -> float:
    """Hold horizontal speed with scaled CV + scaled set_target_velocity."""
    if adapt:
        s = _cv_scale_for_target(float(v_meas), float(v_tgt), float(scale))
    else:
        s = float(scale)
    _enable_cv_local(carla, actor, float(v_tgt), float(s))
    _set_forward_velocity(carla, actor, float(v_tgt) * float(s))
    return s


def _disable_cv(actor, carla_mod=None) -> None:
    try:
        actor.disable_constant_velocity()
    except Exception:
        pass
    if carla_mod is not None:
        try:
            actor.enable_constant_velocity(carla_mod.Vector3D(0.0, 0.0, 0.0))
            actor.disable_constant_velocity()
        except Exception:
            pass


def _lane_pure_pursuit_steer(map_, actor, lateral_offset_m: float = 0.0) -> float:
    loc = actor.get_location()
    wp = map_.get_waypoint(loc, project_to_road=True)
    speed_mps = _velocity_norm(actor)
    lookahead_m = max(6.0, 0.8 * speed_mps)
    nxt = wp.next(lookahead_m) if wp is not None else None
    target_wp = nxt[0] if nxt else wp
    if target_wp is None:
        return 0.0
    target_loc = target_wp.transform.location
    right = target_wp.transform.get_right_vector()
    tx, ty = offset_target_xy(
        (target_loc.x, target_loc.y),
        (right.x, right.y),
        lateral_offset_m,
    )
    fwd = actor.get_transform().get_forward_vector()
    dx = float(tx - loc.x)
    dy = float(ty - loc.y)
    alpha = math.atan2(
        float(fwd.x) * dy - float(fwd.y) * dx,
        float(fwd.x) * dx + float(fwd.y) * dy,
    )
    return pure_pursuit_steer(alpha, lookahead_m)


def _probe_blueprint_extent(
    world, carla, bp, spawn, extent_cache: dict, bp_id: str, *, large_map: bool = False,
):
    """Cache and return bounding-box extent; probe at spawn raised by z+50 m.

    On large (tiled) maps, probing above an unloaded tile can ghost-spawn at the
    origin and leave a blocker on the road — use a map spawn point instead.
    See https://carla.readthedocs.io/en/latest/large_map_overview/
    """
    if bp_id in extent_cache:
        return extent_cache[bp_id]
    if large_map:
        sps = world.get_map().get_spawn_points()
        if not sps:
            raise RuntimeError(f"large_map extent probe: no spawn points for {bp_id}")
        base = sps[0]
        probe_tf = carla.Transform(
            carla.Location(
                x=float(base.location.x),
                y=float(base.location.y),
                z=float(base.location.z) + 50.0,
            ),
            base.rotation,
        )
    else:
        probe_tf = carla.Transform(
            carla.Location(
                x=float(spawn.location.x),
                y=float(spawn.location.y),
                z=float(spawn.location.z) + 50.0,
            ),
            spawn.rotation,
        )
    tmp = world.try_spawn_actor(bp, probe_tf)
    if tmp is None:
        raise RuntimeError(f"extent probe try_spawn_actor returned None for {bp_id}")
    extent = _actor_extent(tmp)
    tmp.destroy()
    world.tick()
    extent_cache[bp_id] = extent
    return extent


def _lead_transform_gap_overlap(
    map_,
    spawn,
    bumper_gap_m_val: float,
    lateral_offset_m: float,
    ego_extent_x: float,
    lead_extent_x: float,
):
    """Place lead so bumper gap is exact and lateral offset is from lane centre."""
    center_sep = float(bumper_gap_m_val) + float(ego_extent_x) + float(lead_extent_x)
    lead_tf = _lead_transform_ahead(map_, spawn, center_sep)
    right = lead_tf.get_right_vector()
    off = float(lateral_offset_m)
    lead_tf.location.x += right.x * off
    lead_tf.location.y += right.y * off
    return lead_tf


def _empty_brake_meta(sched: dict | None) -> dict:
    return {
        "braked": False,
        "t_brake_s": None if sched is None else float(sched["t_brake_s"]),
        "brake": None if sched is None else float(sched["brake"]),
        "ramp_s": None if sched is None else float(sched.get("ramp_s", 0.0)),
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
    no_images: bool = False,
) -> dict:
    carla = _import_carla()
    t0 = time.time()
    client = carla.Client(host, port)
    client.set_timeout(120.0)
    world = None
    original_settings = None
    actors: list = []
    frames_path = out / "frames.jsonl"
    frames_dir = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Runtime needs camera.json even if capture is interrupted mid-set.
    camera_early = build_camera_profile(protocol)
    with (out / "camera.json").open("w", encoding="utf-8") as f:
        json.dump(camera_early, f, indent=1, ensure_ascii=False)
        f.write(chr(10))

    episode_meta = []
    n_frames = 0
    done_rows: dict[str, list[dict]] = {}
    meta_sidecar_path = out / EPISODE_META_SIDECAR
    sidecar_meta = _load_episode_meta_sidecar(meta_sidecar_path) if resume else {}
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
        # Always clear leftovers (interrupted runs / prior probes); never delete output dirs.
        leftovers = (
            list(world.get_actors().filter("sensor.*"))
            + list(world.get_actors().filter("vehicle.*"))
            + list(world.get_actors().filter("walker.*"))
            + list(world.get_actors().filter("controller.*"))
        )
        for a in leftovers:
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        client.set_timeout(120.0)
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(carla_cfg["fixed_delta_seconds"])
        _apply_large_map_world_settings(settings, protocol)
        world.apply_settings(settings)
        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(int(carla_cfg["seed"]))

        bp_lib = world.get_blueprint_library()
        ego_bp_id = str(protocol["ego_blueprint"])
        ego_bp = _require_blueprint(bp_lib, ego_bp_id)
        _configure_ego_bp_large_map(ego_bp, protocol)
        large_map = _is_large_map(protocol)
        lm_warmup = _large_map_warmup_ticks(protocol) if large_map else 0
        plan = build_fcw_plan(protocol)
        # amendment 65: the spawn / segment choice depends on the episode index; keep the index of the FULL plan so a
        # filtered run (--episodes, e.g. pass 2) replays the same geometry as the full pass-1 capture
        plan_idx = {ep["episode"]: i for i, ep in enumerate(plan)}
        if episodes_filter is not None:
            wanted = set(episodes_filter)
            plan = [ep for ep in plan if ep["episode"] in wanted]
        if max_episodes is not None:
            plan = plan[: max_episodes]
        lead_bp_cache: dict[str, object] = {}

        start_segments = protocol.get("start_segments")
        selected_spawns = []
        probe_report = {"candidates": [], "selected": [], "start_segments": bool(start_segments)}
        vehicle_bbox: dict[str, dict] = {}
        _extent_cache: dict[str, tuple] = {}

        ped_straight_need_m = _ped_plan_straight_need_m(plan)
        ped_max_yaw_dev = float(
            protocol.get("ped_max_yaw_dev_deg", PED_PROBE_MAX_YAW_DEV_DEG)
        )
        # PED smoke maps omit start_segments; auto-discover straight lanes so long
        # ped_cross (90 m) does not drift off probe-spawn curves (Town01/05).
        if (not start_segments) and ped_straight_need_m > 1e-9:
            n_seg = int(protocol.get("spawn_take", 2))
            l_req = float(ped_straight_need_m) + float(DEFAULT_EGO_START_OFFSET_M)
            auto_segs = _auto_ped_start_segments(world.get_map(), n_seg, l_req)
            if auto_segs:
                start_segments = auto_segs
                probe_report["start_segments"] = True
                probe_report["auto_start_segments"] = True
                probe_report["auto_l_req_m"] = l_req

        if start_segments:
            # Protocol-provided proving-ground poses (capture_version 2); skip spawn-point probe.
            if not isinstance(start_segments, list) or not start_segments:
                raise RuntimeError("protocol start_segments must be a non-empty list")
            map_probe = world.get_map()
            for i, seg in enumerate(start_segments):
                sp = _spawn_from_start_segment(map_probe, carla, seg)
                selected_spawns.append(sp)
                probe_report["selected"].append({
                    "segment_id": seg.get("segment_id"),
                    "road_id": seg.get("road_id"),
                    "lane_id": seg.get("lane_id"),
                    "s_start": seg.get("s_start"),
                    "episode_mod_index": i,
                })
        else:
            probe_chain_m = float(protocol.get("probe_chain_m", 450))
            probe_ahead_m = protocol.get("probe_ahead_m", [0, 150, 300])
            spawn_take = int(protocol.get("spawn_take", 4))

            scored, _ = select_spawn_points(
                world, carla, protocol, None, None, probe_chain_m=probe_chain_m,
            )
            # road-fraction probe with temporary ego (no route_skip_first).
            # For PED: rank probe-ok spawns by yaw_dev over ped_cross (prefer straight);
            # hard-reject only when yaw_dev is None (broken/junction) or > ped_max_yaw_dev.
            # Soft prefer: among survivors, take the spawn_take with lowest yaw_dev so Town02
            # (small but >2° drift over 110 m) still runs while Town01/05 curved spawns drop.
            skipped = 0
            map_probe = world.get_map()
            ped_ok_ranked: list[tuple[float, object, dict]] = []
            ped_fallback_ranked: list[tuple[float, object, dict]] = []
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
                    world, carla, ego, sem, map_probe, sp,
                    protocol["camera"]["mount_xyz_m"],
                    probe_ahead_m=probe_ahead_m,
                )
                yaw_dev = None
                if ped_straight_need_m > 1e-9 and probe.get("ok"):
                    yaw_dev = _max_yaw_dev_ahead_m(
                        map_probe, sp.location, ped_straight_need_m,
                    )
                cand = {
                    "road_id": road_id, "lane_id": lane_id, "s": s,
                    "yaw_dev_deg": yaw_dev,
                    "ped_straight_need_m": ped_straight_need_m if ped_straight_need_m > 1e-9 else None,
                    **probe,
                }
                probe_report["candidates"].append(cand)
                sem.stop()
                sem.destroy()
                actors.remove(sem)
                ego.destroy()
                actors.remove(ego)
                if probe["ok"] and protocol.get("apply_route_skip") and skipped < int(protocol.get("route_skip_first", 0)):
                    # v1/v2 protocols predate this flag: there route_skip_first was NOT applied (kept for reproducibility)
                    skipped += 1
                elif probe["ok"]:
                    if ped_straight_need_m > 1e-9:
                        score = (
                            float(yaw_dev)
                            if yaw_dev is not None
                            else 1.0e9
                        )
                        ped_fallback_ranked.append((score, sp, cand))
                        if yaw_dev is not None and float(yaw_dev) <= ped_max_yaw_dev + 1e-12:
                            ped_ok_ranked.append((float(yaw_dev), sp, cand))
                    else:
                        selected_spawns.append(sp)
                        probe_report["selected"].append(cand)
                        if len(selected_spawns) >= spawn_take:
                            break
            if ped_straight_need_m > 1e-9:
                pool = ped_ok_ranked if ped_ok_ranked else ped_fallback_ranked
                pool.sort(key=lambda t: t[0])
                probe_report["ped_spawn_fallback"] = not bool(ped_ok_ranked)
                for _yaw, sp, cand in pool[:spawn_take]:
                    selected_spawns.append(sp)
                    probe_report["selected"].append(cand)
            if not selected_spawns:
                raise RuntimeError("no spawn points passed route_rule road-fraction probe")

        record_every = int(carla_cfg["record_every_ticks"])
        dt = float(carla_cfg["fixed_delta_seconds"])
        max_episode_s = 45.0
        brake_extra_s = 15.0
        is_v2 = int(protocol.get("capture_version", 1)) == 2
        speed_pi = protocol.get("speed_pi", {})
        pi_kp = float(speed_pi.get("kp", 1.0))
        pi_ki = float(speed_pi.get("ki", 0.2))
        lat_cfg = protocol.get("lateral_ctrl") or {}
        lat_k = float(lat_cfg.get("k", DEFAULT_LATERAL_CTRL["k"]))
        lat_eps = float(lat_cfg.get("eps", DEFAULT_LATERAL_CTRL["eps"]))
        lat_limit = float(lat_cfg.get("limit", DEFAULT_LATERAL_CTRL["limit"]))
        lat_ff_scale = float(lat_cfg.get("ff_scale", DEFAULT_LATERAL_CTRL["ff_scale"]))

        for episode_idx, ep in enumerate(plan):
            episode_idx = plan_idx[ep["episode"]]
            if _free_gb(out) < 3.0:
                raise RuntimeError(f"less than 3 GB free at {out}; stopping before episode {episode_idx}")
            weather = ep["weather"]
            ego_kmh = float(ep["ego_kmh"])
            lead_kmh = float(ep["lead_kmh"])
            lead_bp_id = ep["lead_blueprint"]
            scenario = ep["scenario"]
            ep_name = ep["episode"]
            is_ped = _is_ped_scenario(scenario)
            is_ped_obs = scenario == "PED_OBS"
            is_reveal = scenario == "REVEAL"
            # CUTIN family. Legacy path (TM autopilot, CUTIN_CLOSE with a faster other vehicle)
            # is unchanged; slower-other CUTIN_CLOSE and MOTO_CUTIN run through the controlled
            # v2 machinery (warm-up, CV hold, lane-offset profile) so the trigger is deterministic.
            is_cutin_family = scenario in ("CUTIN_CLOSE", "MOTO_CUTIN")
            is_cutin_v2 = bool(
                is_cutin_family and is_v2
                and (scenario == "MOTO_CUTIN" or float(ep["other_kmh_delta"]) < 0.0)
            )
            is_cutin = bool(is_cutin_family and not is_cutin_v2)
            # new-family rows/meta carry the in-path hazard id (also on request via the protocol)
            log_inpath = bool(
                protocol.get("log_inpath_actor")
                or is_reveal or is_ped_obs or scenario == "MOTO_CUTIN"
            )
            ego_preroll_m = float(ep.get("ego_preroll_m") or 0.0) if is_ped else 0.0
            # Proving-ground (start_segments): shift ego back so the ped stays at the
            # planned world cross. Probe-spawn maps (PED smoke Town01/02/05): keep the
            # probed spawn (walking back left the lane on Town05) and rely on the
            # lengthened ped_cross_at_m already stored in the plan + fixed t_trigger.
            if start_segments:
                ego_start_offset_m = DEFAULT_EGO_START_OFFSET_M - ego_preroll_m
                seg = select_start_segment(start_segments, episode_idx)
                spawn = _spawn_from_start_segment(
                    world.get_map(), carla, seg, offset_m=ego_start_offset_m,
                )
            else:
                spawn = selected_spawns[episode_idx % len(selected_spawns)]
            # braking-lead variant (CCRb / MOTO with follow_gap_m + lead_brake or v2 lead_decel)
            is_ccrb = ep.get("follow_gap_m") is not None and (
                ep.get("lead_brake") is not None or ep.get("lead_decel_mps2") is not None
            )
            is_stationary_lead = (
                not is_ped and not is_cutin and not is_ccrb and lead_kmh == 0.0
                and not is_reveal and not is_cutin_v2
            )
            sched = sched_all.get(ep_name)
            overlap = float(ep["overlap"]) if ep.get("overlap") is not None else 1.0
            ego_width_ep = float(ep.get("ego_width_m", protocol.get("ego_width_m", 2.1)))

            if lead_bp_id not in lead_bp_cache:
                lead_bp_cache[lead_bp_id] = _require_blueprint(bp_lib, lead_bp_id)
            lead_bp = lead_bp_cache[lead_bp_id]

            if ep_name in done_rows:
                rows = done_rows[ep_name]
                if not no_images:
                    n_imgs = len(list((frames_dir / ep_name).glob("*.jpg")))
                    if n_imgs != len(rows):
                        raise RuntimeError(f"resume: {ep_name} has {n_imgs} images but {len(rows)} rows")
                if lead_bp_id not in vehicle_bbox and not is_ped:
                    # On large maps avoid spawning on the (possibly unloaded) segment start.
                    if large_map:
                        sps = world.get_map().get_spawn_points()
                        tmp_tf = sps[0] if sps else spawn
                    else:
                        tmp_tf = spawn
                    tmp = world.spawn_actor(lead_bp, tmp_tf)
                    vehicle_bbox[lead_bp_id] = _bbox_entry(tmp)
                    tmp.destroy()
                    world.tick()
                n_frames += len(rows)
                if ep_name in sidecar_meta:
                    meta = dict(sidecar_meta[ep_name])
                    meta["resumed_from_previous_run"] = True
                    meta["n_frames"] = len(rows)
                else:
                    # Legacy resume without sidecar: rebuild stub (collision_other_actor may be lost).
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
                if meta.get("collision") and meta.get("collision_other_actor") is None:
                    meta["collision_other_actor"] = "unknown"
                episode_meta.append(meta)
                resumed.append(ep_name)
                continue

            map_ = world.get_map()
            other_on_left = True
            cross_wp = None
            ped_right = None
            lead = None
            walker = None
            lat_off = 0.0
            stat = None  # REVEAL: stationary hazard car (``lead`` is the cut-out lead)
            parked = None  # PED_OBS: parked car hiding the walker
            extra_actors: list = []
            cutin_adj_lat_m = 0.0
            other_preroll_m = 0.0
            reveal_side_lat_m = 0.0
            parked_ext_x_m = None

            if is_reveal or is_cutin_v2:
                # needs a same-direction adjacent lane; choose before any actor is spawned
                spawn = _pick_spawn_with_adjacent_lane(map_, spawn, selected_spawns, episode_idx)

            if is_ped:
                ped_tf, cross_wp, ped_right = _ped_transform(
                    map_, spawn,
                    float(ep["ped_cross_at_m"]),
                    float(ep["ped_start_lateral_m"]),
                )
                if is_ped_obs:
                    parked_bp_id = str(ep["parked_blueprint"])
                    if parked_bp_id not in lead_bp_cache:
                        lead_bp_cache[parked_bp_id] = _require_blueprint(bp_lib, parked_bp_id)
                    parked_bp = lead_bp_cache[parked_bp_id]
                if large_map:
                    # hero + stream warm-up before target/walker and sensors
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.append(ego)
                    _stream_warmup_ego(world, ego, spawn, lm_warmup)
                    if is_ped_obs:
                        parked_ext = _probe_blueprint_extent(
                            world, carla, parked_bp, spawn, _extent_cache, parked_bp_id,
                            large_map=True,
                        )
                        parked_ext_x_m = float(parked_ext[0])
                        # same z-retry spawn helper as the walker (generic for any blueprint)
                        parked = _spawn_walker(world, carla, parked_bp, _ped_obs_parked_transform(
                            map_, spawn, float(ep["ped_cross_at_m"]),
                            float(ep["parked_center_lateral_m"]),
                            float(ep["parked_front_gap_m"]), parked_ext_x_m,
                        ))
                        actors.append(parked)
                        extra_actors.append(parked)
                    walker = _spawn_walker(world, carla, lead_bp, ped_tf)
                    actors.append(walker)
                else:
                    if is_ped_obs:
                        parked_ext = _probe_blueprint_extent(
                            world, carla, parked_bp, spawn, _extent_cache, parked_bp_id,
                        )
                        parked_ext_x_m = float(parked_ext[0])
                        try:
                            parked = _spawn_walker(world, carla, parked_bp, _ped_obs_parked_transform(
                                map_, spawn, float(ep["ped_cross_at_m"]),
                                float(ep["parked_center_lateral_m"]),
                                float(ep["parked_front_gap_m"]), parked_ext_x_m,
                            ))
                        except RuntimeError as exc:
                            # amendment 65: kerb obstacle at the planned parked pose -> episode invalid, not a crash of the run
                            # (nothing else spawned yet in this branch)
                            print(f"[skip] {ep_name}: parked car spawn failed: {exc}", flush=True)
                            meta = {"name": ep_name, "scenario": scenario, "n_frames": 0, "collision": False,
                                    "valid": False, "invalid_reason": f"parked_spawn_failed: {exc}"}
                            episode_meta.append(meta)
                            continue
                        actors.append(parked)
                        extra_actors.append(parked)
                    walker = _spawn_walker(world, carla, lead_bp, ped_tf)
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
                if large_map:
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.append(ego)
                    _stream_warmup_ego(world, ego, spawn, lm_warmup)
                    lead = world.spawn_actor(lead_bp, other_tf)
                    actors.append(lead)
                else:
                    lead = world.spawn_actor(lead_bp, other_tf)
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.extend([lead, ego])
                if lead_bp_id not in vehicle_bbox:
                    vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                hazard = lead
            elif is_v2:
                # measure extents via elevated try_spawn + cache (sync-safe; no same-transform re-spawn)
                if large_map:
                    # hero + stream warm-up BEFORE extent probes / target (unloaded tiles ghost probes)
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.append(ego)
                    _stream_warmup_ego(world, ego, spawn, lm_warmup)
                    ego_ext = _actor_extent(ego)
                    _extent_cache[ego_bp_id] = ego_ext
                    lead_ext = _probe_blueprint_extent(
                        world, carla, lead_bp, spawn, _extent_cache, lead_bp_id,
                        large_map=True,
                    )
                else:
                    ego_ext = _probe_blueprint_extent(
                        world, carla, ego_bp, spawn, _extent_cache, ego_bp_id,
                    )
                    lead_ext = _probe_blueprint_extent(
                        world, carla, lead_bp, spawn, _extent_cache, lead_bp_id,
                    )
                ego_ext_x = float(ego_ext[0])
                ego_width_meas = 2.0 * float(ego_ext[1])
                lead_ext_x = float(lead_ext[0])
                width_for_overlap = float(ep.get("ego_width_m", ego_width_meas))
                lat_off = overlap_lateral_offset_m(overlap, width_for_overlap)
                if is_reveal:
                    # ``lead_bp`` / ``lead_ext`` = stationary hazard; the cut-out lead has its own bp.
                    cut_bp_id = str(ep["cutout_blueprint"])
                    if cut_bp_id not in lead_bp_cache:
                        lead_bp_cache[cut_bp_id] = _require_blueprint(bp_lib, cut_bp_id)
                    cut_bp = lead_bp_cache[cut_bp_id]
                    cut_ext = _probe_blueprint_extent(
                        world, carla, cut_bp, spawn, _extent_cache, cut_bp_id,
                        large_map=large_map,
                    )
                    wp_e = map_.get_waypoint(spawn.location, project_to_road=True)
                    adj_wp, other_on_left = _adjacent_lane_wp(wp_e)
                    adj_loc = adj_wp.transform.location
                    reveal_side_lat_m = _signed_lateral_from_lane(
                        map_, (adj_loc.x, adj_loc.y, adj_loc.z), wp_e,
                    )
                    lead_tf = _lead_transform_gap_overlap(
                        map_, spawn, float(ep["lead_gap_m"]), 0.0, ego_ext_x, float(cut_ext[0]),
                    )
                    stat_tf = _lead_transform_gap_overlap(
                        map_, spawn, float(ep["stationary_gap_m"]), 0.0, ego_ext_x, lead_ext_x,
                    )
                    if large_map:
                        lead = world.spawn_actor(cut_bp, lead_tf)
                        stat = world.spawn_actor(lead_bp, stat_tf)
                        actors.extend([lead, stat])
                    else:
                        lead = world.spawn_actor(cut_bp, lead_tf)
                        stat = world.spawn_actor(lead_bp, stat_tf)
                        ego = world.spawn_actor(ego_bp, spawn)
                        actors.extend([lead, stat, ego])
                    if cut_bp_id not in vehicle_bbox:
                        vehicle_bbox[cut_bp_id] = _bbox_entry(lead)
                    if lead_bp_id not in vehicle_bbox:
                        vehicle_bbox[lead_bp_id] = _bbox_entry(stat)
                    extra_actors.append(lead)
                    hazard = stat
                elif is_cutin_v2:
                    # slower (or MOTO) other vehicle, adjacent lane, ``other_ahead_m`` ahead (centre
                    # to centre, as the legacy cut-in) plus a pre-roll so the trigger comes late.
                    g0 = float(ep["other_ahead_m"]) - ego_ext_x - lead_ext_x
                    other_preroll_m = cutin_preroll_m(
                        g0, float(ep["cut_gap_m"]), float(ep["other_kmh_delta"]),
                        float(protocol.get("warmup_s", 2.0)) + 1.0 + 0.1,
                    )
                    other_tf, other_on_left = _adjacent_transform(
                        map_, spawn, float(ep["other_ahead_m"]) + other_preroll_m,
                    )
                    if large_map:
                        lead = world.spawn_actor(lead_bp, other_tf)
                        actors.append(lead)
                    else:
                        lead = world.spawn_actor(lead_bp, other_tf)
                        ego = world.spawn_actor(ego_bp, spawn)
                        actors.extend([lead, ego])
                    if lead_bp_id not in vehicle_bbox:
                        vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                    hazard = lead
                else:
                    bumper = float(ep["follow_gap_m"] if is_ccrb else ep["initial_gap_m"])
                    lead_tf = _lead_transform_gap_overlap(
                        map_, spawn, bumper, lat_off, ego_ext_x, lead_ext_x,
                    )
                    if large_map:
                        lead = world.spawn_actor(lead_bp, lead_tf)
                        actors.append(lead)
                    else:
                        lead = world.spawn_actor(lead_bp, lead_tf)
                        ego = world.spawn_actor(ego_bp, spawn)
                        actors.extend([lead, ego])
                    if lead_bp_id not in vehicle_bbox:
                        vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                    hazard = lead
                ego_width_ep = width_for_overlap
            else:
                if is_ccrb:
                    spawn_gap = float(ep["follow_gap_m"]) + 10.0
                else:
                    spawn_gap = float(ep["initial_gap_m"])
                lead_tf = _lead_transform_ahead(map_, spawn, spawn_gap)
                if large_map:
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.append(ego)
                    _stream_warmup_ego(world, ego, spawn, lm_warmup)
                    lead = world.spawn_actor(lead_bp, lead_tf)
                    actors.append(lead)
                else:
                    lead = world.spawn_actor(lead_bp, lead_tf)
                    ego = world.spawn_actor(ego_bp, spawn)
                    actors.extend([lead, ego])
                if lead_bp_id not in vehicle_bbox:
                    vehicle_bbox[lead_bp_id] = _bbox_entry(lead)
                hazard = lead

            if ego_bp_id not in vehicle_bbox:
                vehicle_bbox[ego_bp_id] = _bbox_entry(ego)
            # Planned ego start pose (spawn transform); checked vs first recorded frame.
            ego_spawn_xyz = [
                float(spawn.location.x),
                float(spawn.location.y),
                float(spawn.location.z),
            ]

            world.set_weather(_weather_by_name(carla, weather["name"]))

            if is_v2 and not is_cutin:
                # controlled motion: autopilot OFF; PI + pure-pursuit (set below each tick)
                if is_ped:
                    walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
                elif is_stationary_lead:
                    lead.set_autopilot(False)
                    lead.apply_control(carla.VehicleControl(hand_brake=True))
                else:
                    lead.set_autopilot(False)
                if stat is not None:
                    stat.set_autopilot(False)
                    stat.apply_control(carla.VehicleControl(hand_brake=True))
                ego.set_autopilot(False)
            else:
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

            warmup_s = float(protocol.get("warmup_s", 2.0)) if (is_v2 and not is_cutin) else 0.0
            shadow_s = float(SHADOW_HANDOVER_S) if (is_v2 and not is_cutin) else 0.0
            handover_t = warmup_s + shadow_s
            warmup_active = False
            ego_shadow_started = False
            lead_shadow_started = False
            ego_pi_live = False
            lead_pi_live = False
            ego_shadow_thr, ego_shadow_brk = 0.0, 0.0
            lead_shadow_thr, lead_shadow_brk = 0.0, 0.0
            ego_cv_scale = 1.0
            lead_cv_scale = 1.0
            ego_cv_frozen = False
            lead_cv_frozen = False
            ego_meas_ema = None
            lead_meas_ema = None
            ego_route: list = []
            lead_route: list = []
            lead_width_ep = 2.0 * float(_actor_extent(lead)[1]) if lead is not None else ego_width_ep
            # GT hazard actor: the lead, except REVEAL where it is the stationary car
            # (the cut-out ``lead`` is then logged separately as lead2_*).
            gt_actor = stat if stat is not None else lead
            lead2_width_ep = lead_width_ep
            if stat is not None:
                lead_width_ep = 2.0 * float(_actor_extent(stat)[1])
            static_actors = [a for a in (stat, parked) if a is not None]
            planned_ped_tf = None
            ego_wb_m, ego_max_steer = 2.8, math.radians(70.0)
            lead_wb_m, lead_max_steer = 2.8, math.radians(70.0)
            if is_v2 and not is_cutin:
                ego_wb_m, ego_max_steer = _vehicle_wheelbase_max_steer(ego)
                if lead is not None and not is_ped:
                    lead_wb_m, lead_max_steer = _vehicle_wheelbase_max_steer(lead)

            # --- v2 settle (not recorded; before t=0 / before sensors): hand_brake + |vz|<0.05 ---
            stationary_x_meas_m = None
            parked_lateral_meas_m = None
            parked_front_to_walker_m = None
            if is_v2 and not is_cutin:
                settle_actors = [ego]
                if lead is not None:
                    settle_actors.append(lead)
                settle_actors.extend(static_actors)
                for a in settle_actors:
                    a.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=True))
                if is_ped and walker is not None:
                    # Physics-off + re-pin: sidewalk embed/navmesh snap was jumping ±10 m laterally.
                    planned_ped_tf = ped_tf
                    try:
                        walker.set_simulate_physics(False)
                    except Exception:
                        pass
                    walker.set_transform(planned_ped_tf)
                    walker.apply_control(
                        carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0)
                    )
                settle_ticks = 0
                while True:
                    if is_ped and walker is not None and planned_ped_tf is not None:
                        walker.set_transform(planned_ped_tf)
                    world.tick()
                    settle_ticks += 1
                    max_vz = max(abs(float(a.get_velocity().z)) for a in settle_actors)
                    if settle_ticks >= 10 and max_vz < 0.05:
                        break
                    if settle_ticks >= 200:
                        break
                # Fixed routes from post-settle poses (never re-query get_waypoint for steering).
                ego_route = _build_lane_route(map_, ego.get_location())
                if ego_route:
                    _snap_actor_to_route(carla, ego, ego_route, 0.0)
                    world.tick()
                    # Rebuild after snap so the route matches the corrected pose.
                    ego_route = _build_lane_route(map_, ego.get_location())
                if lead is not None:
                    # One-shot bumper-gap correction for CCRb headway (and REVEAL lead gap).
                    if ep.get("follow_gap_m") is not None or is_reveal:
                        tgt_gap = float(
                            ep["follow_gap_m"] if ep.get("follow_gap_m") is not None
                            else ep["lead_gap_m"]
                        )
                        cur = bumper_gap_m(
                            _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                            _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                        )
                        if cur is not None and abs(float(cur) - tgt_gap) > 0.05:
                            err = float(cur) - tgt_gap
                            fwd = ego.get_transform().get_forward_vector()
                            loc = lead.get_location()
                            lead.set_transform(carla.Transform(
                                carla.Location(
                                    x=loc.x - float(fwd.x) * err,
                                    y=loc.y - float(fwd.y) * err,
                                    z=loc.z,
                                ),
                                lead.get_transform().rotation,
                            ))
                            world.tick()
                    if is_reveal or is_cutin_v2:
                        # Lateral manoeuvres are expressed as a lane offset on the EGO lane route.
                        lead_route = ego_route
                        if is_cutin_v2:
                            cutin_adj_lat_m = _signed_lateral_from_route(
                                ego_route, _actor_xyz(lead),
                            )
                            lat_off = cutin_adj_lat_m
                    else:
                        lead_route = _build_lane_route(map_, lead.get_location())
                    if lead_route:
                        _snap_actor_to_route(carla, lead, lead_route, lat_off)
                        world.tick()
                        if not (is_reveal or is_cutin_v2):
                            lead_route = _build_lane_route(map_, lead.get_location())
                if stat is not None:
                    _shift_to_bumper_gap(carla, world, ego, stat, float(ep["stationary_gap_m"]))
                    _se = ego.get_transform().get_forward_vector()
                    _eo = _actor_xyz(ego)
                    _so = _actor_xyz(stat)
                    stationary_x_meas_m = float(
                        (_so[0] - _eo[0]) * float(_se.x) + (_so[1] - _eo[1]) * float(_se.y)
                    )
                if is_ped and walker is not None and planned_ped_tf is not None:
                    # Drop onto ground at planned xy; keep physics off until walk starts.
                    pin = carla.Transform(
                        carla.Location(
                            x=float(planned_ped_tf.location.x),
                            y=float(planned_ped_tf.location.y),
                            z=float(cross_wp.transform.location.z) + 0.05,
                        ),
                        planned_ped_tf.rotation,
                    )
                    walker.set_transform(pin)
                    planned_ped_tf = pin
                    world.tick()
                if parked is not None and walker is not None:
                    # PED_OBS layout check (logged): parked centre lateral + front-to-walker gap.
                    _pk = _actor_xyz(parked)
                    _wk = _actor_xyz(walker)
                    parked_lateral_meas_m = float(_signed_lateral_from_route(ego_route, _pk))
                    _pf = ego.get_transform().get_forward_vector()
                    parked_front_to_walker_m = float(
                        (_wk[0] - _pk[0]) * float(_pf.x) + (_wk[1] - _pk[1]) * float(_pf.y)
                        - float(parked_ext_x_m)
                    )

            # Pose after settle / before first moving tick (for start_pose check).
            _tf0 = ego.get_transform()
            start_pose_actual = [
                float(_tf0.location.x),
                float(_tf0.location.y),
                float(_tf0.location.z),
            ]

            rgb = None
            if not no_images:
                rgb = _attach_rgb(world, carla, ego, protocol)
                actors.append(rgb)
            collision = _attach_collision(world, carla, ego)
            actors.append(collision)

            rows: list[dict] = []
            saved = 0
            min_gap = float("inf")
            collided = False
            cruise_s = float(ep["cruise_s"]) if is_ccrb else None
            brake_lights = bool(protocol.get("brake_lights", False))   # amendment 69d: lead brake light follows its braking
            light_on = None
            braking = False
            brake_onset_s = None
            lead_speed_at_onset = None
            lead_speed_after = None
            lead_decel_elapsed = None
            gap_at_brake_onset_m = None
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
            ped_stopped = False
            ped_physics_on = False
            ped_trigger_s = float(ep["t_trigger_s"]) if is_ped and is_v2 and ep.get("t_trigger_s") is not None else None
            ped_trigger_wall_s = None
            ped_impact_lateral_at_cross_m = None
            ped_start_lateral_meas_m = None
            first_bbox_contact_s = None
            first_sensor_contact_s = None
            cutin_forced = False
            cutin_braking = False
            cutin_done_s = None
            cutin_gap_at_trigger_m = None
            t_reveal_measured_s = None
            reveal_lc_start_s = float(ep["lc_start_s"]) if is_reveal else None
            reveal_lc_dur_s = float(ep["lc_duration_s"]) if is_reveal else None
            cutin_lc_dur_s = 2.0
            trigger_dist = float(ep["trigger_dist_m"]) if is_ped else None
            ped_speed_mps = float(ep["ped_speed_kmh"]) / 3.6 if is_ped else None
            near_side_right = bool(ep.get("ped_near_side_right", True))
            lane_width_m = float(protocol.get("lane_width_m", 3.5))
            # stop once 1.5 m beyond the far side of the ego lane
            far_side_limit = (
                -(0.5 * lane_width_m + 1.5) if near_side_right else (0.5 * lane_width_m + 1.5)
            )

            ego_pi_i = 0.0
            lead_pi_i = 0.0
            lead_decel_cmd = float(ep["lead_decel_mps2"]) if ep.get("lead_decel_mps2") is not None else None
            ped_travelled_m = 0.0
            ped_start_lat_ep = float(ep["ped_start_lateral_m"]) if is_ped else None
            # Discrete-dt early start. Evidence (smoke v21f/v21g, ped_cross=90):
            #   30 km/h needs ~0.35 s (else CPNA ~+0.37 m); 50 km/h overshoots with 0.35 s
            #   (CPNA ~-0.34 m) and is fine with 0. Short-cross preroll path already had
            #   early_s=0; keep that when ego_preroll_m > 0.
            if is_ped and is_v2 and float(ep.get("ego_preroll_m") or 0.0) <= 1e-12:
                # After ego speed-bias fix, 20 km/h needs ~1.0 s early; 30 keeps 0.35;
                # 40 needs ~0.20 (cv21b: early=0 -> CPNA err +0.30..0.38 > 0.3 tol, 10/12 fail);
                # 50+ stays 0 (0.35 overshoots CPNA).
                if float(ego_kmh) + 1e-9 < 25.0:
                    ped_trigger_early_s = 1.00
                elif float(ego_kmh) + 1e-9 < 35.0:
                    ped_trigger_early_s = float(PED_TRIGGER_EARLY_S)
                elif float(ego_kmh) + 1e-9 < 45.0:
                    ped_trigger_early_s = 0.20
                else:
                    ped_trigger_early_s = 0.0
            else:
                ped_trigger_early_s = 0.0

            for tick in range(n_ticks):
                t_s = tick * dt
                in_warmup = bool(is_v2 and not is_cutin and t_s + 1e-9 < warmup_s)

                if is_ccrb and not braking and t_s + 1e-9 >= cruise_s:
                    braking = True
                    brake_onset_s = t_s
                    lead_speed_at_onset = (
                        _horizontal_speed(lead) if is_v2 else _velocity_norm(lead)
                    )
                    if not is_v2:
                        lead.set_autopilot(False)
                        tm.ignore_vehicles_percentage(ego, 100)
                    gap_at_brake_onset_m = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                    )

                if is_ped and not ped_walking and cross_wp is not None:
                    if is_v2 and ped_trigger_s is not None:
                        if t_s + 1e-9 >= float(ped_trigger_s) - ped_trigger_early_s:
                            ped_walking = True
                            ped_trigger_wall_s = t_s
                    else:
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
                        if cutin_trigger_met(
                            gap, float(ep["cut_gap_m"]), float(ep["other_kmh_delta"]),
                        ):
                            lead.set_autopilot(False)
                            cutin_forced = True
                            cutin_done_s = t_s
                    elif not cutin_braking:
                        if _dist_to_ego_lane_centre(map_, ego, lead) <= 0.8:
                            cutin_braking = True

                if is_cutin_v2 and lead is not None:
                    # Controlled cut-in: lane-offset profile on the ego route, trigger on the
                    # longitudinal bumper gap (slower other vehicle: closes to cut_gap_m).
                    if not cutin_forced:
                        gap = bumper_gap_m(
                            _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                            _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                        )
                        if cutin_trigger_met(
                            gap, float(ep["cut_gap_m"]), float(ep["other_kmh_delta"]),
                        ):
                            cutin_forced = True
                            cutin_done_s = t_s
                            cutin_gap_at_trigger_m = float(gap)
                    elif not cutin_braking and ego_route:
                        if abs(_signed_lateral_from_route(ego_route, _actor_xyz(lead))) <= 0.8:
                            cutin_braking = True
                    if cutin_forced:
                        lat_off = float(cutin_adj_lat_m) * (
                            1.0 - lane_change_fraction(t_s - float(cutin_done_s), cutin_lc_dur_s)
                        )
                    else:
                        lat_off = float(cutin_adj_lat_m)

                if is_reveal and lead is not None:
                    # cut-out: the lead leaves the ego lane (half-cosine offset over lc_duration_s)
                    lat_off = float(reveal_side_lat_m) * lane_change_fraction(
                        t_s - float(reveal_lc_start_s), float(reveal_lc_dur_s),
                    )

                # parked / stationary cars stay put (hand brake) every tick
                for _static in static_actors:
                    _static.apply_control(carla.VehicleControl(hand_brake=True))

                # hazard controls (before world tick)
                if is_ped:
                    if ped_stopped:
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
                    elif ped_walking:
                        left = carla.Vector3D(-float(ped_right.x), -float(ped_right.y), 0.0)
                        ln = math.sqrt(left.x * left.x + left.y * left.y) or 1.0
                        left = carla.Vector3D(left.x / ln, left.y / ln, 0.0)
                        if is_v2 and cross_wp is not None and ped_right is not None:
                            # Physics ON from trigger so the ego collision sensor fires.
                            # WalkerControl alone ramps too slowly for CPNA; keep constant-speed
                            # set_transform path for timing, with WalkerControl at ped_speed.
                            if not ped_physics_on:
                                try:
                                    walker.set_simulate_physics(True)
                                except Exception:
                                    pass
                                ped_physics_on = True
                            ped_travelled_m += float(ped_speed_mps) * float(dt)
                            lat = (
                                float(ped_start_lat_ep) - ped_travelled_m
                                if near_side_right
                                else float(ped_start_lat_ep) + ped_travelled_m
                            )
                            base = cross_wp.transform
                            pin = carla.Transform(
                                carla.Location(
                                    x=float(base.location.x) + float(ped_right.x) * lat,
                                    y=float(base.location.y) + float(ped_right.y) * lat,
                                    z=float(base.location.z) + 0.05,
                                ),
                                planned_ped_tf.rotation if planned_ped_tf is not None else base.rotation,
                            )
                            walker.set_transform(pin)
                        walker.apply_control(
                            carla.WalkerControl(direction=left, speed=float(ped_speed_mps))
                        )
                    else:
                        if is_v2 and planned_ped_tf is not None and not ped_walking:
                            # Hold planned pose until trigger (prevents late navmesh snaps).
                            walker.set_transform(planned_ped_tf)
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
                elif is_stationary_lead:
                    lead.apply_control(carla.VehicleControl(hand_brake=True))
                elif is_cutin_v2 and cutin_braking:
                    # other vehicle brakes (other_brake) after it is in the ego lane; CV must be
                    # off or VehicleControl(brake=) cannot decelerate (same as ego pass-2 / CCRb).
                    _disable_cv(lead, carla)
                    warmup_active = False
                    lead_cv_frozen = True
                    steer = _route_stanley_steer(
                        lead_route or ego_route, lead, lat_off,
                        wheelbase_m=lead_wb_m, max_steer_rad=lead_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    lead.apply_control(
                        carla.VehicleControl(
                            throttle=0.0, brake=float(ep["other_brake"]), steer=steer,
                        )
                    )
                elif is_v2 and is_ccrb and braking and lead_decel_cmd is not None:
                    # CV must be off or kinematic set_target cannot decelerate the lead.
                    try:
                        lead.disable_constant_velocity()
                    except Exception:
                        pass
                    warmup_active = False
                    lead_cv_frozen = True  # do not re-arm CV while braking
                    # TARGET-only kinematic decel profile via set_target_velocity
                    elapsed = t_s - float(brake_onset_s)
                    v_cmd = kinematic_decel_speed_mps(lead_kmh / 3.6, lead_decel_cmd, elapsed)
                    _set_forward_velocity(carla, lead, v_cmd)
                    steer = _route_stanley_steer(
                        lead_route or ego_route, lead, lat_off,
                        wheelbase_m=lead_wb_m, max_steer_rad=lead_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    lead.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer))
                elif is_v2 and lead is not None and not is_cutin and in_warmup:
                    # Warmup: set_target only (no CV); post-tick EMA calibrates first CV arm.
                    v_tgt = lead_kmh / 3.6
                    if float(v_tgt) > 1e-6:
                        _set_forward_velocity(carla, lead, float(v_tgt))
                    lead_cv_scale = 1.0
                    warmup_active = False
                    steer = _route_stanley_steer(
                        lead_route or ego_route, lead, lat_off,
                        wheelbase_m=lead_wb_m, max_steer_rad=lead_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    lead.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer, hand_brake=False))
                elif is_v2 and lead is not None and not is_cutin and t_s + 1e-9 < handover_t:
                    # Shadow: set_target only; first CV arm at cruise from post-tick EMA.
                    steer = _route_stanley_steer(
                        lead_route or ego_route, lead, lat_off,
                        wheelbase_m=lead_wb_m, max_steer_rad=lead_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    v_tgt = lead_kmh / 3.6
                    if float(v_tgt) > 1e-6:
                        _set_forward_velocity(carla, lead, float(v_tgt))
                    lead_cv_scale = 1.0
                    warmup_active = False
                    lead_shadow_started = True
                    lead_pi_i = _preload_pi_integral(
                        v_tgt, _route_kappa_near_actor(lead_route or ego_route, lead), pi_ki,
                    )
                    lead_shadow_thr, lead_shadow_brk, lead_pi_i = pi_speed_control(
                        v_tgt, v_tgt, lead_pi_i, dt, pi_kp, pi_ki,
                    )
                    lead.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer, hand_brake=False)
                    )
                elif is_v2 and lead is not None and not is_cutin:
                    # Post-shadow cruise: freeze CV scale (same as ego).
                    steer = _route_stanley_steer(
                        lead_route or ego_route, lead, lat_off,
                        wheelbase_m=lead_wb_m, max_steer_rad=lead_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    v_tgt = lead_kmh / 3.6
                    v_meas = _horizontal_speed(lead)
                    if float(v_tgt) <= 1e-6:
                        lead.apply_control(carla.VehicleControl(hand_brake=True))
                    elif not lead_cv_frozen:
                        ref = float(lead_meas_ema) if lead_meas_ema is not None else float(v_meas)
                        if ref > 0.5:
                            lead_cv_scale = max(0.80, min(1.50, float(v_tgt) / ref))
                        else:
                            lead_cv_scale = 1.0
                        _disable_cv(lead, carla)
                        _enable_cv_local(carla, lead, float(v_tgt), float(lead_cv_scale))
                        _set_forward_velocity(carla, lead, float(v_tgt) * float(lead_cv_scale))
                        lead_cv_frozen = True
                    else:
                        lead_cv_scale = _hold_speed_mps(
                            carla, lead, v_tgt, v_meas, lead_cv_scale, adapt=False,
                        )
                    warmup_active = False
                    lead_pi_live = True
                    lead_shadow_started = True
                    lead_pi_i = _preload_pi_integral(
                        v_tgt,
                        _route_kappa_near_actor(lead_route or ego_route, lead),
                        pi_ki,
                    )
                    _thr, _brk, lead_pi_i = pi_speed_control(
                        v_meas, v_tgt, lead_pi_i, dt, pi_kp, pi_ki,
                    )
                    lead.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer, hand_brake=False)
                    )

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

                # pass-2 ego brake schedule (optional ramp_s)
                if sched is not None and t_s + 1e-9 >= float(sched["t_brake_s"]):
                    # CV / set_target must be off or VehicleControl(brake=) cannot decelerate
                    # (same root cause as lead CCRb kinematic decel). Do NOT gate on warmup_active:
                    # after cruise, ego_cv is typically armed and would hold speed (~0 decel).
                    _disable_cv(ego, carla)
                    warmup_active = False
                    ego_cv_frozen = True
                    if not ego_braking:
                        ego.set_autopilot(False)
                        ego_braking = True
                        ego_brake_onset_s = t_s
                        ego_speed_at_brake = (
                            _horizontal_speed(ego) if is_v2 else _velocity_norm(ego)
                        )
                    brake_cmd = brake_ramp_value(
                        float(sched["brake"]), t_s, float(sched["t_brake_s"]),
                        float(sched.get("ramp_s", 0.0)),
                    )
                    if is_v2 and not is_cutin:
                        steer_ego = _route_stanley_steer(
                            ego_route, ego, 0.0,
                            wheelbase_m=ego_wb_m, max_steer_rad=ego_max_steer,
                            k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                        )
                    elif is_v2:
                        steer_ego = _lane_pure_pursuit_steer(map_, ego, 0.0)
                    else:
                        steer_ego = 0.0
                    ego.apply_control(
                        carla.VehicleControl(
                            throttle=0.0, brake=brake_cmd, steer=steer_ego,
                        )
                    )
                elif is_v2 and not is_cutin and in_warmup:
                    # Warmup: set_target-only until post-tick EMA is ready, then first-arm CV
                    # early (t>=1.0) so the warm-up->PI hand-over window sees no speed step.
                    v_tgt = ego_kmh / 3.6
                    v_meas = _horizontal_speed(ego)
                    if sched is not None and PASS2_PI_PREBRAKE:
                        # Pass-2: no CV during warmup either.
                        _disable_cv(ego, carla)
                        _set_forward_velocity(carla, ego, float(v_tgt))
                        ego_cv_frozen = True
                        warmup_active = False
                        steer_ego = _route_stanley_steer(
                            ego_route, ego, 0.0,
                            wheelbase_m=ego_wb_m, max_steer_rad=ego_max_steer,
                            k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                        )
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego, hand_brake=False)
                        )
                    else:
                        if (not ego_cv_frozen) and ego_meas_ema is not None and t_s + 1e-9 >= 1.5:
                            ref = float(ego_meas_ema)
                            if ref > 0.5:
                                ego_cv_scale = max(0.80, min(1.50, float(v_tgt) / ref))
                            else:
                                ego_cv_scale = 1.0
                            _disable_cv(ego, carla)
                            _enable_cv_local(carla, ego, float(v_tgt), float(ego_cv_scale))
                            _set_forward_velocity(carla, ego, float(v_tgt) * float(ego_cv_scale))
                            ego_cv_frozen = True
                        elif ego_cv_frozen:
                            ego_cv_scale = _hold_speed_mps(
                                carla, ego, v_tgt, v_meas, ego_cv_scale, adapt=False,
                            )
                        else:
                            _set_forward_velocity(carla, ego, float(v_tgt))
                            ego_cv_scale = 1.0
                        warmup_active = False
                        steer_ego = _route_stanley_steer(
                            ego_route, ego, 0.0,
                            wheelbase_m=ego_wb_m, max_steer_rad=ego_max_steer,
                            k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                        )
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego, hand_brake=False)
                        )
                elif is_v2 and not is_cutin and t_s + 1e-9 < handover_t:
                    # Shadow: CV already first-armed in warmup; keep frozen hold.
                    steer_ego = _route_stanley_steer(
                        ego_route, ego, 0.0,
                        wheelbase_m=ego_wb_m, max_steer_rad=ego_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    v_tgt = ego_kmh / 3.6
                    v_meas = _horizontal_speed(ego)
                    if sched is not None and PASS2_PI_PREBRAKE:
                        _disable_cv(ego, carla)
                        _set_forward_velocity(carla, ego, float(v_tgt))
                        ego_cv_frozen = True
                        warmup_active = False
                        ego_shadow_started = True
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego, hand_brake=False)
                        )
                    elif not ego_cv_frozen:
                        ref = float(ego_meas_ema) if ego_meas_ema is not None else float(v_meas)
                        if ref > 0.5:
                            ego_cv_scale = max(0.80, min(1.50, float(v_tgt) / ref))
                        else:
                            ego_cv_scale = 1.0
                        _disable_cv(ego, carla)
                        _enable_cv_local(carla, ego, float(v_tgt), float(ego_cv_scale))
                        _set_forward_velocity(carla, ego, float(v_tgt) * float(ego_cv_scale))
                        ego_cv_frozen = True
                        warmup_active = False
                        ego_shadow_started = True
                        ego_pi_i = _preload_pi_integral(
                            v_tgt, _route_kappa_near_actor(ego_route, ego), pi_ki,
                        )
                        ego_shadow_thr, ego_shadow_brk, ego_pi_i = pi_speed_control(
                            v_tgt, v_tgt, ego_pi_i, dt, pi_kp, pi_ki,
                        )
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego, hand_brake=False)
                        )
                    else:
                        ego_cv_scale = _hold_speed_mps(
                            carla, ego, v_tgt, v_meas, ego_cv_scale, adapt=False,
                        )
                        warmup_active = False
                        ego_shadow_started = True
                        ego_pi_i = _preload_pi_integral(
                            v_tgt, _route_kappa_near_actor(ego_route, ego), pi_ki,
                        )
                        ego_shadow_thr, ego_shadow_brk, ego_pi_i = pi_speed_control(
                            v_tgt, v_tgt, ego_pi_i, dt, pi_kp, pi_ki,
                        )
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego, hand_brake=False)
                        )
                elif is_v2 and not is_cutin:
                    # Post-shadow cruise: freeze CV scale (open-loop hold).
                    # Continuous adaptation + set_target caused period-2 oscillation
                    # aliased by record_every_ticks=2 into a false ~-0.7 km/h bias.
                    # Pass-2 (sched set): NEVER arm ego CV — it latches on some builds and
                    # VehicleControl(brake=) then yields ~0 decel (ep050/ep100 class failures).
                    steer_ego = _route_stanley_steer(
                        ego_route, ego, 0.0,
                        wheelbase_m=ego_wb_m, max_steer_rad=ego_max_steer,
                        k=lat_k, eps=lat_eps, limit=lat_limit, ff_scale=lat_ff_scale,
                    )
                    v_tgt = ego_kmh / 3.6
                    v_meas = _horizontal_speed(ego)
                    if sched is not None and PASS2_PI_PREBRAKE:
                        _disable_cv(ego, carla)
                        ego_cv_frozen = True
                        if not ego_pi_live:
                            ego_pi_i = _preload_pi_integral(
                                v_tgt, _route_kappa_near_actor(ego_route, ego), pi_ki,
                            )
                        thr, brk, ego_pi_i = pi_speed_control(
                            v_meas, v_tgt, ego_pi_i, dt, pi_kp, pi_ki,
                        )
                        warmup_active = False
                        ego_pi_live = True
                        ego_shadow_started = True
                        ego.apply_control(
                            carla.VehicleControl(throttle=float(thr), brake=float(brk), steer=steer_ego)
                        )
                    else:
                        if not ego_cv_frozen:
                            ref = float(ego_meas_ema) if ego_meas_ema is not None else float(v_meas)
                            if ref > 0.5:
                                ego_cv_scale = max(0.80, min(1.50, float(v_tgt) / ref))
                            else:
                                ego_cv_scale = 1.0
                            _disable_cv(ego, carla)
                            _enable_cv_local(carla, ego, float(v_tgt), float(ego_cv_scale))
                            _set_forward_velocity(carla, ego, float(v_tgt) * float(ego_cv_scale))
                            ego_cv_frozen = True
                        else:
                            ego_cv_scale = _hold_speed_mps(
                                carla, ego, v_tgt, v_meas, ego_cv_scale, adapt=False,
                            )
                        warmup_active = False
                        ego_pi_live = True
                        ego_shadow_started = True
                        ego_pi_i = _preload_pi_integral(
                            v_tgt, _route_kappa_near_actor(ego_route, ego), pi_ki,
                        )
                        _thr, _brk, ego_pi_i = pi_speed_control(
                            v_meas, v_tgt, ego_pi_i, dt, pi_kp, pi_ki,
                        )
                        ego.apply_control(
                            carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer_ego)
                        )

                if brake_lights and lead is not None:
                    want_on = bool(braking or cutin_braking)
                    if want_on != light_on:
                        lead.set_light_state(carla.VehicleLightState(
                            int(carla.VehicleLightState.Brake) | int(carla.VehicleLightState.Position)
                            if want_on else int(carla.VehicleLightState.Position)))
                        light_on = want_on

                frame_id = world.tick()
                ego_speed_end = _horizontal_speed(ego) if (is_v2 and not is_cutin) else _velocity_norm(ego)
                # Post-tick EMA after ramp (t>=0.5); same timing as frames.jsonl.
                if (
                    is_v2 and not is_cutin and not ego_cv_frozen
                    and t_s + 1e-9 >= 0.5
                    and (tick % record_every) == 0
                    and float(ego_speed_end) > 0.5
                ):
                    ego_meas_ema = (
                        float(ego_speed_end) if ego_meas_ema is None
                        else (0.85 * float(ego_meas_ema) + 0.15 * float(ego_speed_end))
                    )
                if (
                    is_v2 and not is_cutin and lead is not None and not is_stationary_lead
                    and not lead_cv_frozen
                    and (tick % record_every) == 0
                ):
                    _ls = _horizontal_speed(lead)
                    if float(_ls) > 0.5:
                        lead_meas_ema = (
                            float(_ls) if lead_meas_ema is None
                            else (0.85 * float(lead_meas_ema) + 0.15 * float(_ls))
                        )

                lead_lateral_offset_m = None
                ego_lateral_m = None
                ped_bbox_contact = False
                if is_ped:
                    w_xyz = _actor_xyz(walker)
                    gt_gap = _longitudinal_gap_to_point(ego, w_xyz)
                    lead_speed = _velocity_along_yaw(walker, _actor_yaw(ego))
                    if is_v2 and ego_route:
                        ego_lateral_m = _signed_lateral_from_route(ego_route, _actor_xyz(ego))
                        ped_lateral_m = _signed_lateral_from_route(ego_route, w_xyz)
                    else:
                        ego_wp = map_.get_waypoint(ego.get_location(), project_to_road=True)
                        ped_lateral_m = _signed_lateral_from_lane(map_, w_xyz, ego_wp)
                    if is_v2 and ped_start_lateral_meas_m is None and ped_lateral_m is not None and not ped_walking:
                        ped_start_lateral_meas_m = float(ped_lateral_m)
                    if is_v2:
                        ped_bbox_contact = bool(actors_bbox_overlap_xy(ego, walker))
                        if ped_bbox_contact and first_bbox_contact_s is None:
                            first_bbox_contact_s = float(t_s)
                    if is_v2 and ped_impact_lateral_at_cross_m is None:
                        # raw lon to front bumper: gt_gap is None when behind (<0), else the value
                        ego_xyz = _actor_xyz(ego)
                        yaw = math.radians(_actor_yaw(ego))
                        fx, fy = math.cos(yaw), math.sin(yaw)
                        extent_x = float(_actor_extent(ego)[0])
                        lon_to_bumper = (
                            (float(w_xyz[0]) - ego_xyz[0]) * fx
                            + (float(w_xyz[1]) - ego_xyz[1]) * fy
                            - extent_x
                        )
                        if lon_to_bumper <= 0.0:
                            ped_impact_lateral_at_cross_m = ped_lateral_m
                    if is_v2 and ped_walking and not ped_stopped:
                        # stop 1.5 m beyond the far side of the ego lane (approx via ego width)
                        if near_side_right and ped_lateral_m <= far_side_limit + 1e-9:
                            ped_stopped = True
                        elif (not near_side_right) and ped_lateral_m >= far_side_limit - 1e-9:
                            ped_stopped = True
                else:
                    gt_gap = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(gt_actor), _actor_yaw(gt_actor), _actor_extent(gt_actor),
                    )
                    lead_speed = (
                        _horizontal_speed(gt_actor) if (is_v2 and not is_cutin) else _velocity_norm(gt_actor)
                    )
                    ped_lateral_m = None
                    if is_v2 and ego_route:
                        ego_lateral_m = _signed_lateral_from_route(ego_route, _actor_xyz(ego))
                        lead_lateral_offset_m = _signed_lateral_from_route(
                            ego_route, _actor_xyz(gt_actor),
                        )
                        # In-path gap: None when lead does not laterally overlap the ego.
                        if lead_lateral_offset_m is not None and ego_lateral_m is not None:
                            if abs(lead_lateral_offset_m - ego_lateral_m) > 0.5 * (
                                float(ego_width_ep) + float(lead_width_ep)
                            ):
                                gt_gap = None
                    elif is_v2:
                        ego_wp = map_.get_waypoint(ego.get_location(), project_to_road=True)
                        lead_lateral_offset_m = _signed_lateral_from_lane(
                            map_, _actor_xyz(gt_actor), ego_wp,
                        )
                    if is_cutin and _dist_to_ego_lane_centre(map_, ego, lead) > 1.0:
                        # not (yet) in the ego lane: no in-path gap (keeps GT TTC / stop condition meaningful)
                        gt_gap = None

                # REVEAL: the cut-out lead is logged separately (lead2_*); GT rows above refer
                # to the stationary hazard.
                lead2_gap_m = None
                lead2_speed_mps = None
                lead2_lateral_m = None
                if is_reveal:
                    lead2_gap_m = bumper_gap_m(
                        _actor_xyz(ego), _actor_yaw(ego), _actor_extent(ego),
                        _actor_xyz(lead), _actor_yaw(lead), _actor_extent(lead),
                    )
                    lead2_speed_mps = _horizontal_speed(lead)
                    if ego_route:
                        lead2_lateral_m = _signed_lateral_from_route(ego_route, _actor_xyz(lead))
                        if (
                            t_reveal_measured_s is None
                            and ego_lateral_m is not None
                            and t_s + 1e-9 >= float(reveal_lc_start_s)
                            and abs(lead2_lateral_m - ego_lateral_m) - 0.5 * float(lead2_width_ep)
                            > 0.5 * float(ego_width_ep) + 0.3
                        ):
                            t_reveal_measured_s = float(t_s)

                # hazard in the ego path this frame (walker: lateral test; vehicle: in-path gap)
                if is_ped:
                    hazard_in_path = bool(ped_in_path(ped_lateral_m, ego_width_ep))
                else:
                    hazard_in_path = gt_gap is not None

                if gt_gap is not None and gt_gap < min_gap:
                    min_gap = gt_gap

                if collision.collided and not collided:
                    collided = True
                    impact_speed_mps = float(ego_speed_end)
                    impact_rel_speed_mps = float(ego_speed_end) - float(lead_speed)
                    collision_other_actor = collision.other_type_id or "unknown"
                    if is_v2 and is_ped and first_sensor_contact_s is None:
                        first_sensor_contact_s = float(t_s)
                elif collision.collided:
                    collided = True
                    if collision_other_actor is None:
                        collision_other_actor = collision.other_type_id or "unknown"
                    if is_v2 and is_ped and first_sensor_contact_s is None:
                        first_sensor_contact_s = float(t_s)

                if is_ccrb and braking and lead_speed_at_onset is not None and brake_onset_s is not None:
                    elapsed_brake = t_s - brake_onset_s
                    if elapsed_brake <= 2.0 + 1e-9:
                        lead_speed_after = (
                            _horizontal_speed(lead) if is_v2 else _velocity_norm(lead)
                        )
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
                    if rgb is not None:
                        wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                else:
                    frame_rel = None
                    if rgb is not None:
                        img = wait_for_frame(rgb.queue, frame_id, timeout_s=10.0)
                        ep_dir = frames_dir / ep_name
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        frame_name = f"{saved:06d}.jpg"
                        frame_rel = f"frames/{ep_name}/{frame_name}"
                        dest = ep_dir / frame_name
                        _write_jpeg(img, dest)
                        if not dest.is_file():
                            raise RuntimeError(f"failed to save frame image: {dest}")
                    if is_v2 and not is_cutin and in_warmup:
                        phase = "warmup"
                    elif is_ccrb:
                        phase = "brake" if braking else "cruise"
                    elif is_cutin or is_cutin_v2:
                        phase = "cutin" if cutin_forced else "approach"
                    elif is_reveal:
                        phase = (
                            "cutout" if t_s + 1e-9 >= float(reveal_lc_start_s) else "approach"
                        )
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
                        "lead_kmh_target": 0.0 if is_reveal else lead_kmh,
                    }
                    if brake_lights:
                        row["lead_brake_light"] = bool(light_on)
                    if is_ped:
                        row["ped_lateral_m"] = ped_lateral_m
                        if is_v2:
                            row["ped_in_path"] = ped_in_path(ped_lateral_m, ego_width_ep)
                            row["ped_bbox_contact"] = bool(ped_bbox_contact)
                    if is_v2 and ego_lateral_m is not None:
                        row["ego_lateral_m"] = ego_lateral_m
                    if is_v2 and lead_lateral_offset_m is not None:
                        row["lead_lateral_offset_m"] = lead_lateral_offset_m
                    if log_inpath:
                        # hazard actor id (CARLA id + blueprint) while it is in the ego path
                        row["inpath_actor_id"] = int(hazard.id) if hazard_in_path else None
                        row["inpath_actor_type"] = lead_bp_id if hazard_in_path else None
                    if is_v2:
                        # amendment 65 GT: hazard in path (REVEAL: only once the cut-out lead has cleared it) and in camera frame
                        row["hazard_inpath"] = bool(hazard_in_path) and (
                            not is_reveal or t_reveal_measured_s is not None
                        )
                        row["hazard_cam"] = hazard_cam_xyz(
                            ego.get_transform().get_inverse_matrix(), _actor_xyz(hazard),
                            protocol["camera"]["mount_xyz_m"], float(protocol["camera"]["pitch_deg"]),
                        )
                    if is_reveal:
                        # cut-out lead (not the hazard)
                        row["lead2_gap_m"] = lead2_gap_m
                        row["lead2_speed_mps"] = lead2_speed_mps
                        row["lead2_lateral_offset_m"] = lead2_lateral_m
                        row["lead2_blueprint"] = str(ep["cutout_blueprint"])
                        row["lead2_kmh_target"] = lead_kmh
                    if is_v2:
                        # CARLA PythonAPI: Actor.get_angular_velocity() -> Vector3D deg/s
                        row["ego_yaw_rate_dps"] = float(ego.get_angular_velocity().z)
                        ex, ey, ez = _actor_xyz(ego)
                        row["ego_x"] = float(ex)
                        row["ego_y"] = float(ey)
                        row["ego_z"] = float(ez)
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
                elif is_v2 and is_ped:
                    # collision, walker past far side, or 15 s after trigger
                    stop = collided or ped_stopped
                    if ped_trigger_wall_s is not None and t_s - ped_trigger_wall_s >= brake_extra_s - 1e-9:
                        stop = True
                else:
                    stop = collided or (gt_gap is not None and gt_gap <= 0.5)
                    if is_ccrb and braking and brake_onset_s is not None:
                        if t_s - brake_onset_s >= brake_extra_s - 1e-9:
                            stop = True
                if stop:
                    break

            lead_decel = None
            if is_v2 and lead_decel_cmd is not None:
                lead_decel = float(lead_decel_cmd)
            elif (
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

            if collided and collision_other_actor is None:
                collision_other_actor = "unknown"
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
                "ramp_s": None if sched is None else float(sched.get("ramp_s", 0.0)),
                "ego_decel_mps2_measured": ego_decel,
                "impact_speed_mps": impact_speed_mps,
                "impact_rel_speed_mps": impact_rel_speed_mps,
                "collision_other_actor": collision_other_actor,
            }
            if is_v2 and not is_ped and not is_cutin and not is_reveal and not is_cutin_v2:
                meta["overlap"] = float(overlap)
            if is_v2 and is_ccrb:
                meta["gap_at_brake_onset_m"] = gap_at_brake_onset_m
            if is_v2 and is_ped:
                meta["ped_trigger_s"] = ped_trigger_s
                meta["ped_start_lateral_m"] = float(ep["ped_start_lateral_m"])
                meta["ped_start_lateral_meas_m"] = ped_start_lateral_meas_m
                meta["ped_impact_lateral_at_cross_m"] = ped_impact_lateral_at_cross_m
                meta["first_bbox_contact_s"] = first_bbox_contact_s
                meta["first_sensor_contact_s"] = first_sensor_contact_s
                meta["ego_preroll_m"] = float(ep.get("ego_preroll_m") or 0.0)
                meta["ped_cross_at_m"] = float(ep["ped_cross_at_m"])
            if is_cutin:
                meta["cutin_done_s"] = cutin_done_s
            if is_cutin_v2:
                meta["cutin_done_s"] = cutin_done_s
                meta["cutin_gap_at_trigger_m"] = cutin_gap_at_trigger_m
                meta["other_preroll_m"] = float(other_preroll_m)
                meta["other_adjacent_lateral_m"] = float(cutin_adj_lat_m)
            if is_reveal:
                meta["t_reveal_planned_s"] = float(ep["t_reveal_planned_s"])
                meta["t_reveal_measured_s"] = t_reveal_measured_s
                meta["stationary_x_m"] = stationary_x_meas_m
                meta["stationary_gap_planned_m"] = float(ep["stationary_gap_m"])
                meta["reveal_ttc_s"] = float(ep["reveal_ttc_s"])
                meta["lc_start_s"] = float(ep["lc_start_s"])
                meta["lc_duration_s"] = float(ep["lc_duration_s"])
                meta["reveal_side_lateral_m"] = float(reveal_side_lat_m)
                meta["cutout_blueprint"] = str(ep["cutout_blueprint"])
            if is_ped_obs:
                meta["parked_blueprint"] = str(ep["parked_blueprint"])
                meta["parked_lateral_meas_m"] = parked_lateral_meas_m
                meta["parked_front_to_walker_m"] = parked_front_to_walker_m
            if log_inpath:
                meta["hazard_actor_id"] = int(hazard.id)
                meta["hazard_blueprint"] = lead_bp_id
            if start_segments:
                meta["start_segment_id"] = select_start_segment(start_segments, episode_idx).get(
                    "segment_id"
                )
            meta["ego_spawn_xyz"] = ego_spawn_xyz
            meta["start_pose_actual"] = start_pose_actual
            episode_meta.append(meta)
            _append_episode_meta_sidecar(meta_sidecar_path, meta)

            if rgb is not None:
                rgb.stop()
                rgb.destroy()
                actors.remove(rgb)
            collision.stop()
            collision.destroy()
            actors.remove(collision)
            if hazard is not None:
                hazard.destroy()
                actors.remove(hazard)
            for _extra in extra_actors:
                _extra.destroy()
                actors.remove(_extra)
            ego.destroy()
            actors.remove(ego)
            # Clear physics contacts before the next spawn (avoids flaky walker collisions).
            for _ in range(5):
                world.tick()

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
        help="JSON object or path: {episode: {t_brake_s, brake[, ramp_s]}} for pass-2 braking",
    )
    ap.add_argument(
        "--no-images",
        action="store_true",
        help="skip JPEG saving (frames.jsonl only); for fast pass-2 brake bisection",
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
    plan_for_complete = build_fcw_plan(protocol)
    if args.max_episodes is not None:
        plan_for_complete = plan_for_complete[: args.max_episodes]
    if args.episodes:
        wanted = set(args.episodes)
        plan_for_complete = [ep for ep in plan_for_complete if ep["episode"] in wanted]
    if args.resume and capture_report_is_complete(args.out, plan_for_complete):
        raise SystemExit(
            f"{args.out} is complete "
            f"({len(plan_for_complete)}/{len(plan_for_complete)} planned episodes); nothing to resume"
        )

    run_fcw_capture._protocol_sha = sha256_file(args.protocol)
    report = run_fcw_capture(
        protocol, args.out, args.host, args.port, args.max_episodes,
        resume=args.resume,
        brake_schedule=brake_sched,
        episodes_filter=args.episodes,
        no_images=bool(args.no_images),
    )
    print(json.dumps({
        "out": str(args.out),
        "n_episodes": report["n_episodes"],
        "frames": report["frames"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
