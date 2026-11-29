"""CARLA oncoming / VN-mix capture: camera + radar + full actor ground truth (amendment 53 step 3).

  python scripts/carla/carla_onc_capture.py --protocol configs/carla/carla_onc_protocol_v1.json \
      --out E:/carla_onc/capture_onc_v1 [--only SCENARIO] [--limit N]

Run with Windows Python 3.12 and PYTHONPATH=E:/FA26AI71_Quan/envs/carla_eval_py312.
Output layout (<out>):
  plan.json, camera.json, radar.json, resolved_blueprints.json, frames.jsonl, episodes.jsonl
  frames/<ep>/%06d.jpg, frames/<ep>/DONE, radar/<ep>.jsonl, actors/<ep>.jsonl
Resume: episodes with frames/<ep>/DONE are skipped; incomplete episodes are redone from scratch.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onc_gt  # noqa: E402

NOTE = "offline research data in simulation; not a real-vehicle safety system"
SCENARIO_ORDER = ("ONC_PASS", "ONC_NARROW", "CCFhos", "CCFtap", "VN_MIX")
SENSOR_TIMEOUT_S = 20.0


# --------------------------------------------------------------------------------------------- plan
def _fmt(v) -> str:
    return "na" if v is None else (f"{v:g}")


def build_plan(protocol: dict) -> list[dict]:
    plan: list[dict] = []
    base_seed = int(protocol["carla"]["seed"])
    weathers = list(protocol["weathers"])
    for sname in SCENARIO_ORDER:
        s = protocol["scenarios"].get(sname)
        if s is None:
            continue
        idx = 0
        if s["kind"] == "vn":
            for town in s["maps"]:
                for d in range(int(s["drives_per_map"])):
                    w = weathers[idx % len(weathers)] if s["weather_assignment"] == "alternate" else weathers[0]
                    plan.append({
                        "episode": f"{sname}_{town}_d{d + 1}", "scenario": sname, "kind": "vn", "map": town,
                        "weather": w, "duration_s": float(s["duration_s"]), "drive": d + 1,
                        "seed": base_seed + 1000 * (len(plan) + 1),
                    })
                    idx += 1
            continue
        for town in s["maps"]:
            for gap in s["gap_m"]:
                for ego in s["ego_kmh"]:
                    for oth in s["other_kmh"]:
                        for typ in s["other_types"]:
                            if s["weather_assignment"] == "cross":
                                ws = weathers
                            else:
                                ws = [weathers[idx % len(weathers)]]
                            idx += 1
                            for w in ws:
                                name = f"{sname}_{town}_g{_fmt(gap)}_e{_fmt(ego)}_o{_fmt(oth)}_{typ}_{w}"
                                plan.append({
                                    "episode": name, "scenario": sname, "kind": s["kind"], "map": town,
                                    "weather": w, "gap_m": gap, "ego_kmh": float(ego), "other_kmh": float(oth),
                                    "other_type": typ, "duration_s": float(s["duration_s"]),
                                    "seed": base_seed + 1000 * (len(plan) + 1),
                                })
    return plan


# ------------------------------------------------------------------------------------- carla helpers
def import_carla():
    import carla  # noqa: PLC0415
    return carla


def attr_value(carla, a) -> str:
    t = a.type
    T = carla.ActorAttributeType
    if t == T.Bool:
        return str(a.as_bool())
    if t == T.Int:
        return str(a.as_int())
    if t == T.Float:
        return str(a.as_float())
    if t == T.RGBColor:
        return str(a.as_color())
    return a.as_str()


def yaw_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def base_type_of(actor, gt_cfg: dict) -> str:
    if actor.type_id.startswith("walker."):
        return "walker"
    attrs = actor.attributes
    bt = str(attrs.get("base_type", "")).lower()
    wheels = int(attrs.get("number_of_wheels", 4) or 4)
    if bt in gt_cfg["base_type_map"]:
        return gt_cfg["base_type_map"][bt]
    if wheels == 2:
        return "bicycle" if "diamondback" in actor.type_id or "gazelle" in actor.type_id or "crossbike" in actor.type_id else "motorcycle"
    return gt_cfg["base_type_default_4_wheels"]


def actor_state(actor) -> dict:
    tf = actor.get_transform()
    v = actor.get_velocity()
    bb = actor.bounding_box
    yaw = tf.rotation.yaw
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cx = tf.location.x + bb.location.x * c - bb.location.y * s
    cy = tf.location.y + bb.location.x * s + bb.location.y * c
    return {"x": cx, "y": cy, "yaw_deg": yaw, "vx": v.x, "vy": v.y,
            "extent_x": bb.extent.x, "extent_y": bb.extent.y}


def gt_rows(world, ego, gt_cfg: dict) -> list[dict]:
    radius = float(gt_cfg["radius_m"])
    es = actor_state(ego)
    rows = []
    ego_speed = math.hypot(es["vx"], es["vy"])
    rows.append({"id": ego.id, "type_id": ego.type_id, "base_type": base_type_of(ego, gt_cfg), "ego": True,
                 "speed_mps": round(ego_speed, 4), **{k: round(v, 4) for k, v in es.items()}})
    for a in list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.pedestrian.*")):
        if a.id == ego.id:
            continue
        st = actor_state(a)
        if math.hypot(st["x"] - es["x"], st["y"] - es["y"]) > radius:
            continue
        rows.append({"id": a.id, "type_id": a.type_id, "base_type": base_type_of(a, gt_cfg), **{k: round(v, 4) for k, v in st.items()}})
    return rows


def project_in_view(cam, target, width: int, height: int, fx: float) -> bool:
    """Geometric visibility only (bounding-box vertex inside the image, in front of the camera); ignores occlusion."""
    inv = np.array(cam.get_transform().get_inverse_matrix())
    for v in target.bounding_box.get_world_vertices(target.get_transform()):
        p = inv @ np.array([v.x, v.y, v.z, 1.0])
        if p[0] > 0.5:
            u = width / 2.0 + fx * p[1] / p[0]
            vv = height / 2.0 - fx * p[2] / p[0]
            if 0 <= u < width and 0 <= vv < height:
                return True
    return False


def write_jpeg(img, dest: Path, quality: int) -> None:
    import cv2  # noqa: PLC0415
    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))[:, :, :3]
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"jpeg encode failed for {dest}")
    dest.write_bytes(buf.tobytes())


def wait_frame(q: queue.Queue, frame: int):
    """Next queued sensor message with message.frame == frame (older ones are dropped); None on timeout."""
    deadline = time.time() + SENSOR_TIMEOUT_S
    while time.time() < deadline:
        try:
            m = q.get(timeout=max(0.05, deadline - time.time()))
        except queue.Empty:
            return None
        if m.frame == frame:
            return m
        if m.frame > frame:
            return None
    return None


# ------------------------------------------------------------------------------- lane geometry
def chain_forward(wp, length_m: float, step: float = 1.0):
    out = [wp]
    cur = wp
    d = 0.0
    while d < length_m:
        nxt = cur.next(step)
        if not nxt:
            return None
        cur = min(nxt, key=lambda w: abs(yaw_diff(w.transform.rotation.yaw, cur.transform.rotation.yaw)))
        out.append(cur)
        d += step
    return out


def chain_back(wp, length_m: float, step: float = 1.0):
    """Waypoints behind wp (nearest first), excluding wp itself."""
    out = []
    cur = wp
    d = 0.0
    while d < length_m:
        prv = cur.previous(step)
        if not prv:
            return None
        cur = min(prv, key=lambda w: abs(yaw_diff(w.transform.rotation.yaw, cur.transform.rotation.yaw)))
        out.append(cur)
        d += step
    return out


class LanePath:
    """Polyline of waypoints with per-point right vector and the vector to the adjacent opposite-direction lane centre."""

    def __init__(self, wps):
        self.pts = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
        self.z = np.array([w.transform.location.z for w in wps])
        self.yaw = np.array([w.transform.rotation.yaw for w in wps])
        self.right = np.array([[w.transform.get_right_vector().x, w.transform.get_right_vector().y] for w in wps])
        self.width = np.array([w.lane_width for w in wps])
        lat = []
        for w, r in zip(wps, self.right):
            left = None
            try:
                left = w.get_left_lane()
            except Exception:
                left = None
            lw = w.lane_width if left is None else 0.5 * (w.lane_width + left.lane_width)
            lat.append(-r * lw)
        self.lat = np.array(lat)

    def __len__(self):
        return len(self.pts)

    def point(self, j: int, frac: float = 0.0, extra: float = 0.0):
        return self.pts[j] + self.lat[j] * frac + self.right[j] * extra


class Follower:
    """Pure-pursuit lane follower. mode 'pi': PI throttle/brake on speed. mode 'hold': speed forced via set_target_velocity."""

    def __init__(self, carla, actor, path: LanePath, speed_mps: float, mode: str, start_idx: int = 0):
        self.carla, self.actor, self.path, self.speed, self.mode = carla, actor, path, float(speed_mps), mode
        self.i = start_idx
        self.integral = 0.0
        pc = actor.get_physics_control()
        wheels = pc.wheels
        self.max_steer = math.radians(max(5.0, float(wheels[0].max_steer_angle))) if wheels else math.radians(70.0)
        if len(wheels) >= 4:
            fp = np.mean([[wheels[k].position.x, wheels[k].position.y] for k in (0, 1)], axis=0)
            rp = np.mean([[wheels[k].position.x, wheels[k].position.y] for k in (2, 3)], axis=0)
        elif len(wheels) == 2:
            fp = np.array([wheels[0].position.x, wheels[0].position.y])
            rp = np.array([wheels[1].position.x, wheels[1].position.y])
        else:
            fp = rp = np.zeros(2)
        wb = float(np.linalg.norm(fp - rp)) / 100.0
        self.wheelbase = wb if wb > 1.0 else 2.8

    def _nearest(self, loc) -> int:
        lo, hi = max(0, self.i - 2), min(len(self.path), self.i + 40)
        d = np.linalg.norm(self.path.pts[lo:hi] - np.array([loc.x, loc.y]), axis=1)
        self.i = lo + int(np.argmin(d))
        return self.i

    def steer(self, frac: float = 0.0, extra: float = 0.0) -> float:
        tf = self.actor.get_transform()
        loc = tf.location
        v = self.actor.get_velocity()
        spd = math.hypot(v.x, v.y)
        ld = min(15.0, max(5.0, 0.5 * spd + 4.0))
        j = self._nearest(loc)
        acc = 0.0
        while j < len(self.path) - 1 and acc < ld:
            acc += float(np.linalg.norm(self.path.pts[j + 1] - self.path.pts[j]))
            j += 1
        tx, ty = self.path.point(j, frac, extra)
        yaw = math.radians(tf.rotation.yaw)
        hx, hy = math.cos(yaw), math.sin(yaw)
        dx, dy = tx - loc.x, ty - loc.y
        alpha = math.atan2(hx * dy - hy * dx, hx * dx + hy * dy)
        delta = math.atan2(2.0 * self.wheelbase * math.sin(alpha), max(1.0, math.hypot(dx, dy)))
        return float(max(-1.0, min(1.0, delta / self.max_steer)))

    def step(self, dt: float, frac: float = 0.0, extra: float = 0.0) -> None:
        carla = self.carla
        steer = self.steer(frac, extra)
        v = self.actor.get_velocity()
        spd = math.hypot(v.x, v.y)
        if self.mode == "hold":
            yaw = math.radians(self.actor.get_transform().rotation.yaw)
            self.actor.apply_control(carla.VehicleControl(steer=steer))
            self.actor.set_target_velocity(carla.Vector3D(math.cos(yaw) * self.speed, math.sin(yaw) * self.speed, v.z))
            return
        err = self.speed - spd
        self.integral = max(-1.0, min(1.0, self.integral + err * dt))
        u = 0.03 * self.speed + 0.5 * err + 0.15 * self.integral
        ctrl = carla.VehicleControl(steer=steer)
        if u >= 0:
            ctrl.throttle = float(min(1.0, u))
        else:
            ctrl.brake = float(min(1.0, -0.5 * u))
        self.actor.apply_control(ctrl)


# --------------------------------------------------------------------------- scenario geometry search
def find_pair_segments(carla, world_map, rng: random.Random, start_dist: float, extra: float, narrow_q: float | None, want: int = 40):
    """Straight two-way stretches: ego-lane waypoint with an opposite-direction driving lane on its left for start_dist+extra m."""
    length = start_dist + extra
    step = 4.0
    wps = [w for w in world_map.generate_waypoints(step) if (not w.is_junction) and w.lane_type == carla.LaneType.Driving]
    rng.shuffle(wps)
    found = []
    for wp in wps:
        left = wp.get_left_lane()
        if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id >= 0:
            continue
        cur, ok = wp, True
        for _ in range(int(length / step)):
            nxt = cur.next(step)
            if len(nxt) != 1 or nxt[0].is_junction:
                ok = False
                break
            cur = nxt[0]
            if abs(yaw_diff(cur.transform.rotation.yaw, wp.transform.rotation.yaw)) > 3.0:
                ok = False
                break
            lft = cur.get_left_lane()
            if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * cur.lane_id >= 0:
                ok = False
                break
        if ok:
            found.append(wp)
            if len(found) >= (want * 4 if narrow_q else want):
                break
    if narrow_q and found:
        found.sort(key=lambda w: w.lane_width)
        found = found[: max(1, int(len(found) * narrow_q))]
    return found


def junction_route(entry, exit_wp, max_steps: int = 150):
    """DFS through a junction from entry to the exit waypoint (1 m steps); list of waypoints entry..exit or None."""
    target = exit_wp.transform.location

    def rec(wp, path, depth):
        if depth > max_steps:
            return None
        if not wp.is_junction and len(path) > 1:
            return path if wp.transform.location.distance(target) < 2.5 else None
        for n in wp.next(1.0):
            r = rec(n, path + [n], depth + 1)
            if r:
                return r
        return None

    return rec(entry, [entry], 0)


def find_tap_configs(carla, world_map, back_len: float, fwd_len: float, max_configs: int = 40):
    """Junction configs: ego goes straight, oncoming vehicle from the opposite arm turns left across the ego path."""
    junctions = {}
    for w in world_map.generate_waypoints(6.0):
        if w.is_junction:
            j = w.get_junction()
            junctions[j.id] = j
    configs = []
    for jid in sorted(junctions):
        pairs = junctions[jid].get_waypoints(carla.LaneType.Driving)
        straight, left = [], []
        for ent, ex in pairs:
            d = yaw_diff(ex.transform.rotation.yaw, ent.transform.rotation.yaw)
            if abs(d) < 20:
                straight.append((ent, ex))
            elif -125 < d < -55:
                left.append((ent, ex))
        for s_ent, s_ex in straight:
            for l_ent, l_ex in left:
                if abs(abs(yaw_diff(s_ent.transform.rotation.yaw, l_ent.transform.rotation.yaw)) - 180.0) > 25.0:
                    continue
                built = []
                for ent, ex in ((s_ent, s_ex), (l_ent, l_ex)):
                    jr = junction_route(ent, ex)
                    back = chain_back(ent, back_len)
                    fwd = chain_forward(ex, fwd_len)
                    if not jr or back is None or fwd is None:
                        built = None
                        break
                    built.append(list(reversed(back)) + jr + fwd[1:])
                if not built:
                    continue
                pe, po = LanePath(built[0]), LanePath(built[1])
                d = np.linalg.norm(pe.pts[:, None, :] - po.pts[None, :, :], axis=2)
                i, j = np.unravel_index(np.argmin(d), d.shape)
                if d[i, j] > 1.5:
                    continue
                configs.append({"junction": jid, "ego_wps": built[0], "oth_wps": built[1], "ego_x_idx": int(i), "oth_x_idx": int(j)})
                if len(configs) >= max_configs:
                    return configs
    return configs


# ------------------------------------------------------------------------------------------ runner
class Capture:
    def __init__(self, protocol: dict, out: Path):
        self.p = protocol
        self.out = out
        self.carla = import_carla()
        cc = protocol["carla"]
        self.client = self.carla.Client(cc["host"], int(cc["port"]))
        self.client.set_timeout(float(cc["timeout_s"]))
        self.dt = float(cc["fixed_delta_seconds"])
        self.world = None
        self.map_name = None
        self.original_settings = None
        self.tm = None
        self.resolved: dict[str, str] = {}
        self.segment_cache: dict = {}
        self.tap_cache: dict = {}
        self.available_maps = {m.split("/")[-1] for m in self.client.get_available_maps()}

    # ---- world
    def load_map(self, town: str) -> None:
        carla = self.carla
        if town not in self.available_maps:
            raise RuntimeError(f"map {town} is not available on the server (available: {sorted(self.available_maps)})")
        if self.world is None:
            self.original_settings = self.client.get_world().get_settings()
        current = self.client.get_world().get_map().name.split("/")[-1]
        if self.map_name == town and current == town:
            return
        self.world = self.client.load_world(town)
        self.map_name = town
        st = self.world.get_settings()
        st.synchronous_mode = True
        st.fixed_delta_seconds = self.dt
        self.world.apply_settings(st)
        self.tm = self.client.get_trafficmanager()
        self.tm.set_synchronous_mode(True)
        for _ in range(3):
            self.world.tick()

    def restore(self) -> None:
        try:
            if self.tm is not None:
                self.tm.set_synchronous_mode(False)
        except Exception:
            pass
        try:
            if self.world is not None and self.original_settings is not None:
                st = self.world.get_settings()
                st.synchronous_mode = False
                st.fixed_delta_seconds = None
                self.world.apply_settings(st)
        except Exception:
            pass

    # ---- blueprints
    def resolve_blueprints(self) -> dict[str, str]:
        lib = self.client.get_world().get_blueprint_library().filter("vehicle.*")
        by_id = {b.id: b for b in lib}
        for typ, rule in self.p["other_types"].items():
            def ok(b):
                wheels = int(b.get_attribute("number_of_wheels").as_int()) if b.has_attribute("number_of_wheels") else 4
                bt = b.get_attribute("base_type").as_str().lower() if b.has_attribute("base_type") else ""
                return wheels == int(rule["number_of_wheels"]) and bt in rule["base_type"]
            chosen = next((i for i in rule["preferred"] if i in by_id and ok(by_id[i])), None)
            if chosen is None:
                chosen = next((i for i in sorted(by_id) if ok(by_id[i])), None)
            if chosen is None:
                raise RuntimeError(f"no blueprint for type {typ}")
            self.resolved[typ] = chosen
        return self.resolved

    # ---- sensors
    def attach_sensors(self, ego):
        carla = self.carla
        lib = self.world.get_blueprint_library()
        cam_cfg, rad_cfg = self.p["camera"], self.p["radar"]
        cbp = lib.find("sensor.camera.rgb")
        cbp.set_attribute("image_size_x", str(int(cam_cfg["width"])))
        cbp.set_attribute("image_size_y", str(int(cam_cfg["height"])))
        cbp.set_attribute("fov", str(float(cam_cfg["fov_deg"])))
        mx, my, mz = cam_cfg["mount_xyz_m"]
        cam = self.world.spawn_actor(cbp, carla.Transform(carla.Location(x=mx, y=my, z=mz), carla.Rotation(pitch=float(cam_cfg["pitch_deg"]))), attach_to=ego)
        cam.q = queue.Queue()
        cam.listen(cam.q.put)
        rbp = lib.find("sensor.other.radar")
        for k, v in rad_cfg["attributes"].items():
            rbp.set_attribute(k, v)
        rx, ry, rz = rad_cfg["mount_xyz_m"]
        rad = self.world.spawn_actor(rbp, carla.Transform(carla.Location(x=rx, y=ry, z=rz)), attach_to=ego)
        rad.q = queue.Queue()
        rad.listen(rad.q.put)
        cbp2 = lib.find("sensor.other.collision")
        col = self.world.spawn_actor(cbp2, carla.Transform(), attach_to=ego)
        col.events = []

        def on_col(e):
            try:
                oid, otype = e.other_actor.id, e.other_actor.type_id
            except Exception:
                oid, otype = None, "unknown"
            col.events.append({"frame": e.frame, "actor_id": oid, "type_id": otype})

        col.listen(on_col)
        return cam, rad, col, rbp

    def write_static_files(self, rbp) -> None:
        cam = self.p["camera"]
        w, h, fov = int(cam["width"]), int(cam["height"]), float(cam["fov_deg"])
        fx = w / (2.0 * math.tan(math.radians(fov) / 2.0))
        profile = {
            "schema": "camera-profile-v1", "camera_id": "carla_safe_gap_v1", "image_width": w, "image_height": h,
            "fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0, "distortion_coefficients": [0.0] * 5,
            "camera_height_m": float(cam["mount_xyz_m"][2]), "camera_pitch_deg": -float(cam["pitch_deg"]),
            "camera_yaw_deg": 0.0, "camera_roll_deg": 0.0, "camera_offset_from_vehicle_center_m": 0.0,
            "calibration_method": "CARLA exact pinhole", "calibration_error": 0.0, "calibration_valid": True,
            "source": "CARLA 0.9.16",
        }
        cp = self.out / "camera.json"
        if not cp.exists():
            cp.write_text(json.dumps(profile, indent=1), encoding="utf-8")
        rp = self.out / "radar.json"
        if not rp.exists():
            rp.write_text(json.dumps({a.id: attr_value(self.carla, a) for a in rbp}, indent=1), encoding="utf-8")

    # ---- common episode machinery
    def episode_paths(self, ep: str):
        return self.out / "frames" / ep, self.out / "radar" / f"{ep}.jsonl", self.out / "actors" / f"{ep}.jsonl"

    def destroy(self, actors) -> None:
        for a in actors:
            try:
                if a.type_id.startswith("sensor"):
                    a.stop()
            except Exception:
                pass
        for a in actors:
            try:
                a.destroy()
            except Exception:
                pass

    def run_ticks(self, ep: dict, ego, sensors, controller, target=None, params=None, max_ticks=None, early_stop=None) -> dict:
        """Tick loop shared by all scenarios. controller(i, t_s) is called before each tick."""
        cam, rad, col, _ = sensors
        fdir, rpath, apath = self.episode_paths(ep["episode"])
        fdir.mkdir(parents=True, exist_ok=True)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        apath.parent.mkdir(parents=True, exist_ok=True)
        cam_cfg = self.p["camera"]
        width, height = int(cam_cfg["width"]), int(cam_cfg["height"])
        fx = width / (2.0 * math.tan(math.radians(float(cam_cfg["fov_deg"])) / 2.0))
        n_ticks = int(round(ep["duration_s"] / self.dt)) if max_ticks is None else max_ticks
        rows, rad_counts, act_counts = [], [], []
        in_view = 0
        radar_missing = 0
        t0 = None
        collision = None
        ended_by = "time"
        with open(rpath, "w", encoding="utf-8") as rf, open(apath, "w", encoding="utf-8") as af:
            for i in range(n_ticks):
                controller(i, i * self.dt)
                frame = self.world.tick()
                snap = self.world.get_snapshot()
                if t0 is None:
                    t0 = snap.timestamp.elapsed_seconds
                t_s = round(snap.timestamp.elapsed_seconds - t0, 3)
                img = wait_frame(cam.q, frame)
                if img is None:
                    raise RuntimeError(f"camera frame {frame} not received")
                rm = wait_frame(rad.q, frame)
                if rm is None:
                    radar_missing += 1
                    points = []
                else:
                    points = [[round(d.velocity, 4), round(d.depth, 4), round(d.azimuth, 5), round(d.altitude, 5)] for d in rm]
                dest = fdir / f"{i:06d}.jpg"
                write_jpeg(img, dest, int(cam_cfg["jpeg_quality"]))
                actors = gt_rows(self.world, ego, self.p["gt"])
                ego_speed = actors[0]["speed_mps"]
                rf.write(json.dumps({"t_s": t_s, "points": points}, separators=(",", ":")) + "\n")
                af.write(json.dumps({"t_s": t_s, "actors": actors}, separators=(",", ":")) + "\n")
                rad_counts.append(len(points))
                act_counts.append(len(actors))
                if target is not None and project_in_view(cam, target, width, height, fx):
                    in_view += 1
                rows.append({"episode": ep["episode"], "frame_file": f"frames/{ep['episode']}/{i:06d}.jpg", "t_s": t_s,
                             "scenario": ep["scenario"], "weather": ep["weather"], "ego_speed_mps": ego_speed, **(params or {})})
                evs = [e for e in col.events if e["frame"] <= frame]
                if evs and collision is None:
                    collision = {"actor_id": evs[0]["actor_id"], "type_id": evs[0]["type_id"],
                                 "t_s": round((evs[0]["frame"] - (frame - i)) * self.dt, 3)}
                    ended_by = "collision"
                    break
                if early_stop is not None and early_stop(i):
                    ended_by = "early_stop"
                    break
        return {"rows": rows, "frames": len(rows), "collision": collision, "ended_by": ended_by,
                "radar_points_median": float(np.median(rad_counts)) if rad_counts else 0.0,
                "actors_median": float(np.median(act_counts)) if act_counts else 0.0,
                "target_in_view_frames": in_view, "radar_missing_ticks": radar_missing}

    def set_weather(self, name: str) -> None:
        self.world.set_weather(getattr(self.carla.WeatherParameters, name))

    # ---- pair scenarios (ONC_PASS / ONC_NARROW / CCFhos)
    def run_pair(self, ep: dict) -> dict:
        carla = self.carla
        s = self.p["scenarios"][ep["scenario"]]
        wmap = self.world.get_map()
        rng = random.Random(ep["seed"])
        start_dist = float(s["start_dist_m"])
        key = (ep["map"], ep["scenario"])
        if key not in self.segment_cache:
            self.segment_cache[key] = find_pair_segments(carla, wmap, random.Random(self.p["carla"]["seed"]), start_dist,
                                                         float(s["straight_extra_m"]), s.get("narrowest_lane_quantile"))
        segs = self.segment_cache[key]
        if not segs:
            raise RuntimeError(f"no straight two-way segment found for {key}")
        ego_mps, oth_mps = ep["ego_kmh"] / 3.6, ep["other_kmh"] / 3.6
        dur = ep["duration_s"]
        order = list(range(len(segs)))
        rng.shuffle(order)
        lib = self.world.get_blueprint_library()
        ego_bp = lib.find(self.p["ego_blueprint"])
        ego_bp.set_attribute("role_name", "hero")
        oth_bp = lib.find(self.resolved[ep["other_type"]])
        actors = []
        try:
            ego = other = None
            ego_path = onc_path = None
            for si in order[:12]:
                seg = segs[si]
                fwd = chain_forward(seg, ego_mps * dur + 40.0)
                if fwd is None:
                    continue
                mid = chain_forward(seg, start_dist)[-1]
                onc0 = mid.get_left_lane()
                onc = chain_forward(onc0, start_dist + oth_mps * dur + 40.0)
                if onc is None:
                    continue
                e_tf = fwd[0].transform
                o_tf = onc[0].transform
                e_tf.location.z += 0.3
                o_tf.location.z += 0.3
                ego = self.world.try_spawn_actor(ego_bp, e_tf)
                if ego is None:
                    continue
                actors.append(ego)
                other = self.world.try_spawn_actor(oth_bp, o_tf)
                if other is None:
                    self.destroy([ego])
                    actors.clear()
                    ego = None
                    continue
                actors.append(other)
                ego_path, onc_path = LanePath(fwd), LanePath(onc)
                break
            if ego is None or other is None:
                raise RuntimeError("could not spawn ego/other on any candidate segment")

            ey = other.bounding_box.extent.y
            lane_w = float(onc_path.width[0])
            gap = ep["gap_m"]
            # oncoming path offset away from the ego lane so that its nearest side is `gap` from the lane edge (centre line)
            extra = (float(gap) - (lane_w / 2.0 - ey)) if gap is not None else 0.0
            p0 = onc_path.point(0, 0.0, extra)
            # a freshly spawned actor reports a default transform until the first tick: use the spawn transform
            other.set_transform(carla.Transform(carla.Location(x=float(p0[0]), y=float(p0[1]), z=o_tf.location.z), o_tf.rotation))

            sensors = self.attach_sensors(ego)
            actors.extend([sensors[0], sensors[1], sensors[2]])
            self.write_static_files(sensors[3])
            self.set_weather(ep["weather"])
            fe = Follower(carla, ego, ego_path, ego_mps, "pi")
            fo = Follower(carla, other, onc_path, oth_mps, "hold")
            yaw_e = math.radians(e_tf.rotation.yaw)
            ego.set_target_velocity(carla.Vector3D(math.cos(yaw_e) * ego_mps, math.sin(yaw_e) * ego_mps, 0.0))
            yaw_o = math.radians(o_tf.rotation.yaw)
            other.set_target_velocity(carla.Vector3D(math.cos(yaw_o) * oth_mps, math.sin(yaw_o) * oth_mps, 0.0))

            hos = ep["scenario"] == "CCFhos"
            drift = {"t0": None}
            trigger, drift_s = float(s.get("trigger_ttc_s", 4.0)), float(s.get("drift_s", 2.0))
            lat_full = 1.0

            def controller(i, t_s):
                frac = 0.0
                if hos:
                    if drift["t0"] is None:
                        es, os_ = actor_state(ego), actor_state(other)
                        h = (math.cos(math.radians(es["yaw_deg"])), math.sin(math.radians(es["yaw_deg"])))
                        dl = (os_["x"] - es["x"]) * h[0] + (os_["y"] - es["y"]) * h[1]
                        virt = dict(os_, x=es["x"] + h[0] * dl, y=es["y"] + h[1] * dl)
                        if dl > 0 and onc_gt.ttc_geom(es, virt) <= trigger:
                            drift["t0"] = t_s
                    if drift["t0"] is not None:
                        frac = max(0.0, min(1.0, (t_s - drift["t0"]) / drift_s)) * lat_full
                fe.step(self.dt)
                fo.step(self.dt, frac=frac, extra=extra * (1.0 - frac) if hos else extra)

            params = {"map": ep["map"], "gap_m": gap, "ego_kmh": ep["ego_kmh"], "other_kmh": ep["other_kmh"],
                      "other_type": ep["other_type"], "other_blueprint": self.resolved[ep["other_type"]], "other_actor_id": other.id}
            res = self.run_ticks(ep, ego, sensors, controller, target=other, params=params)
            res["params"] = params
            res["other_path_extra_offset_m"] = round(extra, 3)
            if hos:
                res["drift_start_t_s"] = drift["t0"]
            return res
        finally:
            self.destroy(list(reversed(actors)))

    # ---- turning across path (CCFtap)
    def run_tap(self, ep: dict) -> dict:
        carla = self.carla
        s = self.p["scenarios"]["CCFtap"]
        wmap = self.world.get_map()
        rng = random.Random(ep["seed"])
        key = ep["map"]
        if key not in self.tap_cache:
            self.tap_cache[key] = find_tap_configs(carla, wmap, float(s["back_len_m"]), 150.0)
        cfgs = self.tap_cache[key]
        if not cfgs:
            raise RuntimeError(f"no junction left-turn / straight crossing configuration on {key}")
        ego_mps, oth_mps = ep["ego_kmh"] / 3.6, ep["other_kmh"] / 3.6
        tc = float(s["cross_time_s"])
        lib = self.world.get_blueprint_library()
        ego_bp = lib.find(self.p["ego_blueprint"])
        ego_bp.set_attribute("role_name", "hero")
        oth_bp = lib.find(self.resolved[ep["other_type"]])
        actors = []
        try:
            ego = other = None
            order = list(range(len(cfgs)))
            rng.shuffle(order)
            for ci in order[:12]:
                cfg = cfgs[ci]
                i0 = cfg["ego_x_idx"] - int(round(ego_mps * tc))
                j0 = cfg["oth_x_idx"] - int(round(oth_mps * tc))
                if i0 < 0 or j0 < 0:
                    continue
                e_tf = cfg["ego_wps"][i0].transform
                o_tf = cfg["oth_wps"][j0].transform
                e_tf.location.z += 0.3
                o_tf.location.z += 0.3
                ego = self.world.try_spawn_actor(ego_bp, e_tf)
                if ego is None:
                    continue
                actors.append(ego)
                other = self.world.try_spawn_actor(oth_bp, o_tf)
                if other is None:
                    self.destroy([ego])
                    actors.clear()
                    ego = None
                    continue
                actors.append(other)
                break
            if ego is None or other is None:
                raise RuntimeError("could not spawn ego/other on any junction configuration")
            ego_path, oth_path = LanePath(cfg["ego_wps"]), LanePath(cfg["oth_wps"])
            sensors = self.attach_sensors(ego)
            actors.extend([sensors[0], sensors[1], sensors[2]])
            self.write_static_files(sensors[3])
            self.set_weather(ep["weather"])
            fe = Follower(carla, ego, ego_path, ego_mps, "pi", start_idx=i0)
            fo = Follower(carla, other, oth_path, oth_mps, "hold", start_idx=j0)
            for a, v, tfx in ((ego, ego_mps, e_tf), (other, oth_mps, o_tf)):
                yaw = math.radians(tfx.rotation.yaw)
                a.set_target_velocity(carla.Vector3D(math.cos(yaw) * v, math.sin(yaw) * v, 0.0))

            def controller(i, t_s):
                fe.step(self.dt)
                fo.step(self.dt)

            params = {"map": ep["map"], "junction_id": cfg["junction"], "ego_kmh": ep["ego_kmh"], "other_kmh": ep["other_kmh"],
                      "other_type": ep["other_type"], "other_blueprint": self.resolved[ep["other_type"]], "other_actor_id": other.id,
                      "cross_time_s": tc}
            res = self.run_ticks(ep, ego, sensors, controller, target=other, params=params)
            res["params"] = params
            return res
        finally:
            self.destroy(list(reversed(actors)))

    # ---- VN_MIX
    def run_vn(self, ep: dict) -> dict:
        carla = self.carla
        s = self.p["scenarios"]["VN_MIX"]
        rng = random.Random(ep["seed"])
        tm = self.tm
        tm.set_random_device_seed(int(ep["seed"]))
        port = tm.get_port()
        lib = self.world.get_blueprint_library()
        veh = list(lib.filter("vehicle.*"))
        two = sorted([b for b in veh if b.has_attribute("number_of_wheels") and b.get_attribute("number_of_wheels").as_int() == 2], key=lambda b: b.id)
        four = sorted([b for b in veh if (not b.has_attribute("number_of_wheels")) or b.get_attribute("number_of_wheels").as_int() == 4], key=lambda b: b.id)
        sps = list(self.world.get_map().get_spawn_points())
        rng.shuffle(sps)
        n_npc = int(s["n_npc"])
        n_two = int(math.ceil(float(s["two_wheeler_fraction"]) * n_npc))
        ego_bp = lib.find(self.p["ego_blueprint"])
        ego_bp.set_attribute("role_name", "hero")
        actors, npcs = [], []
        try:
            ego = None
            while sps and ego is None:
                ego = self.world.try_spawn_actor(ego_bp, sps.pop())
            if ego is None:
                raise RuntimeError("could not spawn VN_MIX ego")
            actors.append(ego)
            lo, hi = s["two_wheeler_lane_offset_m"]
            n_two_ok = 0
            for k in range(n_npc):
                want_two = k < n_two
                bp = rng.choice(two if want_two else four)
                if bp.has_attribute("color"):
                    bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
                bp.set_attribute("role_name", "autopilot")
                a = None
                while sps and a is None:
                    a = self.world.try_spawn_actor(bp, sps.pop())
                if a is None:
                    break
                npcs.append(a)
                a.set_autopilot(True, port)
                tm.distance_to_leading_vehicle(a, float(s["distance_to_leading_vehicle_m"]))
                tm.random_left_lanechange_percentage(a, float(s["random_lanechange_percentage"]))
                tm.random_right_lanechange_percentage(a, float(s["random_lanechange_percentage"]))
                tm.ignore_lights_percentage(a, float(s["ignore_lights_percentage"]))
                if want_two:
                    n_two_ok += 1
                    tm.vehicle_lane_offset(a, rng.uniform(float(lo), float(hi)))
            actors.extend(npcs)
            ego_kmh = rng.uniform(*[float(v) for v in s["ego_kmh_range"]])
            ego.set_autopilot(True, port)
            if hasattr(tm, "set_desired_speed"):
                tm.set_desired_speed(ego, ego_kmh)
            else:
                limit = ego.get_speed_limit() or 50.0
                tm.vehicle_percentage_speed_difference(ego, (1.0 - ego_kmh / limit) * 100.0)
            sensors = self.attach_sensors(ego)
            actors.extend([sensors[0], sensors[1], sensors[2]])
            self.write_static_files(sensors[3])
            self.set_weather(ep["weather"])
            params = {"map": ep["map"], "drive": ep["drive"], "ego_target_kmh": round(ego_kmh, 2), "n_npc": len(npcs), "n_two_wheelers": n_two_ok}
            res = self.run_ticks(ep, ego, sensors, lambda i, t: None, params=params)
            res["params"] = params
            res["two_wheeler_fraction"] = round(n_two_ok / max(1, len(npcs)), 3)
            return res
        finally:
            self.destroy(list(reversed(actors)))


# ------------------------------------------------------------------------------------- resume / IO
def purge_incomplete(out: Path, done: set[str]) -> None:
    for name in ("frames.jsonl", "episodes.jsonl"):
        p = out / name
        if not p.exists():
            continue
        keep, dropped = [], 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ok = json.loads(line).get("episode") in done
            except ValueError:
                ok = False
            if ok:
                keep.append(line)
            else:
                dropped += 1
        if dropped:
            p.write_text("".join(l + "\n" for l in keep), encoding="utf-8")


def clear_episode_outputs(cap: Capture, ep: str) -> None:
    fdir, rpath, apath = cap.episode_paths(ep)
    if fdir.exists():
        shutil.rmtree(fdir)
    for p in (rpath, apath):
        if p.exists():
            p.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="scenario name, e.g. ONC_PASS")
    ap.add_argument("--limit", type=int, default=None, help="max number of episodes to run (after --only)")
    args = ap.parse_args(argv)

    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = build_plan(protocol)
    (out / "plan.json").write_text(json.dumps({"protocol": str(args.protocol), "n_episodes": len(plan), "episodes": plan}, indent=1), encoding="utf-8")
    sel = [e for e in plan if args.only is None or e["scenario"] == args.only]
    if args.only and not sel:
        print(f"no episodes for scenario {args.only}; known: {sorted({e['scenario'] for e in plan})}", file=sys.stderr)
        return 2
    done = {e["episode"] for e in plan if (out / "frames" / e["episode"] / "DONE").exists()}
    purge_incomplete(out, done)
    todo = [e for e in sel if e["episode"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"plan: {len(plan)} episodes, selected {len(sel)}, already done {len(sel) - len([e for e in sel if e['episode'] not in done])}, running {len(todo)}")

    cap = Capture(protocol, out)
    failures = 0
    try:
        cap.resolve_blueprints()
        (out / "resolved_blueprints.json").write_text(json.dumps(cap.resolved, indent=1), encoding="utf-8")
        print("blueprints:", cap.resolved)
        for n, ep in enumerate(todo, 1):
            if shutil.disk_usage(out).free < 3 * 1024 ** 3:
                raise RuntimeError(f"less than 3 GB free at {out}")
            t_wall = time.time()
            clear_episode_outputs(cap, ep["episode"])
            try:
                cap.load_map(ep["map"])
                runner = {"pair": cap.run_pair, "tap": cap.run_tap, "vn": cap.run_vn}[ep["kind"]]
                res = runner(ep)
            except Exception as exc:  # noqa: BLE001 - log and continue with the next episode
                failures += 1
                print(f"[{n}/{len(todo)}] {ep['episode']} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
                clear_episode_outputs(cap, ep["episode"])
                continue
            wall = time.time() - t_wall
            rows = res.pop("rows")
            with open(out / "frames.jsonl", "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            summary = {"episode": ep["episode"], "scenario": ep["scenario"], "weather": ep["weather"], "wall_s": round(wall, 1), **res}
            with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
            (out / "frames" / ep["episode"] / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
            print(f"[{n}/{len(todo)}] {ep['episode']} frames={res['frames']} collision={res['collision']} ended_by={res['ended_by']} wall={wall:.1f}s")
    finally:
        cap.restore()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
