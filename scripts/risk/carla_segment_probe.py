"""CARLA read-only probe: qualify straight driving-lane segments (proving ground).

Enumerates driving lanes, finds maximal straight sub-segments, then qualifies
each candidate with road-mesh, static-obstacle, ground-height, and neighbour
checks. Writes deterministic JSON.

  python scripts/risk/carla_segment_probe.py --map Town13 --l-req 260 \\
      --out E:/FA26AI71_Quan/artifacts/crash_eval_20261016/segments_Town13.json

CARLA 0.9.16 PythonAPI:
  - world.get_environment_objects(object_type) -> EnvironmentObject list with
    bounding_box (carla.readthedocs.io/en/latest/python_api/#carla.World.get_environment_objects)
  - world.ground_projection(location, search_distance) -> LabelledPoint | None
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

_PURE = Path(__file__).resolve().with_name("carla_segment_pure.py")
_spec = importlib.util.spec_from_file_location("carla_segment_pure", _PURE)
_pure = importlib.util.module_from_spec(_spec)
sys.modules["carla_segment_pure"] = _pure
_spec.loader.exec_module(_pure)

WaypointSample = _pure.WaypointSample
find_straight_segments = _pure.find_straight_segments
road_roadline_fraction_bottom_third = _pure.road_roadline_fraction_bottom_third
corridor_intersects_obstacle = _pure.corridor_intersects_obstacle
ground_height_variation_per_100m = _pure.ground_height_variation_per_100m
finalize_segment_record = _pure.finalize_segment_record
sort_segments = _pure.sort_segments
DEFAULT_L_REQ_M = _pure.DEFAULT_L_REQ_M
DEFAULT_CORRIDOR_LATERAL_MARGIN_M = _pure.DEFAULT_CORRIDOR_LATERAL_MARGIN_M

_CAP = Path(__file__).resolve().with_name("carla_safe_gap_capture.py")
_cspec = importlib.util.spec_from_file_location("carla_safe_gap_capture", _CAP)
_cap = importlib.util.module_from_spec(_cspec)
_cspec.loader.exec_module(_cap)

_import_carla = _cap._import_carla
wait_for_frame = _cap.wait_for_frame

# Labels that are not static obstacles in the driveable corridor.
_NON_OBSTACLE_LABELS = {
    "Roads",
    "RoadLines",
    "Ground",
    "Terrain",
    "Sidewalks",
    "Sky",
    "Water",
    "NONE",
    "Any",
}


def _lane_type_driving(wp) -> bool:
    return str(wp.lane_type).endswith("Driving")


def _same_dir_neighbour(wp, adj) -> bool:
    return (
        adj is not None
        and str(adj.lane_type).endswith("Driving")
        and adj.lane_id * wp.lane_id > 0
    )


def _walk_lane_samples(
    start_wp,
    step_m: float = 1.0,
    max_length_m: float = 5000.0,
) -> list[WaypointSample]:
    """Follow next(step_m) from start_wp; stop at empty next, loop close, or max length."""
    samples: list[WaypointSample] = []
    cur = start_wp
    seen: set[tuple[int, int, int]] = set()
    travelled = 0.0
    start_x = float(start_wp.transform.location.x)
    start_y = float(start_wp.transform.location.y)
    while cur is not None:
        key = (int(cur.road_id), int(cur.lane_id), int(round(float(cur.s) * 100.0)))
        if key in seen:
            break
        seen.add(key)
        tf = cur.transform
        samples.append(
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
                lane_type=str(cur.lane_type),
            )
        )
        nxt = cur.next(float(step_m))
        if not nxt:
            break
        nxt_wp = nxt[0]
        if int(nxt_wp.lane_id) != int(start_wp.lane_id):
            break
        dx = float(nxt_wp.transform.location.x) - float(tf.location.x)
        dy = float(nxt_wp.transform.location.y) - float(tf.location.y)
        step = math.hypot(dx, dy)
        travelled += step
        if travelled + 1e-9 >= float(max_length_m):
            # include the next sample then stop
            cur = nxt_wp
            key2 = (int(cur.road_id), int(cur.lane_id), int(round(float(cur.s) * 100.0)))
            if key2 not in seen:
                tf2 = cur.transform
                samples.append(
                    WaypointSample(
                        road_id=int(cur.road_id),
                        lane_id=int(cur.lane_id),
                        s=float(cur.s),
                        x=float(tf2.location.x),
                        y=float(tf2.location.y),
                        z=float(tf2.location.z),
                        yaw_deg=float(tf2.rotation.yaw),
                        lane_width=float(cur.lane_width),
                        is_junction=bool(cur.is_junction),
                        lane_type=str(cur.lane_type),
                    )
                )
            break
        # closed loop: returned near start after travelling
        if travelled > 20.0:
            if math.hypot(
                float(nxt_wp.transform.location.x) - start_x,
                float(nxt_wp.transform.location.y) - start_y,
            ) < float(step_m):
                break
        cur = nxt_wp
    return samples


def enumerate_lane_samples(map_, spacing_m: float = 2.0, step_m: float = 1.0) -> list[list[WaypointSample]]:
    """generate_waypoints -> group by (road_id, lane_id) -> walk each lane once."""
    wps = map_.generate_waypoints(float(spacing_m))
    groups: dict[tuple[int, int], list] = defaultdict(list)
    for wp in wps:
        if not _lane_type_driving(wp):
            continue
        groups[(int(wp.road_id), int(wp.lane_id))].append(wp)
    chains: list[list[WaypointSample]] = []
    for key in sorted(groups.keys()):
        members = groups[key]
        members.sort(key=lambda w: float(w.s))
        start = members[0]
        chains.append(_walk_lane_samples(start, step_m=step_m))
    return chains


def _attach_downward_semantic(world, carla, ego, width: int = 64, height: int = 64):
    bp = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
    bp.set_attribute("image_size_x", str(int(width)))
    bp.set_attribute("image_size_y", str(int(height)))
    bp.set_attribute("fov", "90.0")
    # Downward-looking camera above the vehicle roof.
    tf = carla.Transform(
        carla.Location(x=0.0, y=0.0, z=6.0),
        carla.Rotation(pitch=-90.0),
    )
    sensor = world.spawn_actor(bp, tf, attach_to=ego)
    import queue

    q: queue.Queue = queue.Queue()

    def _on_image(img):
        q.put(img)

    sensor.listen(_on_image)
    sensor.queue = q
    return sensor


def _unload_heavy_layers(world, carla) -> None:
    """Drop non-road decoration layers on tiled maps to keep the server alive."""
    for name in ("Foliage", "Props", "ParkedVehicles", "Particles", "StreetLights"):
        layer = getattr(carla.MapLayer, name, None)
        if layer is None:
            continue
        try:
            world.unload_map_layer(layer)
        except Exception:
            pass


def _semantic_tags(image):
    import numpy as np

    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
        (image.height, image.width, 4)
    )
    return arr[:, :, 2]


def _project_road_frac(world, carla, samples, every_m: float = 10.0) -> float:
    """Cheap prefilter: downward project_point labels Road/RoadLine fraction."""
    if not samples:
        return 0.0
    hits = 0
    total = 0
    acc = 0.0
    last = -float(every_m)
    prev = samples[0]
    down = carla.Vector3D(0.0, 0.0, -1.0)
    road = int(carla.CityObjectLabel.Roads)
    roadline = int(carla.CityObjectLabel.RoadLines)
    for wp in samples:
        dx = float(wp.x) - float(prev.x)
        dy = float(wp.y) - float(prev.y)
        acc += math.hypot(dx, dy)
        prev = wp
        if acc - last + 1e-9 < float(every_m) and total:
            continue
        last = acc
        loc = carla.Location(x=float(wp.x), y=float(wp.y), z=float(wp.z) + 5.0)
        hit = world.project_point(loc, down, 20.0)
        total += 1
        if hit is None:
            continue
        lab = int(hit.label) if hasattr(hit, "label") else -1
        if lab in (road, roadline):
            hits += 1
    return float(hits) / float(total) if total else 0.0


def _probe_road_mesh(world, carla, ego, sem, samples, every_m: float = 10.0) -> float:
    """Teleport probe along samples every every_m; return min road+roadline bottom-third frac.

    Early-exits when a sample falls below 0.5 (still returns that failing fraction).
    """
    if not samples:
        return 0.0
    fracs = []
    acc = 0.0
    last = -float(every_m)
    prev = samples[0]
    for wp in samples:
        dx = float(wp.x) - float(prev.x)
        dy = float(wp.y) - float(prev.y)
        acc += math.hypot(dx, dy)
        prev = wp
        if acc - last + 1e-9 < float(every_m) and fracs:
            continue
        last = acc
        loc = carla.Location(x=float(wp.x), y=float(wp.y), z=float(wp.z) + 0.5)
        rot = carla.Rotation(pitch=0.0, yaw=float(wp.yaw_deg), roll=0.0)
        ego.set_transform(carla.Transform(loc, rot))
        if hasattr(ego, "set_simulate_physics"):
            ego.set_simulate_physics(False)
        frame_id = world.tick()
        image = wait_for_frame(sem.queue, frame_id, timeout_s=30.0)
        if image is None:
            raise RuntimeError(f"no semantic image for road-mesh probe frame {frame_id}")
        tags = _semantic_tags(image)
        frac = road_roadline_fraction_bottom_third(tags)
        fracs.append(frac)
        if frac + 1e-12 < 0.5:
            return float(frac)
    return float(min(fracs)) if fracs else 0.0


def _static_obstacle_objects(world, carla):
    """Environment objects that may obstruct the lane corridor.

    CARLA 0.9.16: World.get_environment_objects(object_type=CityObjectLabel.Any)
    returns EnvironmentObject with .bounding_box / .transform / .type
    (https://carla.readthedocs.io/en/latest/python_api/#carla.World.get_environment_objects).
    """
    objs = list(world.get_environment_objects(carla.CityObjectLabel.Any))
    out = []
    for obj in objs:
        type_name = str(obj.type).split(".")[-1]
        if type_name in _NON_OBSTACLE_LABELS:
            continue
        out.append(obj)
    return out


def _obstacle_xy_extent(obj):
    """Return (cx, cy, ex, ey, yaw_deg) for an EnvironmentObject in world xy."""
    bb = obj.bounding_box
    tf = obj.transform
    if hasattr(bb, "get_world_vertices"):
        verts = bb.get_world_vertices(tf)
        xs = [float(v.x) for v in verts]
        ys = [float(v.y) for v in verts]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        ex, ey = 0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys))
        return cx, cy, ex, ey, 0.0
    loc = tf.transform(bb.location) if hasattr(tf, "transform") else bb.location
    extent = bb.extent
    return float(loc.x), float(loc.y), float(extent.x), float(extent.y), float(tf.rotation.yaw)


def _segment_has_obstacle(cand: dict, obstacles_xy, lateral_margin_m: float) -> bool:
    samples = cand.get("_samples") or []
    if not samples:
        return False
    centerline = [(float(s.x), float(s.y)) for s in samples]
    yaws = [float(s.yaw_deg) for s in samples]
    half_w = 0.5 * float(cand.get("lane_width_m", samples[0].lane_width))
    xs = [p[0] for p in centerline]
    ys = [p[1] for p in centerline]
    pad = half_w + float(lateral_margin_m) + 5.0
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad
    for cx, cy, ex, ey, yaw in obstacles_xy:
        if cx < min_x - ex or cx > max_x + ex or cy < min_y - ey or cy > max_y + ey:
            continue
        if corridor_intersects_obstacle(
            centerline,
            yaws,
            half_w,
            lateral_margin_m=lateral_margin_m,
            obstacle_center_xy=(cx, cy),
            obstacle_extent_xy=(ex, ey),
            obstacle_yaw_deg=yaw,
        ):
            return True
    return False


def _ground_zs(world, carla, samples, every_m: float = 10.0) -> list[float]:
    zs = []
    if not samples:
        return zs
    acc = 0.0
    last = -float(every_m)
    prev = samples[0]
    for wp in samples:
        dx = float(wp.x) - float(prev.x)
        dy = float(wp.y) - float(prev.y)
        acc += math.hypot(dx, dy)
        prev = wp
        if acc - last + 1e-9 < float(every_m) and zs:
            continue
        last = acc
        loc = carla.Location(x=float(wp.x), y=float(wp.y), z=float(wp.z) + 50.0)
        # CARLA 0.9.16: World.ground_projection(location, search_distance)
        hit = world.ground_projection(loc, 100.0)
        if hit is not None and hasattr(hit, "location"):
            zs.append(float(hit.location.z))
        else:
            zs.append(float(wp.z))
    return zs


def _neighbour_flags(map_, carla, cand: dict) -> tuple[bool, bool]:
    start = cand["start"]
    wp = map_.get_waypoint_xodr(int(cand["road_id"]), int(cand["lane_id"]), float(cand["s_start"]))
    if wp is None:
        wp = map_.get_waypoint(
            carla.Location(x=float(start["x"]), y=float(start["y"]), z=float(start["z"])),
            project_to_road=True,
        )
    if wp is None:
        return False, False
    left = wp.get_left_lane()
    right = wp.get_right_lane()
    return _same_dir_neighbour(wp, left), _same_dir_neighbour(wp, right)


def probe_map(
    map_name: str,
    l_req_m: float = DEFAULT_L_REQ_M,
    host: str = "127.0.0.1",
    port: int = 2000,
    load_timeout_s: float = 600.0,
) -> dict:
    carla = _import_carla()
    t0 = time.time()
    client = carla.Client(host, port)
    # Large maps (Town13) need a long RPC timeout for load + environment queries.
    client.set_timeout(float(load_timeout_s))
    world = client.get_world()
    current = world.get_map().name.split("/")[-1]
    if current != map_name:
        world = client.load_world(map_name)
        # give the server a moment after a heavy map load
        time.sleep(5.0)
        world = client.get_world()
    map_ = world.get_map()
    loaded_name = map_.name.split("/")[-1]
    if loaded_name != map_name:
        raise RuntimeError(f"map load mismatch: wanted {map_name}, got {loaded_name}")

    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    # GT semantic still works; cuts GPU load on Town13 tiles.
    if hasattr(settings, "no_rendering_mode"):
        settings.no_rendering_mode = True
    world.apply_settings(settings)
    _unload_heavy_layers(world, carla)

    rejected = {
        "road_mesh": 0,
        "obstacle": 0,
        "ground_height": 0,
        "neighbour": 0,
    }
    actors = []
    try:
        chains = enumerate_lane_samples(map_)
        candidates: list[dict] = []
        for chain in chains:
            candidates.extend(
                find_straight_segments(chain, l_req_m=float(l_req_m))
            )
        candidates = sort_segments(candidates)

        qualified = []
        if not candidates:
            return {
                "map": map_name,
                "l_req_m": float(l_req_m),
                "n_candidates": 0,
                "n_qualified": 0,
                "rejected": rejected,
                "segments": [],
                "wall_s": round(time.time() - t0, 3),
            }

        # Cheap filters first (neighbour + ground), then obstacles, then road mesh.
        after_neighbour: list[dict] = []
        for cand in candidates:
            has_left, has_right = _neighbour_flags(map_, carla, cand)
            cand["_has_left"] = has_left
            cand["_has_right"] = has_right
            if not (has_left or has_right):
                rejected["neighbour"] += 1
                continue
            after_neighbour.append(cand)

        after_ground: list[dict] = []
        for cand in after_neighbour:
            samples = cand.get("_samples") or []
            zs = _ground_zs(world, carla, samples, every_m=10.0)
            var = ground_height_variation_per_100m(zs, float(cand["length_m"]))
            if var > 1.0 + 1e-12:
                rejected["ground_height"] += 1
                continue
            after_ground.append(cand)

        print(
            f"qualify {map_name}: candidates={len(candidates)} "
            f"after_neighbour={len(after_neighbour)} after_ground={len(after_ground)}",
            flush=True,
        )

        raw_obstacles = _static_obstacle_objects(world, carla)
        obstacles_xy = [_obstacle_xy_extent(o) for o in raw_obstacles]
        after_obstacle: list[dict] = []
        for cand in after_ground:
            if _segment_has_obstacle(cand, obstacles_xy, DEFAULT_CORRIDOR_LATERAL_MARGIN_M):
                rejected["obstacle"] += 1
                continue
            after_obstacle.append(cand)

        # Free large obstacle list before semantic probing.
        del raw_obstacles
        del obstacles_xy

        # project_point prefilter before expensive semantic camera
        after_project: list[dict] = []
        for cand in after_obstacle:
            samples = cand.get("_samples") or []
            pref = _project_road_frac(world, carla, samples, every_m=10.0)
            if pref + 1e-12 < 0.5:
                rejected["road_mesh"] += 1
                continue
            after_project.append(cand)
        print(
            f"qualify {map_name}: after_obstacle={len(after_obstacle)} "
            f"after_project={len(after_project)}",
            flush=True,
        )

        # Town13 tiled maps: semantic-camera streaming reliably kills the 0.9.16 server.
        # Use World.project_point labels (Roads=1, RoadLines=24) every 10 m — same tags as
        # the semantic bottom-third check. Smaller maps still try the semantic camera first.
        prefer_project = map_name in {"Town13", "Town15"}
        road_mesh_method = "project_point" if prefer_project else "semantic_camera"
        if after_project:
            ego = None
            sem = None
            if not prefer_project:
                try:
                    bp_lib = world.get_blueprint_library()
                    ego_bps = bp_lib.filter("vehicle.bh.crossbike")
                    if not ego_bps:
                        ego_bps = bp_lib.filter("vehicle.tesla.model3")
                    ego_bp = ego_bps[0]
                    if ego_bp.has_attribute("role_name"):
                        ego_bp.set_attribute("role_name", "segment_probe")
                    spawn0 = map_.get_spawn_points()[0]
                    spawn0.location.z += 0.5
                    ego = world.try_spawn_actor(ego_bp, spawn0)
                    if ego is None:
                        raise RuntimeError("failed to spawn probe ego")
                    actors.append(ego)
                    if hasattr(ego, "set_simulate_physics"):
                        ego.set_simulate_physics(False)
                    sem = _attach_downward_semantic(world, carla, ego)
                    actors.append(sem)
                    world.tick()
                except Exception as exc:
                    print(
                        f"semantic camera unavailable on {map_name} ({exc}); "
                        f"using project_point Road/RoadLine labels for road_mesh",
                        flush=True,
                    )
                    road_mesh_method = "project_point"
                    for a in list(actors):
                        try:
                            if hasattr(a, "stop"):
                                a.stop()
                            a.destroy()
                        except Exception:
                            pass
                    actors.clear()
                    ego = None
                    sem = None
            else:
                print(
                    f"{map_name}: road_mesh via project_point (semantic camera unstable on tiled map)",
                    flush=True,
                )

            for i, cand in enumerate(after_project):
                samples = cand.get("_samples") or []
                if road_mesh_method == "semantic_camera" and ego is not None and sem is not None:
                    try:
                        road_frac_min = _probe_road_mesh(
                            world, carla, ego, sem, samples, every_m=10.0,
                        )
                    except Exception as exc:
                        print(
                            f"semantic camera failed ({exc}); project_point for remainder",
                            flush=True,
                        )
                        road_mesh_method = "project_point_mixed"
                        road_frac_min = _project_road_frac(
                            world, carla, samples, every_m=10.0,
                        )
                else:
                    # Recompute project frac for the record (prefilter already >= 0.5).
                    road_frac_min = _project_road_frac(
                        world, carla, samples, every_m=10.0,
                    )
                if road_frac_min + 1e-12 < 0.5:
                    rejected["road_mesh"] += 1
                else:
                    qualified.append(
                        finalize_segment_record(
                            cand,
                            has_left=bool(cand["_has_left"]),
                            has_right=bool(cand["_has_right"]),
                            road_frac_min=road_frac_min,
                        )
                    )
                if (i + 1) % 25 == 0:
                    print(
                        f"road_mesh {map_name}: {i + 1}/{len(after_project)} "
                        f"qualified={len(qualified)} rejected_road_mesh={rejected['road_mesh']} "
                        f"method={road_mesh_method}",
                        flush=True,
                    )

        qualified = sort_segments(qualified)
        return {
            "map": map_name,
            "l_req_m": float(l_req_m),
            "n_candidates": len(candidates),
            "n_qualified": len(qualified),
            "rejected": rejected,
            "road_mesh_method": road_mesh_method,
            "segments": qualified,
            "wall_s": round(time.time() - t0, 3),
        }
    finally:
        for a in list(actors):
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="CARLA map name, e.g. Town13")
    p.add_argument("--l-req", type=float, default=DEFAULT_L_REQ_M)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--load-timeout", type=float, default=600.0)
    args = p.parse_args(argv)

    try:
        report = probe_map(
            args.map,
            l_req_m=float(args.l_req),
            host=args.host,
            port=int(args.port),
            load_timeout_s=float(args.load_timeout),
        )
    except Exception as exc:
        print(f"PROBE_FAIL map={args.map}: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")

    rej = report["rejected"]
    print(
        f"map={report['map']} qualified={report['n_qualified']} "
        f"candidates={report['n_candidates']} "
        f"rejected_road_mesh={rej['road_mesh']} "
        f"rejected_obstacle={rej['obstacle']} "
        f"rejected_ground_height={rej['ground_height']} "
        f"rejected_neighbour={rej['neighbour']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
