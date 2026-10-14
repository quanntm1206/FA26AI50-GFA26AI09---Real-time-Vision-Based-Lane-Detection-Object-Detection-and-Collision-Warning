"""Town06 H4 v2 live mesh probe: curve lanes with semantic Road/RoadLine gates.

Lazy-imports CARLA so --help works offline. Claude runs this against a live server.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from h4v2_lib import (  # noqa: E402
    MIN_LENGTH_M,
    MIN_YAW_CHANGE_45M_DEG,
    ONBOARD_CAMERA,
    ROAD_TAG,
    ROADLINE_TAG,
    STATIONS_M,
    VEHICLE_Z_LIFT_M,
    choose_routes,
    filter_curve_candidates,
    road_frac_bottom_third,
    roadline_pixels_lower_half,
    station_passes,
    yaw_delta_deg,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Probe Town06 curve routes for rendered Road/RoadLine mesh (H4 v2)."
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "route_probe_town06_v2.json",
        help="JSON output path (all candidates + chosen routes)",
    )
    ap.add_argument(
        "--thumbnail-dir",
        type=Path,
        default=None,
        help="Optional dir for 1 RGB thumbnail per chosen route",
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    # v1 tight curves (yaw >= 30 deg / 45 m) only have paint decals on grass in Town06 (no road mesh, verified
    # visually 2026-10-14) -> allow gentler curves; still metadata-only selection before any model run
    ap.add_argument("--min-yaw-deg", type=float, default=30.0, help="min yaw change over the first 45 m")
    return ap


def _marking_name(mk) -> str:
    try:
        return str(mk.type).split(".")[-1]
    except Exception:
        return "None"


def _lane_length_m(wp0, max_m: float = 500.0) -> float:
    dist = 0.0
    cur = wp0
    road_id = wp0.road_id
    lane_id = wp0.lane_id
    while dist < max_m:
        nxt = cur.next(2.0)
        if not nxt:
            break
        n = nxt[0]
        if n.road_id != road_id or n.lane_id != lane_id:
            break
        dist += n.transform.location.distance(cur.transform.location)
        cur = n
    return dist


def _yaw_change_45m(wp0) -> float | None:
    try:
        a = wp0.transform.rotation.yaw
        nxt = wp0.next(45.0)
        if not nxt:
            return None
        b = nxt[0].transform.rotation.yaw
        return yaw_delta_deg(a, b)
    except Exception:
        return None


def _enumerate_candidates(carla_map, min_yaw_deg: float = 30.0) -> list[dict]:
    rows = []
    seen = set()
    for start, _end in carla_map.get_topology():
        if start.is_junction:
            continue
        if not str(start.lane_type).endswith("Driving"):
            continue
        key = (start.road_id, start.lane_id)
        if key in seen:
            continue
        try:
            wp0 = carla_map.get_waypoint_xodr(start.road_id, start.lane_id, 0.0)
        except Exception:
            wp0 = start
        if wp0 is None:
            continue
        if not str(wp0.lane_type).endswith("Driving"):
            continue
        seen.add(key)
        length_m = _lane_length_m(wp0)
        yaw = _yaw_change_45m(wp0)
        if yaw is None:
            continue
        rows.append(
            {
                "road_id": int(wp0.road_id),
                "lane_id": int(wp0.lane_id),
                "length_m": round(length_m, 1),
                "yaw_change_45m_deg": round(yaw, 1),
                "left": _marking_name(wp0.left_lane_marking),
                "right": _marking_name(wp0.right_lane_marking),
                "markings_exist": (
                    _marking_name(wp0.left_lane_marking) not in ("None", "Other")
                    or _marking_name(wp0.right_lane_marking) not in ("None", "Other")
                ),
            }
        )
    return filter_curve_candidates(rows, min_yaw_deg=min_yaw_deg)


def _world_camera_transform(carla, wp):
    vehicle_tf = carla.Transform(
        carla.Location(
            x=wp.transform.location.x,
            y=wp.transform.location.y,
            z=wp.transform.location.z + VEHICLE_Z_LIFT_M,
        ),
        wp.transform.rotation,
    )
    # carla.Transform has no composition operator: map the mount offset with Transform.transform()
    loc = vehicle_tf.transform(
        carla.Location(x=ONBOARD_CAMERA["x"], y=ONBOARD_CAMERA["y"], z=ONBOARD_CAMERA["z"])
    )
    rot = carla.Rotation(
        pitch=wp.transform.rotation.pitch + ONBOARD_CAMERA["pitch"],
        yaw=wp.transform.rotation.yaw,
        roll=wp.transform.rotation.roll,
    )
    return carla.Transform(loc, rot)


def _get_image(q: Queue, frame: int, timeout: float = 30.0):
    while True:
        im = q.get(timeout=timeout)
        if im.frame >= frame:
            return im


def _write_bmp_bgr(path: Path, bgr, width: int, height: int) -> None:
    """Write 24-bit BMP without third-party deps (optional thumbnail)."""
    row = (width * 3 + 3) & ~3
    payload = bytearray()
    for y in range(height - 1, -1, -1):
        for x in range(width):
            b, g, r = int(bgr[y, x, 0]), int(bgr[y, x, 1]), int(bgr[y, x, 2])
            payload.extend((b, g, r))
        payload.extend(b"\x00" * (row - width * 3))
    header = struct.pack("<2sIHHI", b"BM", 14 + 40 + len(payload), 0, 0, 14 + 40)
    dib = struct.pack(
        "<IiiHHIIiiII", 40, width, height, 1, 24, 0, len(payload), 2835, 2835, 0, 0
    )
    path.write_bytes(header + dib + payload)


def _load_town06(client, carla):
    errors = []
    for name in ("Town06", "Town06_Opt"):
        try:
            world = client.load_world(name)
            if name.endswith("_Opt") and hasattr(carla, "MapLayer"):
                try:
                    world.load_map_layer(carla.MapLayer.All)
                except Exception as exc:
                    errors.append(f"{name}: load_map_layer: {exc}")
            return world, name, errors
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("failed to load Town06 / Town06_Opt: " + "; ".join(errors))


def run_probe(args) -> dict:
    import numpy as np
    import carla  # lazy: not required for --help

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world, map_name, load_notes = _load_town06(client, carla)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    cmap = world.get_map()
    candidates = _enumerate_candidates(cmap, min_yaw_deg=args.min_yaw_deg)
    lib = world.get_blueprint_library()
    oc = ONBOARD_CAMERA
    probed = []
    try:
        for cand in candidates:
            stations = []
            thumb_rgb = None
            for s in STATIONS_M:
                wp = cmap.get_waypoint_xodr(cand["road_id"], cand["lane_id"], float(s))
                if wp is None:
                    stations.append(
                        {
                            "s": s,
                            "road_frac_bottom_third": 0.0,
                            "roadline_pixels_lower_half": 0,
                            "left": None,
                            "right": None,
                            "error": "NO_WAYPOINT",
                            "pass": False,
                        }
                    )
                    continue
                tf = _world_camera_transform(carla, wp)
                sensors = []
                qs = {}
                try:
                    for name, bpid in (
                        ("rgb", "sensor.camera.rgb"),
                        ("sem", "sensor.camera.semantic_segmentation"),
                    ):
                        bp = lib.find(bpid)
                        bp.set_attribute("image_size_x", str(int(oc["width"])))
                        bp.set_attribute("image_size_y", str(int(oc["height"])))
                        bp.set_attribute("fov", str(oc["fov_deg"]))
                        sen = world.spawn_actor(bp, tf)
                        q: Queue = Queue()
                        sen.listen(q.put)
                        sensors.append(sen)
                        qs[name] = q
                    for _ in range(5):
                        world.tick()
                    frame = world.tick()
                    imgs = {}
                    for name, q in qs.items():
                        im = _get_image(q, frame)
                        arr = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(
                            (im.height, im.width, 4)
                        )
                        imgs[name] = arr
                    tags = imgs["sem"][:, :, 2]
                    rf = road_frac_bottom_third(tags, ROAD_TAG)
                    rl = roadline_pixels_lower_half(tags, ROADLINE_TAG)
                    stations.append(
                        {
                            "s": s,
                            "road_frac_bottom_third": round(rf, 4),
                            "roadline_pixels_lower_half": int(rl),
                            "left": _marking_name(wp.left_lane_marking),
                            "right": _marking_name(wp.right_lane_marking),
                            "markings_exist": (
                                _marking_name(wp.left_lane_marking) not in ("None", "Other")
                                or _marking_name(wp.right_lane_marking)
                                not in ("None", "Other")
                            ),
                            "pass": station_passes(rf, rl),
                        }
                    )
                    if s == STATIONS_M[0]:
                        thumb_rgb = imgs["rgb"][:, :, :3].copy()
                finally:
                    for sen in sensors:
                        try:
                            sen.stop()
                        except Exception:
                            pass
                        try:
                            sen.destroy()
                        except Exception:
                            pass
            item = dict(cand)
            item["name"] = "t6road%d" % cand["road_id"]
            item["stations"] = stations
            item["pass_mesh"] = all(st.get("pass") for st in stations) and len(
                stations
            ) == len(STATIONS_M)
            item["_thumb"] = thumb_rgb
            probed.append(item)
    finally:
        world.apply_settings(original)

    chosen = choose_routes(probed)
    thumb_paths = []
    if args.thumbnail_dir is not None:
        args.thumbnail_dir.mkdir(parents=True, exist_ok=True)
        by_key = {(c["road_id"], c["lane_id"]): c for c in probed}
        for ch in chosen:
            src = by_key.get((ch["road_id"], ch["lane_id"]))
            if not src or src.get("_thumb") is None:
                continue
            path = args.thumbnail_dir / ("thumb_%s_l%s.bmp" % (ch["name"], ch["lane_id"]))
            _write_bmp_bgr(path, src["_thumb"], int(oc["width"]), int(oc["height"]))
            thumb_paths.append(str(path))
            print("thumbnail:", path)

    for c in probed:
        c.pop("_thumb", None)

    out = {
        "schema": "quan-rv3-h4v2-town06-route-probe-v2",
        "map": map_name,
        "map_load_notes": load_notes,
        "rule": (
            "driving lanes (+/- ids), length>=%sm, yaw_change_45m>=%sdeg; "
            "mesh gate Road frac>=0.9 bottom-third and RoadLine pixels>=500 "
            "lower-half at s=%s"
            % (MIN_LENGTH_M, args.min_yaw_deg, list(STATIONS_M))
        ),
        "capture_mount": dict(ONBOARD_CAMERA),
        "candidates": probed,
        "chosen": chosen,
        "thumbnails": thumb_paths,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "map": map_name,
                "n_candidates": len(probed),
                "n_chosen": len(chosen),
                "out": str(args.out),
            },
            indent=1,
        )
    )
    return out


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    run_probe(args)


if __name__ == "__main__":
    main()
