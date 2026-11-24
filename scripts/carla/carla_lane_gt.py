"""CARLA auto lane labels for the lane student (amendment 57 step 2): lane boundaries from the CARLA map projected into capture_onc_v2 frames.

  $env:PYTHONPATH='E:/FA26AI71_Quan/envs/carla_eval_py312'
  python scripts/carla/carla_lane_gt.py --capture E:/carla_onc/capture_onc_v2 --out E:/week_runs/a57/carla_labels --overlay 40

Needs a CARLA 0.9.16 server on localhost:2000 (waits for it); only world.get_map() is queried, no actors, no ticks. Each map is loaded once.
Per sampled frame (every 10th tick = 1 Hz): ego waypoint (Driving, project_to_road); walk wp.next(1.0) 5..60 m ahead (at a fork the successor
closest to the ego heading, stop if the best two successors are within 10 degrees of each other or the best is > 30 degrees off);
left / right boundary = lane centre -/+ right_vector * lane_width / 2, kept only where that side's marking type != NONE; outer lanes (slots
0 / 3) the same for get_left_lane() / get_right_lane() (Driving only, the edge farther from the ego lane). Projection with the capture camera:
at ego + 0.8 m forward (carla_onc_protocol_v1 camera.mount_xyz_m), 1.5 m above the ground (waypoint z), pitch 3 deg down, yaw = ego yaw,
1280x720 fx = fy = 640. A boundary with < 4 projected points is absent. Then full frame -> app crop -> CULane 1640x590 (a57_label_common)
-> a73_pseudo_labels.assign_slots. Rows: a73_pseudo_labels v2 format + "source": "carla", "split": train | heldout ("val" = heldout).
Train = Town01, heldout = every other map in the capture (Town02, Town10HD). The ego pitch / roll (road slope) is ignored.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lane"))
import a57_label_common as C  # noqa: E402

MIN_AHEAD_M, MAX_AHEAD_M, STEP_M = 5.0, 60.0, 1.0
MIN_PROJ_POINTS = 4
CAM_FWD_M, CAM_H_M, CAM_PITCH_DEG = 0.8, 1.5, -3.0   # CARLA pitch < 0 = looking down
IMG_W, IMG_H, FX, FY, CX, CY = 1280, 720, 640.0, 640.0, 640.0, 360.0
TRAIN_MAPS = ("Town01",)
FORK_MAX_DEG, FORK_MARGIN_DEG = 30.0, 10.0
SAMPLE_EVERY = 10


# ---------------------------------------------------------------------------
# geometry (no CARLA needed)
# ---------------------------------------------------------------------------

def camera_pose(ego_x: float, ego_y: float, ego_yaw_deg: float, ground_z: float):
    """(camera world xyz, yaw deg, pitch deg) of the capture camera for an ego pose."""
    yaw = math.radians(ego_yaw_deg)
    return np.array([ego_x + CAM_FWD_M * math.cos(yaw), ego_y + CAM_FWD_M * math.sin(yaw), ground_z + CAM_H_M]), ego_yaw_deg, CAM_PITCH_DEG


def project_points(pts_world: np.ndarray, cam_xyz, yaw_deg: float, pitch_deg: float = CAM_PITCH_DEG):
    """CARLA world points (N, 3) -> (u, v, zc) of the pinhole camera; UE axes x forward, y right, z up, yaw clockwise from above."""
    cy_, sy_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    fwd = np.array([cp * cy_, cp * sy_, sp])
    right = np.array([-sy_, cy_, 0.0])
    up = np.array([-sp * cy_, -sp * sy_, cp])
    d = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3) - np.asarray(cam_xyz, dtype=np.float64)
    zc, xc, yc = d @ fwd, d @ right, -(d @ up)
    safe = np.where(zc > 1e-6, zc, 1.0)
    return CX + FX * xc / safe, CY + FY * yc / safe, zc


def project_boundary(pts_world, cam_xyz, yaw_deg: float, w: int = IMG_W, h: int = IMG_H, min_points: int = MIN_PROJ_POINTS):
    """Pixel polyline (M, 2) of the points in front of the camera and inside the image, None when fewer than `min_points`."""
    if len(pts_world) == 0:
        return None
    u, v, zc = project_points(np.asarray(pts_world), cam_xyz, yaw_deg)
    ok = (zc > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if int(ok.sum()) < min_points:
        return None
    return np.stack([u[ok], v[ok]], 1)


def _edge(lane: dict, sign: int):
    """(world point, marking type name) of the lane edge sign * right_vector * width / 2 (-1 left, +1 right)."""
    r = np.asarray(lane["right"], dtype=np.float64)
    return np.asarray(lane["loc"], dtype=np.float64) + sign * r * lane["width"] / 2.0, lane["rtype" if sign > 0 else "ltype"]


def boundary_world_points(steps: list[dict]) -> list[list[np.ndarray]]:
    """Per slot [outer-left, ego-left, ego-right, outer-right] the world points of the MARKED boundaries along the walk.

    steps: [{"s": arc m, "ego": lane, "left": lane | None, "right": lane | None}], lane = {"loc": xyz, "right": xyz (unit right_vector),
    "width": m, "ltype": name, "rtype": name}. A point is kept only if the marking type of that side is not NONE.
    """
    out: list[list[np.ndarray]] = [[], [], [], []]
    for st in steps:
        if not (MIN_AHEAD_M <= st["s"] <= MAX_AHEAD_M):
            continue
        ego = st["ego"]
        for slot, sign in ((1, -1), (2, +1)):
            p, t = _edge(ego, sign)
            if t != "NONE":
                out[slot].append(p)
        for slot, nb in ((0, st.get("left")), (3, st.get("right"))):
            if nb is None:
                continue
            c = np.asarray(ego["loc"], dtype=np.float64)
            (pl, tl), (pr, tr) = _edge(nb, -1), _edge(nb, +1)
            p, t = (pl, tl) if np.linalg.norm(pl - c) > np.linalg.norm(pr - c) else (pr, tr)   # the edge away from the ego lane
            if t != "NONE":
                out[slot].append(p)
    return out


def labels_for_pose(steps: list[dict], ego_xy_yaw, ground_z: float):
    """(projected boundaries in full-frame pixels [4] (None = absent), slots after assign_slots in CULane coords)."""
    cam, yaw, _ = camera_pose(ego_xy_yaw[0], ego_xy_yaw[1], ego_xy_yaw[2], ground_z)
    direct = [project_boundary(p, cam, yaw) for p in boundary_world_points(steps)]
    lanes = [d for d in direct if d is not None]
    return direct, C.slots_from_lanes(lanes, IMG_W, IMG_H)


# ---------------------------------------------------------------------------
# CARLA queries
# ---------------------------------------------------------------------------

def _lane_dict(wp) -> dict:
    rv = wp.transform.get_right_vector()
    loc = wp.transform.location
    lm, rm = wp.left_lane_marking, wp.right_lane_marking
    return {"loc": [loc.x, loc.y, loc.z], "right": [rv.x, rv.y, rv.z], "width": float(wp.lane_width),
            "ltype": "NONE" if lm is None else str(lm.type), "rtype": "NONE" if rm is None else str(rm.type)}


def _neighbour(carla, wp):
    return wp if wp is not None and wp.lane_type == carla.LaneType.Driving else None


def _yaw_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def walk_ahead(carla, wp0, ego_yaw_deg: float):
    """(steps, stop reason | None): ego lane + neighbours every STEP_M up to MAX_AHEAD_M along the branch closest to the ego heading."""
    steps, wp, s, stop = [], wp0, 0.0, None
    while s <= MAX_AHEAD_M + 1e-6:
        lw, rw = _neighbour(carla, wp.get_left_lane()), _neighbour(carla, wp.get_right_lane())
        steps.append({"s": s, "ego": _lane_dict(wp), "left": None if lw is None else _lane_dict(lw),
                      "right": None if rw is None else _lane_dict(rw)})
        nxt = wp.next(STEP_M)
        if not nxt:
            stop = "road_end"
            break
        if len(nxt) > 1:
            d = sorted((_yaw_diff(n.transform.rotation.yaw, ego_yaw_deg), i) for i, n in enumerate(nxt))
            if d[0][0] > FORK_MAX_DEG or d[1][0] - d[0][0] < FORK_MARGIN_DEG:
                stop = "ambiguous_fork"
                break
            wp = nxt[d[0][1]]
        else:
            wp = nxt[0]
        s += STEP_M
    return steps, stop


def connect(host: str, port: int, wait_s: float = 300.0):
    import carla
    t0 = time.time()
    while True:
        try:
            client = carla.Client(host, port)
            client.set_timeout(10.0)
            client.get_server_version()
            client.set_timeout(180.0)
            return carla, client
        except RuntimeError as e:
            if time.time() - t0 > wait_s:
                raise
            print("waiting for the CARLA server:", str(e)[:80], flush=True)
            time.sleep(5)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def ignore_flags(slots) -> list[bool]:
    """Amendment 57 label QC: an absent slot (marking NONE, < 4 projected points, no neighbour lane) is ignored for the whole slot
    (v2 "ignore" field, loss skipped) instead of being taught as exist = 0, because a missing CARLA boundary is a map-marking fact,
    not evidence that the real road has no line there."""
    return [s is None for s in slots]


def split_of(map_name: str) -> str:
    return "train" if map_name in TRAIN_MAPS else "heldout"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--capture", type=Path, default=Path("E:/carla_onc/capture_onc_v2"))
    ap.add_argument("--out", type=Path, default=Path("E:/week_runs/a57/carla_labels"))
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--overlay", type=int, default=0, help="N random train frames drawn on the full frame -> <out>/overlay/")
    ap.add_argument("--limit-episodes", type=int, default=0)
    a = ap.parse_args(argv)
    import cv2
    t0 = time.time()
    carla, client = connect(a.host, a.port)
    eps = [json.loads(l) for l in (a.capture / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit_episodes:
        eps = eps[: a.limit_episodes]
    by_map: dict[str, list[dict]] = {}
    for e in eps:
        by_map.setdefault(e["params"]["map"], []).append(e)
    a.out.mkdir(parents=True, exist_ok=True)
    pool = []
    frames, presence, skipped, stops, fewer = Counter(), {}, Counter(), Counter(), Counter()
    ignored: dict[str, list[int]] = {}
    with open(a.out / "labels.jsonl", "w", encoding="utf-8") as fo:
        for map_name, mep in by_map.items():
            print("load_world", map_name, flush=True)
            world = client.load_world(map_name)
            cmap = world.get_map()
            split = split_of(map_name)
            for e in mep:
                ep = e["episode"]
                actors = (a.capture / "actors" / f"{ep}.jsonl").read_text(encoding="utf-8").splitlines()
                for tick in range(0, len(actors), SAMPLE_EVERY):
                    jpg = a.capture / "frames" / ep / f"{tick:06d}.jpg"
                    ego = next((x for x in json.loads(actors[tick])["actors"] if x.get("ego")), None)
                    if ego is None or not jpg.exists():
                        skipped["no_ego_or_frame"] += 1
                        continue
                    wp0 = cmap.get_waypoint(carla.Location(x=ego["x"], y=ego["y"], z=0.0), project_to_road=True,
                                            lane_type=carla.LaneType.Driving)
                    if wp0 is None or _yaw_diff(wp0.transform.rotation.yaw, ego["yaw_deg"]) > 90.0:
                        skipped["no_waypoint_or_wrong_direction"] += 1
                        continue
                    steps, stop = walk_ahead(carla, wp0, ego["yaw_deg"])
                    if stop:
                        stops[stop] += 1
                    direct, slots = labels_for_pose(steps, (ego["x"], ego["y"], ego["yaw_deg"]), wp0.transform.location.z)
                    img = cv2.imread(str(jpg))
                    if img is None or img.shape[:2] != (IMG_H, IMG_W):
                        skipped["bad_image"] += 1
                        continue
                    rel = f"img/{split}/{ep}/{tick:06d}.jpg"
                    C.write_image(a.out / rel, C.lane_input(img))
                    ignore = ignore_flags(slots)
                    fo.write(C.row_json(rel, ep, tick * 100, slots, "carla", val=(split == "heldout"), ignore=ignore, split=split,
                                        scenario=e["scenario"], map=map_name, weather=e["weather"], walk_stop=stop) + "\n")
                    frames[(split, e["scenario"])] += 1
                    p = presence.setdefault(split, [0] * C.N_SLOTS)
                    ig = ignored.setdefault(split, [0] * C.N_SLOTS)
                    for i, s in enumerate(slots):
                        p[i] += s is not None
                        ig[i] += ignore[i]
                    fewer[split] += sum(d is not None for d in direct) != sum(s is not None for s in slots)
                    if split == "train":
                        pool.append((str(jpg), slots, rel))
    n_split = Counter()
    for (sp, _), n in frames.items():
        n_split[sp] += n
    n_overlay = min(a.overlay, len(pool))
    if n_overlay:
        od = a.out / "overlay"
        od.mkdir(parents=True, exist_ok=True)
        for jpg, slots, rel in random.Random(57).sample(pool, n_overlay):
            cv2.imwrite(str(od / rel.split("img/train/")[1].replace("/", "__")), C.draw_overlay(cv2.imread(jpg), slots))
    summary = {"frames_per_split": dict(n_split), "frames_per_split_scenario": {f"{k[0]}/{k[1]}": v for k, v in sorted(frames.items())},
               "slot_presence_rate": {sp: [round(c / n_split[sp], 4) for c in p] for sp, p in presence.items()},
               "slot_presence_counts": presence, "slot_ignored_counts": ignored,
               "slot_ignored_rate": {sp: [round(c / n_split[sp], 4) for c in p] for sp, p in ignored.items()}, "rows_where_assign_slots_dropped_a_lane": dict(fewer),
               "walk_stops": dict(stops), "skipped": dict(skipped), "episodes": len(eps), "sample_every_ticks": SAMPLE_EVERY,
               "train_maps": list(TRAIN_MAPS), "overlay_frames": n_overlay, "wall_s": round(time.time() - t0, 1)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
