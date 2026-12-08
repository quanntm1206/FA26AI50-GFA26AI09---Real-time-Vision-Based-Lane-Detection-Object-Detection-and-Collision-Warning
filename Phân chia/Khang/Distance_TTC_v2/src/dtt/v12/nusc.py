"""v12 part A: nuScenes CAM_FRONT ground truth for the external test (KITTI -> nuScenes) of distance and TTC.

No nuscenes-devkit dependency at run time (the devkit is only used once to read the official split lists and as the
reference converter, `nuscenes/scripts/export_kitti.py`, see protocols/v12_nusc_scenes.json). Pure numpy + scipy.

Frames: global (z up) -> ego (x fwd, y left, z up) -> camera (x right, y down, z forward, OpenCV).
Box corner order and conventions follow nuscenes.utils.data_classes.Box (size = (w, l, h), x of the box frame = length).

GT distances (all camera-frame Z, metres):
  z_center  Z of the 3D box centre (the protocol of Li et al. 2022 / DistFormer Table 2 via export_kitti.py).
  df_exact  DistFormer-style: LiDAR points inside the 3D box (convex hull of the 8 corners), ascending height (global z),
            index int(0.1*N), camera Z of that point; DF_EMPTY (-1) when the box holds no point.
  z_near    Z of the nearest box corner (= min over the box, Z is linear): the near face.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..v11.gt_lidar import DF_EMPTY, df_points_in_hull

CAM = "CAM_FRONT"
LIDAR = "LIDAR_TOP"
PCT = 0.1  # DistFormer: index int(0.1*N) in the height-sorted in-box points
Z_CLIP = 0.1  # B5: near-plane (m) used to clip box edges before projection
V_APPROACH_MIN = 0.5  # B5: min closing speed (m/s) for which a TTC is defined
FIT_HALF_WINDOW = (
    2  # B5: keyframes on each side used by the local smoothing (2 Hz -> +-1 s)
)
MOVING_SPEED = (
    1.0  # B5: object ground speed (m/s) above which an instance counts as moving
)

# nuScenes category -> (KITTI-like class, nuScenes detection-challenge name). Documented in protocols/v12_nusc_scenes.json.
# KITTI has Car/Van/Truck/Pedestrian/Person_sitting/Cyclist/Tram/Misc; nuScenes has no Van or Tram (vans/SUVs are vehicle.car).
KITTI_LIKE = {
    "vehicle.car": ("Car", "car"),
    "vehicle.truck": ("Truck", "truck"),
    "vehicle.bus.bendy": ("Bus", "bus"),
    "vehicle.bus.rigid": ("Bus", "bus"),
    "vehicle.trailer": ("Trailer", "trailer"),
    "vehicle.construction": ("ConstrVeh", "construction_vehicle"),
    "human.pedestrian.adult": ("Pedestrian", "pedestrian"),
    "human.pedestrian.child": ("Pedestrian", "pedestrian"),
    "human.pedestrian.construction_worker": ("Pedestrian", "pedestrian"),
    "human.pedestrian.police_officer": ("Pedestrian", "pedestrian"),
    "vehicle.bicycle": ("Cyclist", "bicycle"),
    "vehicle.motorcycle": ("Cyclist", "motorcycle"),
    "movable_object.barrier": ("Other", "barrier"),
    "movable_object.trafficcone": ("Other", "traffic_cone"),
}
DISTFORMER_CLASSES = ("Car", "Pedestrian", "Cyclist")


def kitti_like(category: str):
    """(KITTI-like class, nuScenes detection name or '')."""
    return KITTI_LIKE.get(category, ("Other", ""))


# ------------------------------------------------------------------ geometry
def quat_to_rot(q) -> np.ndarray:
    """(w,x,y,z) unit quaternion -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def make_T(translation, rotation) -> np.ndarray:
    """4x4 transform 'child -> parent' of a nuScenes (translation, rotation quaternion) record."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(rotation)
    T[:3, 3] = translation
    return T


def inv_T(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def apply_T(T, pts) -> np.ndarray:
    p = np.asarray(pts, float)
    return p @ T[:3, :3].T + T[:3, 3]


def box_corners(center, wlh, rotation) -> np.ndarray:
    """(8,3) corners of an oriented box in the frame of `center`/`rotation` (devkit Box.corners() order:
    0-3 front face (x=+l/2) top-left..., 4-7 rear face)."""
    w, l, h = wlh
    x = l / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1])
    y = w / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z = h / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    return (quat_to_rot(rotation) @ np.vstack([x, y, z])).T + np.asarray(center, float)


_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def _clip_edges_near(corners_cam, z_clip=Z_CLIP) -> np.ndarray:
    """Points of the box that satisfy Z >= z_clip: the corners in front plus the intersections of the 12 edges with the plane."""
    c = np.asarray(corners_cam, float)
    pts = [p for p in c if p[2] >= z_clip]
    for a, b in _EDGES:
        za, zb = c[a, 2] - z_clip, c[b, 2] - z_clip
        if za * zb < 0:
            pts.append(c[a] + (c[b] - c[a]) * (za / (za - zb)))
    return np.array(pts).reshape(-1, 3)


def project_box(corners_cam, K, imsize) -> dict:
    """Tight 2D box of the 3D box (edges clipped at the near plane), clipped to the image.

    Returns dict(ok, ux1..uy2 = unclipped, x1..y2 = clipped, trunc = 1 - clipped_area/unclipped_area, n_front = corners with Z>0).
    Unlike export_kitti.py (drops corners behind the camera), partially-behind boxes are clipped geometrically."""
    W, H = imsize
    pts = _clip_edges_near(corners_cam)
    n_front = int((np.asarray(corners_cam)[:, 2] > 0).sum())
    if len(pts) == 0:
        return dict(ok=False, n_front=n_front)
    uv = (np.asarray(K, float) @ pts.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    ux1, uy1, ux2, uy2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    x1, y1, x2, y2 = (
        max(ux1, 0.0),
        max(uy1, 0.0),
        min(ux2, float(W)),
        min(uy2, float(H)),
    )
    ua = (ux2 - ux1) * (uy2 - uy1)
    if x2 <= x1 or y2 <= y1 or ua <= 0:
        return dict(ok=False, n_front=n_front, ux1=ux1, uy1=uy1, ux2=ux2, uy2=uy2)
    trunc = float(np.clip(1.0 - (x2 - x1) * (y2 - y1) / ua, 0.0, 1.0))
    return dict(
        ok=True,
        ux1=ux1,
        uy1=uy1,
        ux2=ux2,
        uy2=uy2,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        trunc=trunc,
        n_front=n_front,
    )


def gt_distformer(pts_w, corners_w, T_cam_from_w, pct: float = PCT):
    """(Z, n): DistFormer-style GT of one box. pts_w (N,>=3) and corners_w (8,3) in the SAME world frame (z up);
    in-box = convex hull of the corners (as dtt.v11.gt_lidar.df_points_in_hull); ascending world z; index int(pct*n);
    Z = camera Z of that point; (DF_EMPTY, 0) if the box holds no point."""
    pts = np.asarray(pts_w)[:, :3]
    try:
        flag = df_points_in_hull(pts, np.asarray(corners_w, float))
    except Exception:  # degenerate hull (qhull)
        return DF_EMPTY, 0
    inb = pts[flag]
    if len(inb) == 0:
        return DF_EMPTY, 0
    inb = inb[inb[:, 2].argsort()]
    k = int(pct * len(inb))
    return float(apply_T(T_cam_from_w, inb[k : k + 1])[0, 2]), int(len(inb))


def horizon_row(K, R_cam_from_ego) -> float:
    """Image row (at u=cx) where the ground plane (ego xy-plane) meets infinity. NaN if the camera looks along the plane normal."""
    n = np.asarray(R_cam_from_ego, float) @ np.array(
        [0.0, 0.0, 1.0]
    )  # ground normal in camera coords
    if abs(n[1]) < 1e-9:
        return float("nan")
    fy, cy = K[1, 1], K[1, 2]
    return float(cy - fy * n[2] / n[1])


# ------------------------------------------------------------------ TTC from a track
def smooth_track(ts, zs, i0, half=FIT_HALF_WINDOW):
    """Local least-squares fit of Z(t) around index i0 over indices i0-half..i0+half (consecutive keyframes only).
    Quadratic when >=5 points, linear for 3-4, nothing below 3. Returns (z_s, dzdt, n, deg) at t[i0]."""
    lo, hi = max(0, i0 - half), min(len(ts), i0 + half + 1)
    t = np.asarray(ts[lo:hi], float) - ts[i0]
    z = np.asarray(zs[lo:hi], float)
    n = len(t)
    if n < 3:
        return float("nan"), float("nan"), n, 0
    deg = 2 if n >= 5 else 1
    c = np.polyfit(t, z, deg)  # highest power first
    return float(c[-1]), float(c[-2]), n, deg


def ttc_from(z, dzdt, vmin=V_APPROACH_MIN) -> float:
    """Z / closing speed for an approaching object (closing speed >= vmin), else NaN."""
    if not np.isfinite(z) or not np.isfinite(dzdt) or -dzdt < vmin or z <= 0:
        return float("nan")
    return float(z / -dzdt)


# ------------------------------------------------------------------ metadata (read once, slimmed for the on-disk scenes)
def _load(root: Path, name: str):
    with open(Path(root) / "v1.0-trainval" / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def available_scenes(root, scene_names) -> dict:
    """{scene name: scene record} for scenes whose CAM_FRONT keyframes ALL exist on disk (existence-based)."""
    root = Path(root)
    scene = {s["name"]: s for s in _load(root, "scene")}
    sample = _load(root, "sample")
    sd = _load(root, "sample_data")
    by_sample = {}
    for d in sd:
        if d["is_key_frame"] and d["filename"].startswith(f"samples/{CAM}/"):
            by_sample[d["sample_token"]] = d["filename"]
    per_scene = {}
    for s in sample:
        per_scene.setdefault(s["scene_token"], []).append(s["token"])
    out = {}
    for n in scene_names:
        sc = scene.get(n)
        if sc is None:
            continue
        toks = per_scene.get(sc["token"], [])
        if toks and all(
            t in by_sample and (root / by_sample[t]).exists() for t in toks
        ):
            out[n] = sc
    return out


def build_slim(root, scene_names, can_bus_dir=None) -> dict:
    """Read the full trainval tables once and keep only what the given scenes need. JSON-serialisable."""
    root = Path(root)
    scene_names = list(scene_names)
    scene_all = {s["name"]: s for s in _load(root, "scene")}
    log = {x["token"]: x for x in _load(root, "log")}
    sc_tok = {scene_all[n]["token"]: n for n in scene_names}
    sample = [s for s in _load(root, "sample") if s["scene_token"] in sc_tok]
    sample_by = {s["token"]: s for s in sample}
    cat = {c["token"]: c["name"] for c in _load(root, "category")}
    att = {a["token"]: a["name"] for a in _load(root, "attribute")}
    inst = {i["token"]: cat[i["category_token"]] for i in _load(root, "instance")}
    sd_all = _load(root, "sample_data")
    keep_sd, need_pose, need_cal = {}, set(), set()
    for d in sd_all:
        fn = d["filename"]
        if d["sample_token"] not in sample_by:
            continue
        if (
            fn.startswith(f"samples/{CAM}/")
            or fn.startswith(f"sweeps/{CAM}/")
            or fn.startswith(f"samples/{LIDAR}/")
        ):
            keep_sd[d["token"]] = dict(
                file=fn,
                ts=d["timestamp"],
                key=bool(d["is_key_frame"]),
                sample=d["sample_token"],
                pose=d["ego_pose_token"],
                cal=d["calibrated_sensor_token"],
                w=d.get("width"),
                h=d.get("height"),
                prev=d["prev"],
                next=d["next"],
            )
            need_pose.add(d["ego_pose_token"])
            need_cal.add(d["calibrated_sensor_token"])
    del sd_all
    poses = {
        p["token"]: dict(t=p["translation"], r=p["rotation"], ts=p["timestamp"])
        for p in _load(root, "ego_pose")
        if p["token"] in need_pose
    }
    cals = {
        c["token"]: dict(t=c["translation"], r=c["rotation"], K=c["camera_intrinsic"])
        for c in _load(root, "calibrated_sensor")
        if c["token"] in need_cal
    }
    anns = {}
    for a in _load(root, "sample_annotation"):
        if a["sample_token"] in sample_by:
            anns[a["token"]] = dict(
                sample=a["sample_token"],
                inst=a["instance_token"],
                cat=inst[a["instance_token"]],
                vis=a["visibility_token"],
                attrs=[att[x] for x in a["attribute_tokens"]],
                t=a["translation"],
                size=a["size"],
                r=a["rotation"],
                nlid=a["num_lidar_pts"],
                nrad=a["num_radar_pts"],
            )
    scenes = {}
    for n in scene_names:
        sc = scene_all[n]
        toks, t = [], sc["first_sample_token"]
        while t:
            toks.append(t)
            t = sample_by[t]["next"]
        scenes[n] = dict(
            token=sc["token"],
            log=log[sc["log_token"]]["logfile"],
            location=log[sc["log_token"]]["location"],
            samples=toks,
        )
    samples = {}
    for s in sample:
        samples[s["token"]] = dict(
            scene=sc_tok[s["scene_token"]],
            ts=s["timestamp"],
            anns=[],
            prev=s["prev"],
            next=s["next"],
        )
    for at, a in anns.items():                      # sample.json has no 'anns' list (the devkit builds it)
        samples[a["sample"]]["anns"].append(at)
    sd_of = {}
    for tok, d in keep_sd.items():
        if d["key"]:
            kind = "cam" if d["file"].startswith(f"samples/{CAM}/") else "lid"
            sd_of.setdefault(d["sample"], {})[kind] = tok
    for s, v in sd_of.items():
        samples[s].update(cam_sd=v.get("cam"), lid_sd=v.get("lid"))
    sweeps = {n: [] for n in scene_names}
    for tok, d in keep_sd.items():
        if not d["key"] and d["file"].startswith(f"sweeps/{CAM}/"):
            sweeps[samples[d["sample"]]["scene"]].append(tok)
    for n in sweeps:
        sweeps[n].sort(key=lambda t: keep_sd[t]["ts"])
    return dict(
        scenes=scenes,
        samples=samples,
        sd=keep_sd,
        poses=poses,
        cals=cals,
        anns=anns,
        sweeps=sweeps,
    )


class Meta:
    """Thin accessor over the slim metadata dict."""

    def __init__(self, slim: dict, root):
        self.d = slim
        self.root = Path(root)

    def T_ego_from_sd(self, sd_tok):
        """(4x4 global<-ego, 4x4 ego<-sensor) of a sample_data."""
        s = self.d["sd"][sd_tok]
        p, c = self.d["poses"][s["pose"]], self.d["cals"][s["cal"]]
        return make_T(p["t"], p["r"]), make_T(c["t"], c["r"])

    def T_cam_from_global(self, sd_tok):
        g_e, e_c = self.T_ego_from_sd(sd_tok)
        return inv_T(g_e @ e_c)

    def K(self, sd_tok) -> np.ndarray:
        return np.array(self.d["cals"][self.d["sd"][sd_tok]["cal"]]["K"], float)


def read_lidar(path) -> np.ndarray:
    """(N,5) float32: x y z intensity ring (sensor frame)."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 5)


# ------------------------------------------------------------------ per-keyframe GT rows
def keyframe_rows(meta: Meta, sample_token: str, split: str, with_lidar=True) -> list:
    """One dict per annotation of the keyframe that projects into CAM_FRONT (see module doc for the three GT distances)."""
    S = meta.d["samples"][sample_token]
    cam, lid = S["cam_sd"], S["lid_sd"]
    scd = meta.d["sd"][cam]
    K = meta.K(cam)
    imsize = (int(scd["w"] or 1600), int(scd["h"] or 900))
    T_cam_w = meta.T_cam_from_global(cam)  # camera time
    g_e_c, e_c_c = meta.T_ego_from_sd(cam)
    R_cam_ego = inv_T(e_c_c)[:3, :3]
    hrow = horizon_row(K, R_cam_ego)
    cam_h = float(meta.d["cals"][scd["cal"]]["t"][2])
    T_cam_w_lt = None
    pts_w = None
    if with_lidar and lid:
        lsd = meta.d["sd"][lid]
        g_e, e_l = meta.T_ego_from_sd(lid)
        pts_w = apply_T(g_e @ e_l, read_lidar(meta.root / lsd["file"])[:, :3])
        T_cam_w_lt = inv_T(
            g_e @ e_c_c
        )  # export_kitti convention: LiDAR-time ego pose + camera extrinsics
    rows = []
    for at in S["anns"]:
        a = meta.d["anns"][at]
        cw = box_corners(
            a["t"], a["size"], a["r"]
        )  # world corners (annotation = LiDAR time)
        cc = apply_T(T_cam_w, cw)
        pj = project_box(cc, K, imsize)
        if not pj["ok"]:
            continue
        kcls, det = kitti_like(a["cat"])
        zc = float(apply_T(T_cam_w, np.array([a["t"]]))[0, 2])
        zc_lt = (
            float(apply_T(T_cam_w_lt, np.array([a["t"]]))[0, 2])
            if T_cam_w_lt is not None
            else float("nan")
        )
        if pts_w is not None:
            dfz, dfn = gt_distformer(pts_w, cw, T_cam_w)
        else:
            dfz, dfn = DF_EMPTY, 0
        rows.append(
            dict(
                ann_token=at,
                instance_token=a["inst"],
                sample_token=sample_token,
                scene=S["scene"],
                split=split,
                timestamp=S["ts"],
                cam_timestamp=scd["ts"],
                image=scd["file"],
                lidar=meta.d["sd"][lid]["file"] if lid else "",
                fx=K[0, 0],
                fy=K[1, 1],
                cx=K[0, 2],
                cy=K[1, 2],
                img_w=imsize[0],
                img_h=imsize[1],
                category=a["cat"],
                kitti_cls=kcls,
                det10=det,
                attrs="|".join(a["attrs"]),
                visibility=a["vis"],
                num_lidar_pts=a["nlid"],
                num_radar_pts=a["nrad"],
                x1=pj["x1"],
                y1=pj["y1"],
                x2=pj["x2"],
                y2=pj["y2"],
                ux1=pj["ux1"],
                uy1=pj["uy1"],
                ux2=pj["ux2"],
                uy2=pj["uy2"],
                trunc=pj["trunc"],
                n_corners_front=pj["n_front"],
                w=a["size"][0],
                l=a["size"][1],
                h=a["size"][2],
                yaw_cam=float(
                    -np.arctan2(
                        (T_cam_w[:3, :3] @ quat_to_rot(a["r"]))[2, 0],
                        (T_cam_w[:3, :3] @ quat_to_rot(a["r"]))[0, 0],
                    )
                ),
                z_center=zc,
                z_center_lidartime=zc_lt,
                df_exact=dfz,
                n_pts_box=dfn,
                z_near=float(cc[:, 2].min()),
                x_center=float(apply_T(T_cam_w, np.array([a["t"]]))[0, 0]),
                cam_height=cam_h,
                horizon_row=hrow,
            )
        )
    return rows


def _speed_tables(can_bus_dir, scene_name):
    """(utime_pose, vel_norm), (utime_vm, speed m/s) of a scene from can_bus, or (None, None)."""
    d = Path(can_bus_dir)
    out = []
    for kind, key in (("pose", "vel"), ("vehicle_monitor", "vehicle_speed")):
        p = d / f"{scene_name}_{kind}.json"
        if not p.exists():
            out.append(None)
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        u = np.array([x["utime"] for x in r], float)
        v = np.array(
            [np.linalg.norm(x[key]) if kind == "pose" else x[key] / 3.6 for x in r],
            float,
        )
        o = np.argsort(u)
        out.append((u[o], v[o]))
    return out


def ego_speeds(meta: Meta, scene_name, can_bus_dir) -> dict:
    """{sample_token: dict(ego_speed_pose, ego_speed_vm, ego_speed_diff)} at keyframe times (m/s; NaN if absent).
    pose = |vel| of can_bus pose (50 Hz); vm = vehicle_speed of vehicle_monitor (2 Hz, km/h -> m/s);
    diff = central finite difference of the keyframe ego_pose translations (always available)."""
    pose_t, vm_t = _speed_tables(can_bus_dir, scene_name)
    toks = meta.d["scenes"][scene_name]["samples"]
    ts = np.array([meta.d["samples"][t]["ts"] for t in toks], float)
    pos = np.array(
        [
            meta.d["poses"][meta.d["sd"][meta.d["samples"][t]["lid_sd"]]["pose"]]["t"]
            for t in toks
        ],
        float,
    )
    out = {}
    for i, t in enumerate(toks):
        a, b = max(0, i - 1), min(len(toks) - 1, i + 1)
        diff = (
            float(np.linalg.norm(pos[b] - pos[a]) / ((ts[b] - ts[a]) * 1e-6))
            if b > a
            else float("nan")
        )
        row = dict(ego_speed_diff=diff)
        for nm, tab in (("ego_speed_pose", pose_t), ("ego_speed_vm", vm_t)):
            row[nm] = (
                float(np.interp(ts[i], tab[0], tab[1]))
                if tab is not None and tab[0][0] <= ts[i] <= tab[0][-1]
                else float("nan")
            )
        out[t] = row
    return out


def track_rows(meta: Meta, rows_df, can_bus_dir) -> list:
    """TTC GT per (instance, keyframe) row of objects.csv. At keyframe k, the near-face depth
    z_near_j (min corner Z in the camera frame OF keyframe j, j in k-2..k+2 consecutive keyframes of the instance) is
    fitted with a local polynomial in time (smooth_track); the slope is the range rate along the optical axis (ego motion
    + object motion; a static object closes at ~ego speed). Also single-difference variants for the noise comparison."""
    out, ego_cache, inst_ann, T_cache = [], {}, {}, {}

    def cam_T(st):
        if st not in T_cache:
            T_cache[st] = meta.T_cam_from_global(meta.d["samples"][st]["cam_sd"])
        return T_cache[st]

    for scene, sc in meta.d[
        "scenes"
    ].items():  # (scene, instance) -> {keyframe index: annotation record}
        for idx, st in enumerate(sc["samples"]):
            for at in meta.d["samples"][st]["anns"]:
                a = meta.d["anns"][at]
                inst_ann.setdefault((scene, a["inst"]), {})[idx] = a
    for r in rows_df.itertuples(index=False):
        S = meta.d["samples"][r.sample_token]
        scene = S["scene"]
        if scene not in ego_cache:
            ego_cache[scene] = ego_speeds(meta, scene, can_bus_dir)
        order = meta.d["scenes"][scene]["samples"]
        k = order.index(r.sample_token)
        by_idx = inst_ann[(scene, r.instance_token)]
        lo = k
        while lo - 1 in by_idx and k - (lo - 1) <= FIT_HALF_WINDOW:
            lo -= 1
        hi = k
        while hi + 1 in by_idx and (hi + 1) - k <= FIT_HALF_WINDOW:
            hi += 1
        ts, zs, gp = [], [], []
        for jj in range(lo, hi + 1):
            a = by_idx[jj]
            ts.append(meta.d["samples"][order[jj]]["ts"] * 1e-6)
            zs.append(  # relative depth: camera frame of keyframe jj itself (the camera moves with the ego)
                float(apply_T(cam_T(order[jj]), box_corners(a["t"], a["size"], a["r"]))[:, 2].min())
            )
            gp.append(a["t"])
        i0 = k - lo
        # a window whose near face reaches the camera plane (box straddles Z=0) has no meaningful near-face depth
        zsm, dz, n, deg = (smooth_track(ts, zs, i0, half=FIT_HALF_WINDOW) if min(zs) > Z_CLIP
                           else (float("nan"), float("nan"), 0, 0))
        dzb = (zs[i0] - zs[i0 - 1]) / (ts[i0] - ts[i0 - 1]) if i0 >= 1 else float("nan")
        dzc = (
            (zs[i0 + 1] - zs[i0 - 1]) / (ts[i0 + 1] - ts[i0 - 1])
            if 1 <= i0 < len(ts) - 1
            else float("nan")
        )
        if len(gp) >= 2:
            a_, b_ = max(0, i0 - 1), min(len(ts) - 1, i0 + 1)
            vobj = float(
                np.linalg.norm(np.array(gp[b_]) - np.array(gp[a_])) / (ts[b_] - ts[a_])
            )
        else:
            vobj = float("nan")
        out.append(
            dict(
                ann_token=r.ann_token,
                instance_token=r.instance_token,
                sample_token=r.sample_token,
                scene=scene,
                split=r.split,
                timestamp=r.timestamp,
                kitti_cls=r.kitti_cls,
                z_near=zs[i0],
                z_near_smooth=zsm,
                fit_n=n,
                fit_deg=deg,
                dzdt_smooth=dz,
                ttc_gt=ttc_from(zsm, dz),
                dzdt_back=dzb,
                ttc_back=ttc_from(zs[i0], dzb),
                dzdt_cent=dzc,
                ttc_cent=ttc_from(zs[i0], dzc),
                obj_speed=vobj,
                moving=bool(vobj > MOVING_SPEED) if np.isfinite(vobj) else False,
                **ego_cache[scene][r.sample_token],
            )
        )
    return out
