"""Argoverse 2 Sensor (val logs, ring_front_center only) -> the same GT tables as the v12 nuScenes run
(objects.csv / tracks.csv / slim_meta.json), so the v12 evaluation code runs unchanged.

Conventions (AV2 user guide): cuboids in the EGO frame at the LiDAR sweep time (10 Hz), x = length axis, quaternion (w, x, y, z);
city_SE3_egovehicle per timestamp (exists for every image timestamp); egovehicle_SE3_sensor = camera pose in the ego frame, camera
axes = OpenCV (z forward). The front camera is PORTRAIT (1550 x 2048) and RADIALLY DISTORTED (k1, k2, k3): box corners and edges are
projected with that model (images are not rectified; the detector sees the raw image).

  keyframe   = the camera image nearest to an annotation sweep (|dt| ~ 10 ms); the cuboid is moved to the image time through the
               city frame (ego motion compensated, object assumed static over those ~10 ms);
  z_near     = min corner Z in the camera frame (near face), z_center = Z of the cuboid centre (paper protocol);
  ttc_gt     = z_near_smooth / closing speed from a local fit of z_near over +-1 s of consecutive annotation frames (same 1 s window
               and rules as the nuScenes GT: dtt.v12.nusc.smooth_track / ttc_from);
  df_exact   = NOT available (no LiDAR downloaded): set to z_near when the cuboid holds >= 1 LiDAR point (num_interior_pts), else 0,
               so the shared "has LiDAR support" filter (df_exact > 0) keeps its meaning. No df_exact metric is reported for AV2."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..v12 import nusc as NU

CAMERA = "ring_front_center"
FIT_HALF_FRAMES = (
    10  # 10 Hz annotations -> +-1 s, same time window as nuScenes (2 keyframes at 2 Hz)
)
KEY_MAX_DT_NS = 30_000_000

AV2_TO_KITTI = {  # documented in protocols/protocol_v13.json
    "REGULAR_VEHICLE": "Car",
    "LARGE_VEHICLE": "Truck",
    "BOX_TRUCK": "Truck",
    "TRUCK": "Truck",
    "TRUCK_CAB": "Truck",
    "BUS": "Bus",
    "ARTICULATED_BUS": "Bus",
    "SCHOOL_BUS": "Bus",
    "PEDESTRIAN": "Pedestrian",
    "OFFICIAL_SIGNALER": "Pedestrian",
    "BICYCLE": "Cyclist",  # the bike cuboid (rider or not), as nuScenes vehicle.bicycle
    "MOTORCYCLE": "Cyclist",
}  # BICYCLIST / MOTORCYCLIST (the rider's own cuboid) and everything else -> excluded (no double counting with the bike)


def pose_T(pose: pd.DataFrame, ts: int) -> np.ndarray:
    """city_SE3_egovehicle at timestamp ts (pose indexed by timestamp_ns)."""
    r = pose.loc[ts]
    return NU.make_T([r.tx_m, r.ty_m, r.tz_m], [r.qw, r.qx, r.qy, r.qz])


def distort(xn, yn, k):
    r2 = xn * xn + yn * yn
    f = 1 + k[0] * r2 + k[1] * r2 * r2 + k[2] * r2 * r2 * r2
    return xn * f, yn * f


def project_box_distorted(corners_cam, K, dist, imsize, n_edge=12) -> dict:
    """Like dtt.v12.nusc.project_box (near-plane clipping, clip to image, truncation) but with radial distortion: every edge of
    the (clipped) box is sampled with n_edge points before projection, so curved edges are bounded correctly."""
    c = np.asarray(corners_cam, float)
    n_front = int((c[:, 2] > 0).sum())
    pts = []
    for a, b in NU._EDGES:
        t = np.linspace(0, 1, n_edge)[:, None]
        seg = c[a] + (c[b] - c[a]) * t
        seg = seg[seg[:, 2] >= NU.Z_CLIP]
        if len(seg):
            pts.append(seg)
    clip = NU._clip_edges_near(c)
    if len(clip):
        pts.append(clip)
    if not pts:
        return dict(ok=False, n_front=n_front)
    p = np.vstack(pts)
    xn, yn = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    keep = (np.abs(xn) < 2.0) & (
        np.abs(yn) < 2.0
    )  # the polynomial model is not valid far outside the field of view
    if not keep.any():
        return dict(ok=False, n_front=n_front)
    xd, yd = distort(xn[keep], yn[keep], dist)
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    W, H = imsize
    ux1, uy1, ux2, uy2 = u.min(), v.min(), u.max(), v.max()
    x1, y1, x2, y2 = (
        max(ux1, 0.0),
        max(uy1, 0.0),
        min(ux2, float(W)),
        min(uy2, float(H)),
    )
    ua = (ux2 - ux1) * (uy2 - uy1)
    if x2 <= x1 or y2 <= y1 or ua <= 0:
        return dict(ok=False, n_front=n_front)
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


def log_tables(log_dir, log_id, split="val"):
    """(objects rows, image rows) of one log. image rows: (sd_token, file, kind key|sweep, ts_ns); file relative to the split root."""
    log_dir = Path(log_dir)
    ann = pd.read_feather(log_dir / "annotations.feather")
    pose = pd.read_feather(log_dir / "city_SE3_egovehicle.feather").set_index(
        "timestamp_ns"
    )
    intr = (
        pd.read_feather(log_dir / "calibration" / "intrinsics.feather")
        .set_index("sensor_name")
        .loc[CAMERA]
    )
    ext = (
        pd.read_feather(log_dir / "calibration" / "egovehicle_SE3_sensor.feather")
        .set_index("sensor_name")
        .loc[CAMERA]
    )
    K = np.array(
        [[intr.fx_px, 0, intr.cx_px], [0, intr.fy_px, intr.cy_px], [0, 0, 1.0]]
    )
    dist = (intr.k1, intr.k2, intr.k3)
    W, H = int(intr.width_px), int(intr.height_px)
    T_ego_cam = NU.make_T(
        [ext.tx_m, ext.ty_m, ext.tz_m], [ext.qw, ext.qx, ext.qy, ext.qz]
    )
    T_cam_ego = NU.inv_T(T_ego_cam)
    hrow = NU.horizon_row(K, T_cam_ego[:3, :3])
    cam_h = float(
        ext.tz_m
    )  # camera height above the ego origin (AV2 ego origin = rear axle at ground level)
    cam_dir = log_dir / "sensors" / "cameras" / CAMERA
    ims = np.array(sorted(int(p.stem) for p in cam_dir.glob("*.jpg")))
    rel = lambda ts: f"{log_id}/sensors/cameras/{CAMERA}/{ts}.jpg"  # noqa: E731
    sweeps = np.sort(ann.timestamp_ns.unique())
    j = np.searchsorted(ims, sweeps).clip(1, len(ims) - 1)
    near = np.where(
        np.abs(ims[j] - sweeps) < np.abs(ims[j - 1] - sweeps), ims[j], ims[j - 1]
    )
    key_of = {
        int(s): int(i)
        for s, i in zip(sweeps, near)
        if abs(int(i) - int(s)) <= KEY_MAX_DT_NS
    }
    keys = set(key_of.values())
    img_rows = [
        (f"{log_id}_{ts}", rel(ts), "key" if ts in keys else "sweep", int(ts))
        for ts in ims
    ]
    rows = []
    for s, g in ann.groupby("timestamp_ns"):
        if int(s) not in key_of:
            continue
        ti = key_of[int(s)]
        T_city_ego_s, T_city_ego_i = pose_T(pose, int(s)), pose_T(pose, ti)
        T_cam_from_ann = T_cam_ego @ NU.inv_T(T_city_ego_i) @ T_city_ego_s
        for r in g.itertuples():
            kc = AV2_TO_KITTI.get(r.category)
            if kc is None:
                continue
            cor_e = NU.box_corners(
                [r.tx_m, r.ty_m, r.tz_m],
                (r.width_m, r.length_m, r.height_m),
                [r.qw, r.qx, r.qy, r.qz],
            )
            cc = NU.apply_T(T_cam_from_ann, cor_e)
            if (cc[:, 2] <= 0).all():
                continue
            pb = project_box_distorted(cc, K, dist, (W, H))
            if not pb["ok"]:
                continue
            cen = NU.apply_T(T_cam_from_ann, np.array([[r.tx_m, r.ty_m, r.tz_m]]))[0]
            z_near = float(cc[:, 2].min())
            rows.append(
                dict(
                    ann_token=f"{log_id}_{int(s)}_{r.track_uuid}",
                    instance_token=f"{log_id}_{r.track_uuid}",
                    sample_token=f"{log_id}_{int(s)}",
                    scene=log_id,
                    split=split,
                    timestamp=int(s) // 1000,
                    cam_timestamp=ti // 1000,
                    image=rel(ti),
                    lidar="",
                    fx=K[0, 0],
                    fy=K[1, 1],
                    cx=K[0, 2],
                    cy=K[1, 2],
                    img_w=W,
                    img_h=H,
                    category=r.category,
                    kitti_cls=kc,
                    det10="",
                    attrs="",
                    visibility=4,
                    num_lidar_pts=int(r.num_interior_pts),
                    num_radar_pts=0,
                    x1=pb["x1"],
                    y1=pb["y1"],
                    x2=pb["x2"],
                    y2=pb["y2"],
                    ux1=pb["ux1"],
                    uy1=pb["uy1"],
                    ux2=pb["ux2"],
                    uy2=pb["uy2"],
                    trunc=pb["trunc"],
                    n_corners_front=pb["n_front"],
                    w=r.width_m,
                    l=r.length_m,
                    h=r.height_m,
                    yaw_cam=np.nan,
                    z_center=float(cen[2]),
                    z_center_lidartime=np.nan,
                    df_exact=z_near if r.num_interior_pts > 0 else 0.0,
                    n_pts_box=int(r.num_interior_pts),
                    z_near=z_near,
                    x_center=float(cen[0]),
                    cam_height=cam_h,
                    horizon_row=hrow,
                )
            )
    return rows, img_rows


def track_rows(objects: pd.DataFrame, half=FIT_HALF_FRAMES) -> pd.DataFrame:
    """TTC GT per object row: local fit of z_near over +-half consecutive annotation frames (gap <= 0.15 s) of the instance."""
    out = []
    for _, g in objects.sort_values("timestamp").groupby("instance_token"):
        ts = g.timestamp.to_numpy(float) / 1e6
        zs = g.z_near.to_numpy(float)
        seg = np.r_[0, np.cumsum(np.diff(ts) > 0.15)]
        for i in range(len(g)):
            m = seg == seg[i]
            idx = np.flatnonzero(m)
            i0 = int(np.searchsorted(idx, i))
            if zs[idx].min() > NU.Z_CLIP:
                zsm, dz, n, deg = NU.smooth_track(ts[idx], zs[idx], i0, half=half)
            else:
                zsm, dz, n, deg = (np.nan, np.nan, 0, 0)
            out.append(
                dict(
                    ann_token=g.ann_token.iloc[i],
                    z_near_smooth=zsm,
                    dzdt_smooth=dz,
                    fit_n=n,
                    fit_deg=deg,
                    ttc_gt=NU.ttc_from(zsm, dz),
                )
            )
    return pd.DataFrame(out)
