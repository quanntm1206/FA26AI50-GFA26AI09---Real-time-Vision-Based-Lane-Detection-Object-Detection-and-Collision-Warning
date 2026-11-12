"""v11 step 0: LiDAR ground-truth distance of KITTI Object labels (DistFormer / Zhu & Fang 2019 style) next to the
near-face GT of this project (dtt.reference.z_nearest).

Chain: velodyne point -> Tr_velo_to_cam -> R0_rect -> rectified camera frame (x right, y down, z forward).
KITTI label location (X,Y,Z) is the BOTTOM centre of the box; dims are (h,w,l); ry is the yaw about the camera y axis."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..kitti_io import read_label
from ..reference import z_nearest

N_MIN = 5                      # B5: objects with fewer LiDAR points inside the box are flagged (paper states no minimum)
PCT = 10.0                     # GT distance = this percentile of the in-box depths
ALL_TYPES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc"]   # DontCare skipped
DISTFORMER_CLASSES = ["Car", "Pedestrian", "Cyclist"]      # paper Sec. 4.1: pedestrians, cars, cyclists


def read_velodyne(path) -> np.ndarray:
    """(N,4) float32: x forward, y left, z up (velodyne frame), reflectance."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


def read_calib_full(path) -> dict:
    """P2 (3,4), R0_rect (3,3), Tr_velo_to_cam (3,4) from a KITTI Object calib file."""
    d = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = np.array(v.split(), float)
    return dict(P2=d["P2"].reshape(3, 4), R0=d["R0_rect"].reshape(3, 3), Tr=d["Tr_velo_to_cam"].reshape(3, 4))


def velo_to_cam(pts_xyz, Tr, R0) -> np.ndarray:
    """(N,3) velodyne -> (N,3) rectified camera frame."""
    p = np.asarray(pts_xyz, float)[:, :3]
    return (R0 @ (Tr[:, :3] @ p.T + Tr[:, 3:4])).T


def project_to_image(pts_cam, P2) -> np.ndarray:
    """(N,3) camera-frame points -> (N,2) pixel coordinates (u,v). Points with z<=0 give meaningless values."""
    h = np.c_[np.asarray(pts_cam, float), np.ones(len(pts_cam))]
    uvw = (P2 @ h.T).T
    return uvw[:, :2] / uvw[:, 2:3]


def points_in_box(pts_cam, X, Y, Z, h, w, l, ry) -> np.ndarray:
    """Boolean mask of camera-frame points inside the oriented 3D box (borders included).
    Box frame: x along l, z along w, y up = -y_cam, origin at the bottom centre (X,Y,Z)."""
    p = np.asarray(pts_cam, float) - np.array([X, Y, Z])
    c, s = np.cos(ry), np.sin(ry)
    x = c * p[:, 0] - s * p[:, 2]          # R_y(ry)^T applied to p
    z = s * p[:, 0] + c * p[:, 2]
    y = p[:, 1]
    return (np.abs(x) <= l / 2) & (np.abs(z) <= w / 2) & (y <= 0) & (y >= -h)


def lidar_distance(depths, pct: float = PCT) -> float:
    """pct-th percentile of in-box depths (NaN if empty)."""
    d = np.asarray(depths, float)
    return float(np.percentile(d, pct)) if d.size else float("nan")


def frame_objects(frame: str, obj_dir: Path) -> list:
    """GT rows of one Object frame (all labelled types except DontCare)."""
    cal = read_calib_full(obj_dir / "calib" / f"{frame}.txt")
    pts = velo_to_cam(read_velodyne(obj_dir / "velodyne" / f"{frame}.bin"), cal["Tr"], cal["R0"])
    rows = []
    for o in read_label(obj_dir / "label_2" / f"{frame}.txt"):
        if o["type"] not in ALL_TYPES:
            continue
        m = points_in_box(pts, o["X"], o["Y"], o["Z"], o["dim_h"], o["dim_w"], o["dim_l"], o["ry"])
        depth = pts[m, 2]
        rows.append(dict(
            image_id=frame, obj_idx=o["idx"], type=o["type"], truncated=o["truncated"], occluded=o["occluded"],
            x1=o["x1"], y1=o["y1"], x2=o["x2"], y2=o["y2"],
            dim_h=o["dim_h"], dim_w=o["dim_w"], dim_l=o["dim_l"], X=o["X"], Y=o["Y"], Z=o["Z"], ry=o["ry"],
            z_center=o["Z"] - 0.0,                       # label Z = box-centre depth along the optical axis
            z_near=float(z_nearest(o["Z"], o["dim_l"], o["dim_w"], o["ry"])),
            n_points=int(depth.size), lidar_p10=lidar_distance(depths=depth),
            lidar_nth=float(np.sort(depth)[int(0.1 * depth.size)]) if depth.size else float("nan"),
        ))
    return rows


def distformer_mask(df: pd.DataFrame) -> pd.Series:
    """The 'distformer' filter: Car/Pedestrian/Cyclist (paper Sec. 4.1), DontCare dropped (never in the table), objects with
    negative distance removed (paper App. C), and a LiDAR distance must exist (>=1 point; inferred: no GT without points).
    No occlusion / truncation / distance-range / min-point rule is stated in the paper, so none is applied."""
    return df.type.isin(DISTFORMER_CLASSES) & (df.n_points >= 1) & (df.lidar_p10 > 0) & (df.z_center > 0)


def rel_gap(df: pd.DataFrame) -> pd.Series:
    """|LiDAR-p10 - near-face| / near-face (NaN where near-face <= 0 or no points)."""
    ok = df.z_near > 0
    return ((df.lidar_p10 - df.z_near).abs() / df.z_near).where(ok)
