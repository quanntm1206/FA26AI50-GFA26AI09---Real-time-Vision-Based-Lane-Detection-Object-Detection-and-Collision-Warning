"""Read KITTI Object labels, calibration, image sizes; build one table of all label objects; apply the cleaning filter."""
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, path_of

DROP_TYPES = ["DontCare", "Misc", "Person_sitting"]   # never used as evaluation objects


def read_label(path) -> list:
    """One dict per line of a label_2 file. 'idx' = line number (the object index inside the frame)."""
    objs = []
    for idx, line in enumerate(Path(path).read_text().splitlines()):
        t = line.split()
        if len(t) < 15:
            continue
        v = [float(x) for x in t[1:15]]
        objs.append(dict(idx=idx, type=t[0], truncated=v[0], occluded=int(v[1]), alpha=v[2],
                         x1=v[3], y1=v[4], x2=v[5], y2=v[6], dim_h=v[7], dim_w=v[8], dim_l=v[9],
                         X=v[10], Y=v[11], Z=v[12], ry=v[13]))
    return objs


def read_calib(path) -> dict:
    """Intrinsics of camera 2 from the 'P2:' line (3x4 matrix, row-major)."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return dict(fx=p[0], cx=p[2], fy=p[5], cy=p[6], p2_line=" ".join(line.split()))
    raise ValueError(f"no P2 line in {path}")


def image_size(path) -> tuple:
    """(width, height) read from the PNG header (bytes 16..24), no decoding."""
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def list_frames(cfg: dict) -> list:
    return sorted(p.stem for p in (path_of(cfg, "kitti_object") / "label_2").glob("*.txt"))


def load_all_objects(cfg: dict = None) -> pd.DataFrame:
    """Every label line of every frame, with the frame's intrinsics, image size and P2 string."""
    cfg = cfg or load_config()
    base = path_of(cfg, "kitti_object")
    rows = []
    for fr in list_frames(cfg):
        cal = read_calib(base / "calib" / f"{fr}.txt")
        w, h = image_size(base / "image_2" / f"{fr}.png")
        for o in read_label(base / "label_2" / f"{fr}.txt"):
            rows.append(dict(frame=fr, **o, fx=cal["fx"], fy=cal["fy"], cy=cal["cy"], img_w=w, img_h=h, p2_line=cal["p2_line"]))
    df = pd.DataFrame(rows)
    df["box_h"] = df.y2 - df.y1
    df["box_w"] = df.x2 - df.x1
    return df


def filter_steps(df: pd.DataFrame, cfg: dict) -> list:
    """Cleaning funnel: list of (stage name, boolean mask of objects still alive). Each stage includes the previous ones."""
    f = cfg["filter"]
    alive = np.ones(len(df), bool)
    steps = [("all objects", alive.copy())]
    rules = [
        ("drop DontCare/Misc/Person_sitting", ~df.type.isin(DROP_TYPES)),
        ("class in filter.classes", df.type.isin(f["classes"])),
        (f"box height >= {f['min_box_h_px']} px", df.box_h >= f["min_box_h_px"]),
        (f"occluded <= {f['max_occluded']}", df.occluded <= f["max_occluded"]),
        (f"truncated <= {f['max_truncated']}", df.truncated <= f["max_truncated"]),
        (f"z >= {f['min_z_m']} m", df.Z >= f["min_z_m"]),
    ]
    for name, ok in rules:
        alive = alive & ok.to_numpy()
        steps.append((name, alive.copy()))
    return steps


def apply_filter(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Objects that survive the whole funnel (the evaluation / training objects)."""
    return df[filter_steps(df, cfg)[-1][1]].copy()
