"""Read KITTI Tracking labels/calib, and run YOLO + ByteTrack with a disk cache.

Small, self-contained helpers (yaml load, label parsing) so the TTC part does not depend on other modules.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parents[2]            # .../Distance_TTC_v2
CONFIG_PATH = HERE / "config.yaml"
LABEL_COLS = ["frame", "track_id", "type", "truncated", "occluded", "alpha",
              "x1", "y1", "x2", "y2", "h", "w", "l", "X", "Y", "Z", "ry"]

# YOLO weights use BDD-style class names; map them to the KITTI names used by prior_fixed_h.
# Can be overridden by config key yolo.class_map.
DEFAULT_YOLO_CLASS_MAP = {"pedestrian": "Pedestrian", "rider": "Cyclist", "bicycle": "Cyclist",
                          "motorcycle": "Cyclist", "car": "Car", "truck": "Truck",
                          "bus": "Truck", "train": "Tram"}


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_sha256(path=CONFIG_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root_dir():
    """Do_an root = env DTT_ROOT, else parent of Distance_TTC_v2."""
    return Path(os.environ.get("DTT_ROOT", HERE.parent))


def tracking_dir(cfg):
    return root_dir() / cfg["paths"]["kitti_tracking"]


def outputs_dir(cfg):
    return root_dir() / cfg["paths"]["outputs"]


def list_sequences(cfg):
    return sorted(p.stem for p in (tracking_dir(cfg) / "label_02").glob("*.txt"))


def read_labels(cfg, seq):
    """GT rows of one sequence (DontCare removed) as a DataFrame."""
    df = pd.read_csv(tracking_dir(cfg) / "label_02" / f"{seq}.txt", sep=" ",
                     header=None, names=LABEL_COLS)
    return df[df["type"] != "DontCare"].reset_index(drop=True)


def read_fy(cfg, seq):
    """Focal length f_y = P2[1,1] from calib/<seq>.txt."""
    for line in (tracking_dir(cfg) / "calib" / f"{seq}.txt").read_text().splitlines():
        if line.startswith("P2:"):
            return float(line.split()[1:][5])          # P2 is 3x4 row-major, index 5 = [1,1]
    raise ValueError(f"no P2 in calib for {seq}")


def passes_filter(df, cfg):
    """Cleaning filter from config (class, box height, occlusion, truncation, min depth)."""
    f = cfg["filter"]
    h_px = df["y2"] - df["y1"]
    return (df["type"].isin(f["classes"]) & (h_px >= f["min_box_h_px"])
            & (df["occluded"] <= f["max_occluded"]) & (df["truncated"] <= f["max_truncated"])
            & (df["Z"] >= f["min_z_m"]))


def image_path(cfg, seq, frame):
    return tracking_dir(cfg) / "image_02" / seq / f"{int(frame):06d}.png"


def iou_matrix(a, b):
    """IoU between boxes a (N,4) and b (M,4), format x1,y1,x2,y2."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def yolo_tracks(cfg, seq, cache_dir):
    """YOLO + ByteTrack on one sequence -> DataFrame(frame, yolo_id, cls, conf, x1..y2). Cached as CSV."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    y = cfg["yolo"]
    weights = root_dir() / cfg["paths"]["yolo_weights"]
    tag = hashlib.sha256(f"{weights.name}{y['imgsz']}{y['conf']}".encode()).hexdigest()[:8]
    cache = cache_dir / f"yolo_tracks_{seq}_{tag}.csv"
    if cache.exists():
        return pd.read_csv(cache)

    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    class_map = {**DEFAULT_YOLO_CLASS_MAP, **y.get("class_map", {})}
    frames = sorted((tracking_dir(cfg) / "image_02" / seq).glob("*.png"))
    rows = []
    for i, p in enumerate(frames):
        r = model.track(str(p), persist=True, tracker="bytetrack.yaml", imgsz=y["imgsz"],
                        conf=y["conf"], device=device, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            continue
        for box, tid, c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                   r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            name = class_map.get(model.names[int(cl)])
            if name is None:                       # traffic light / sign: not a road user
                continue
            rows.append([int(p.stem), int(tid), name, float(c), *map(float, box)])
    df = pd.DataFrame(rows, columns=["frame", "yolo_id", "cls", "conf", "x1", "y1", "x2", "y2"])
    df.to_csv(cache, index=False)
    return df
