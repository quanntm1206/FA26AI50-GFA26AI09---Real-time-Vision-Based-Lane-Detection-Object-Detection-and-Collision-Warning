"""KITTI frame loading shared by locustfile.py and run_loadtest.py (no locust import: gevent must patch ssl first)."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = "./data"        # B1: KITTI root, same meaning as DATA_DIR in .env
KITTI_SEQ_REL = "KITTI/Tracking/training/image_02/0000"
DEFAULT_N_FRAMES = 5               # B5: distinct frames kept in memory
DEFAULT_FRAME_STRIDE = 10          # use frames 0, 10, 20, ... of the sequence (a gap big enough to move objects)


def load_frames(data_dir: str, n: int, stride: int) -> list[bytes]:
    seq = Path(data_dir) / KITTI_SEQ_REL
    files = sorted(p for p in seq.glob("*.png"))[::stride][:n]
    if not files:
        raise FileNotFoundError(f"no KITTI frames in {seq} (set LOAD_DATA_DIR or DATA_DIR)")
    return [p.read_bytes() for p in files]


def frames_from_env() -> list[bytes]:
    return load_frames(
        os.environ.get("LOAD_DATA_DIR") or os.environ.get("DATA_DIR") or DEFAULT_DATA_DIR,
        int(os.environ.get("LOAD_N_FRAMES", DEFAULT_N_FRAMES)),
        int(os.environ.get("LOAD_FRAME_STRIDE", DEFAULT_FRAME_STRIDE)),
    )
