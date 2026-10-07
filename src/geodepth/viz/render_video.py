"""Render runtime JSONL outputs (track / lane / track_range_risk) over the source images into one mp4."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from geodepth.io import read_jsonl

from .overlay import FONT, draw_frame


def render_sequence(image_dir: Path, run_dir: Path, seq: str, emit: Callable[[np.ndarray], None]) -> dict:
    par = Path(run_dir) / "runtime" / "parallel"
    tracks = {r["frame_id"]: r for r in read_jsonl(par / "track_frames.jsonl")}
    lanes = {r["frame_id"]: r for r in read_jsonl(par / "lane_frames.jsonl")}
    risk: dict[str, dict] = defaultdict(dict)
    for r in read_jsonl(par / "track_range_risk.jsonl"):
        risk[r["frame_id"]][r["track_id"]] = r
    stats = {"frames": 0, "with_data": 0, "dropped": 0}
    for path in sorted(Path(image_dir).glob("*.png")):
        fid = f"{seq}_{int(path.stem):06d}"
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if fid in tracks:
            frame = draw_frame(img, tracks[fid], lanes.get(fid), risk.get(fid, {}))
            stats["with_data"] += 1
        else:
            frame = img.copy()
            cv2.putText(frame, f"{fid}: frame dropped by real-time runtime (busy) - no outputs", (8, 18), FONT, 0.5,
                        (0, 0, 255), 1, cv2.LINE_AA)
            stats["dropped"] += 1
        stats["frames"] += 1
        emit(frame)
    return stats


def title_card(size_wh, lines: list[str]) -> np.ndarray:
    w, h = size_wh
    card = np.zeros((h, w, 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(card, line, (30, 60 + 36 * i), FONT, 0.9 if i == 0 else 0.6, (255, 255, 255), 2 if i == 0 else 1, cv2.LINE_AA)
    return card


class Mp4Writer:
    def __init__(self, path: Path, fps: float, size_wh) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        self.size = tuple(size_wh)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        if not self.w.isOpened():
            raise RuntimeError(f"cannot open video writer for {path}")
        self.n = 0

    def __call__(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.w.write(frame)
        self.n += 1

    def close(self) -> None:
        self.w.release()
