"""Perception backends: fake synthetic + Khang parallel_perception bridge."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


@dataclass
class Frame:
    frame_id: int
    t_ns: int
    rgb: np.ndarray


@dataclass
class FrameResult:
    frame_id: int
    t_ns: int
    track_rows: list[dict] = field(default_factory=list)
    lane_row: dict | None = None
    corridor_row: dict | None = None
    risk_rows: list[dict] = field(default_factory=list)
    stage_ms: dict = field(default_factory=dict)
    # sender clock (phone / simulator) of the source frame; sensor (GPS/IMU) timestamps use this clock
    src_t_ns: int | None = None


class PerceptionBackend(ABC):
    @abstractmethod
    def start(self, frame_source: Iterator[Frame], on_frame: Callable[[FrameResult], None]) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

class FakeBackend(PerceptionBackend):
    """Deterministic synthetic lead car for tests / UI (range 40 to 10 m loop)."""

    def __init__(self, sleep_s: float = 0.02) -> None:
        self.sleep_s = float(sleep_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, frame_source: Iterator[Frame], on_frame: Callable[[FrameResult], None]) -> None:
        self._stop.clear()

        def _run() -> None:
            for fr in frame_source:
                if self._stop.is_set():
                    break
                t0 = time.perf_counter()
                phase = int(fr.frame_id) % 30
                range_m = 40.0 - phase * (30.0 / 29.0)
                h, w = fr.rgb.shape[:2]
                cx, cy = w * 0.5, h * 0.55
                bw, bh = w * 0.18, h * 0.22
                x1, y1 = cx - bw / 2, cy - bh / 2
                x2, y2 = cx + bw / 2, cy + bh / 2
                track_id = "lead1"
                risk = {
                    "track_id": track_id,
                    "timestamp_ns": int(fr.t_ns),
                    "class": "car",
                    "lane_relation": {"relation": "SAME_LANE"},
                    "fused": {
                        "stale": False,
                        "range_longitudinal_m": float(range_m),
                        "range_sigma_m": 0.3,
                    },
                    "bbox_xyxy_px": [float(x1), float(y1), float(x2), float(y2)],
                }
                track_row = {
                    "track_id": track_id,
                    "label": "car",
                    "broad_class": "car",
                    "class": "car",
                    "bbox_xyxy_px": [float(x1), float(y1), float(x2), float(y2)],
                }
                lane_row = {
                    "schema": "lane-frame-v1",
                    "frame_id": fr.frame_id,
                    "lanes": [
                        {
                            "lane_index": 0,
                            "ego_side": "left",
                            "points_px": [[w * 0.35, h], [w * 0.45, h * 0.55]],
                        },
                        {
                            "lane_index": 1,
                            "ego_side": "right",
                            "points_px": [[w * 0.65, h], [w * 0.55, h * 0.55]],
                        },
                    ],
                }
                dt_ms = (time.perf_counter() - t0) * 1000.0
                result = FrameResult(
                    frame_id=int(fr.frame_id),
                    t_ns=int(fr.t_ns),
                    track_rows=[track_row],
                    lane_row=lane_row,
                    corridor_row=None,
                    risk_rows=[risk],
                    stage_ms={"fake": round(dt_ms, 3)},
                    src_t_ns=int(fr.t_ns),
                )
                if self.sleep_s > 0:
                    time.sleep(self.sleep_s)
                if self._stop.is_set():
                    break
                try:
                    on_frame(result)
                except Exception:
                    continue

        self._thread = threading.Thread(target=_run, name="FakeBackend", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class TeeWriter:
    """Write to an underlying file and buffer parsed JSON lines by frame_id."""

    def __init__(self, fh, buffers: dict, stream: str) -> None:
        self._fh = fh
        self._buffers = buffers
        self._stream = stream
        self._buf = ""

    def write(self, data: str) -> int:
        n = self._fh.write(data) if self._fh is not None else len(data)
        self._buf += data
        while chr(10) in self._buf:
            line, self._buf = self._buf.split(chr(10), 1)
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fid = rec.get("frame_id")
            if fid is None:
                continue
            self._buffers[str(fid)][self._stream].append(rec)
        return n

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()

    def __getattr__(self, name: str):
        return getattr(self._fh, name)


class KhangBackend(PerceptionBackend):
    """Bridge to parallel_perception._run_cli via monkeypatches (no module edits)."""

    def __init__(self, argv: list[str]) -> None:
        self.argv = list(argv)
        self._stop = threading.Event()
        self._thread = None
        self._frame_q = None
        self._on_frame = None
        self._stream_bufs = defaultdict(lambda: defaultdict(list))

    def start(self, frame_source: Iterator[Frame], on_frame: Callable[[FrameResult], None]) -> None:
        self._stop.clear()
        self._on_frame = on_frame
        self._frame_q = queue.Queue(maxsize=4)
        self._stream_bufs = defaultdict(lambda: defaultdict(list))

        def _feeder() -> None:
            for fr in frame_source:
                if self._stop.is_set():
                    break
                self._frame_q.put(fr)
            self._frame_q.put(None)

        feeder = threading.Thread(target=_feeder, name="KhangFeeder", daemon=True)
        feeder.start()

        def _run() -> None:
            runtime_dir = os.environ.get("KHANG_RUNTIME_DIR", "")
            if not runtime_dir:
                raise RuntimeError("KHANG_RUNTIME_DIR is not set")
            rd = str(Path(runtime_dir).resolve())
            if rd not in sys.path:
                sys.path.insert(0, rd)
            import parallel_perception as pp  # type: ignore
            import parallel_runner as PR  # type: ignore

            orig_frame_iter = pp._frame_iter_video
            orig_open = pp._open_outputs
            orig_make = pp._make_on_fused
            bufs = self._stream_bufs
            stop = self._stop
            frame_q = self._frame_q
            emit = self._on_frame

            # pipeline index i -> source frame (frame_id, t_ns); source ids may skip after server-side drops
            src_by_index: dict[int, tuple[int, int]] = {}

            def live_frame_iter(video_path, max_frames, sequence_id, id_map):
                i = 0
                while not stop.is_set():
                    if max_frames is not None and i >= max_frames:
                        break
                    item = frame_q.get()
                    if item is None:
                        break
                    src_by_index[i] = (int(item.frame_id), int(item.t_ns))
                    id_map[i] = f"{sequence_id}_{i:06d}"
                    yield PR.Frame(i, 0, item.rgb)
                    i += 1

            def open_outputs(*args, **kwargs):
                handles = orig_open(*args, **kwargs)
                teed = []
                names = ["track", "lane", "ground", "risk", "corridor"]
                for fh, name in zip(handles, names):
                    if fh is None:
                        teed.append(None)
                    else:
                        teed.append(TeeWriter(fh, bufs, name))
                return tuple(teed)

            def make_on_fused(*args, **kwargs):
                inner = orig_make(*args, **kwargs)

                def on_fused(fr, rec, fresh):
                    inner(fr, rec, fresh)
                    fid_int = int(fr.frame_id)
                    id_map = kwargs.get("id_map") or {}
                    fid_str = str(id_map.get(fid_int, fid_int))
                    # pop: rows of a fused frame are complete once the inner callback returned
                    streams = bufs.pop(fid_str, None) or bufs.pop(str(fid_int), None) or {}
                    src_fid, src_t = src_by_index.pop(fid_int, (fid_int, None))
                    track_rows = []
                    for row in streams.get("track") or []:
                        dets = row.get("detections") or []
                        for d in dets:
                            track_rows.append(d)
                        if not dets and row.get("bbox_xyxy_px") is not None:
                            track_rows.append(row)
                    lane_rows = streams.get("lane") or []
                    lane_row = lane_rows[-1] if lane_rows else None
                    corridor_rows = streams.get("corridor") or []
                    corridor_row = corridor_rows[-1] if corridor_rows else None
                    risk_rows = list(streams.get("risk") or [])
                    stage_ms = {}
                    models = (rec or {}).get("models") or {}
                    for name, info in models.items():
                        lat = (info or {}).get("latency_ms")
                        if lat is not None:
                            stage_ms[str(name)] = float(lat)
                    if rec and rec.get("e2e_ms") is not None:
                        stage_ms["e2e"] = float(rec["e2e_ms"])
                    t_ns = int(getattr(fr, "timestamp_ns", 0) or 0)
                    result = FrameResult(
                        frame_id=src_fid,
                        t_ns=t_ns,
                        src_t_ns=src_t,
                        track_rows=track_rows,
                        lane_row=lane_row,
                        corridor_row=corridor_row,
                        risk_rows=risk_rows,
                        stage_ms=stage_ms,
                    )
                    if emit is not None:
                        emit(result)

                return on_fused

            try:
                pp._frame_iter_video = live_frame_iter
                pp._open_outputs = open_outputs
                pp._make_on_fused = make_on_fused
                pp._run_cli(self.argv)
            finally:
                pp._frame_iter_video = orig_frame_iter
                pp._open_outputs = orig_open
                pp._make_on_fused = orig_make

        self._thread = threading.Thread(target=_run, name="KhangBackend", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._frame_q is not None:
            try:
                self._frame_q.put_nowait(None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None
