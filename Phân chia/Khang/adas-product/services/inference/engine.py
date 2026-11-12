"""Inference engine: the ADAS pipeline (vendored) behind a small API with per-client sessions.

Weights are loaded ONCE (detector, CLRNet, C16 marking). A `Session` owns everything that is state of one video / client:
ByteTrack trackers, TTC filters, FUc camera offset, lane event engine and marking voter. Sessions are created cheaply
and share the loaded weights. All model calls are serialised by one lock (one GPU).

Paths come from the environment (see `bootstrap_env`); defaults are relative to the product folder.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

PRODUCT_ROOT = Path(os.environ.get("PRODUCT_ROOT") or Path(__file__).resolve().parents[2])
STAGES = ("detect_track", "lane", "fusion", "e2e")


def bootstrap_env() -> None:
    """Defaults for the env vars that pipeline.yaml reads, and vendor/ on sys.path. Idempotent."""
    os.environ.setdefault("PRODUCT_ROOT", str(PRODUCT_ROOT))
    os.environ.setdefault("MODELS_DIR", str(PRODUCT_ROOT / "models"))
    os.environ.setdefault("LANE_ARTIFACTS", str(Path(os.environ["MODELS_DIR"]) / "lane_artifacts"))
    os.environ.setdefault("DATA_DIR", str(PRODUCT_ROOT / "data"))
    os.environ.setdefault("OUT_DIR", str(PRODUCT_ROOT / "outputs"))
    # Quan's lane code reads its JSON parameters from this variable at import time.
    os.environ.setdefault("QUAN_LANE_ARTIFACTS", os.environ["LANE_ARTIFACTS"])
    v = str(PRODUCT_ROOT / "vendor")
    if v not in sys.path:
        sys.path.insert(0, v)


bootstrap_env()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CONFIG_PATH = Path(os.environ.get("PIPELINE_CONFIG") or PRODUCT_ROOT / "configs" / "pipeline.yaml")
CAMERA_PATH = Path(os.environ.get("DEFAULT_CAMERA") or PRODUCT_ROOT / "configs" / "camera_kitti.json")
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "16"))  # B5 capacity: LRU-evicted beyond this
SESSION_TTL_S = float(os.environ.get("SESSION_TTL_S", "300"))


def decode_image(data: bytes) -> np.ndarray:
    """Encoded jpg/png bytes -> BGR array. ValueError if it is not a decodable image."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if img is None or img.ndim != 3:
        raise ValueError("not a decodable image")
    return img


def vendor_check() -> dict:
    """Run scripts/vendor_sync.py --check logic (sha256 of every vendored file against VENDOR.json)."""
    path = PRODUCT_ROOT / "scripts" / "vendor_sync.py"
    if not path.exists():
        return {"ok": None, "detail": "vendor_sync.py not shipped"}
    spec = importlib.util.spec_from_file_location("vendor_sync_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = mod.check(False, {})
    return {"ok": not problems, "problems": problems[:5]}


def to_json(r: dict) -> dict:
    """Same conversion as ADAS_Pipeline_v1 scripts/01_run.py `to_json` (copied: that file is a script, not vendored)."""
    from adas.lane import lanes_to_json

    out = {k: v for k, v in r.items() if k != "lane"}
    if r["lane"]:
        ln = r["lane"]
        out["lane"] = {
            "lanes": lanes_to_json(ln["lanes"]),
            "ego_idx": list(map(int, ln["ego_idx"])),
            "marking": ln["marking"],
            "state": ln["state"],
            "events": ln["events"],
        }
    return out


def fuc_status(pipe) -> str:
    """off | warmup | fused | offset_rejected, same rule as adas.range_fusion.GroundFusion.update."""
    gf = pipe.range.fusion
    if gf is None:
        return "off"
    off = gf.offset()
    if off is None:
        return "warmup"
    return "fused" if gf.log_lo <= off <= gf.log_hi else "offset_rejected"


class SessionDetector:
    """Detector facade with its own ByteTrack trackers over the shared YOLO weights.

    Ultralytics keeps the trackers on `model.predictor.trackers` (track(persist=True) reuses them). Before every
    step we put this session's trackers there (or delete the attribute so fresh ones are created) and keep what the
    predictor holds afterwards. Track ids come from a process-global counter, so they stay unique across sessions.
    """

    def __init__(self, det):
        self.det, self.trackers = det, None
        self.sha256 = det.sha256

    def step(self, bgr):
        pred = getattr(self.det.model, "predictor", None)
        if pred is not None:
            if self.trackers is None:
                if hasattr(pred, "trackers"):
                    del pred.trackers
            else:
                pred.trackers = self.trackers
        out = self.det.step(bgr)
        self.trackers = self.det.model.predictor.trackers
        return out


class Session:
    """One client / one video: its own Pipeline state. Created lazily at the first frame (needs the frame width)."""

    def __init__(self, engine: Engine, camera=None):
        self.engine, self.camera = engine, camera
        self.pipe = None
        self.size = None
        self.frame_no = 0
        self.last_used = time.monotonic()
        self.refs = 0  # requests using this session; guarded by Engine._sess_lock. Only refs == 0 may be evicted.
        self.lock = threading.Lock()  # one frame of this session at a time (trackers / frame_no are not re-entrant)
        self._last_raw = None  # raw result of the last frame (numpy lane points) for the overlay

    def _build(self, width: int, height: int) -> None:
        from adas.lane import load_profile
        from adas.pipeline import Pipeline

        eng = self.engine
        prof = load_profile(self.camera if self.camera is not None else eng.default_camera, width)
        lane = None
        if eng.lane_base is not None:
            from adas_baselines.app.lane_events import LaneEventEngine
            from adas_baselines.app.marking_ref import MarkingRef

            lane = copy.copy(eng.lane_base)  # shallow: the ONNX sessions are shared
            lane.engine, lane.marking_ref = LaneEventEngine(prof), MarkingRef()
            lane.n, lane.last_mark = 0, None
        self.pipe = Pipeline(eng.cfg, SessionDetector(eng.detector), lane, prof.fx, prof.fy, prof.cx, cy=prof.cy)
        self.size = (width, height)

    def process(self, bgr: np.ndarray, t_ns: int | None = None) -> dict:
        """One frame -> JSON-safe record (pipeline result + width/height/frame_index/t_s/fuc_status)."""
        h, w = bgr.shape[:2]
        with self.lock:
            if self.pipe is None:
                self._build(w, h)
            elif self.size != (w, h):
                raise ValueError(f"frame size changed inside a session: {self.size} -> {(w, h)}")
            if t_ns is None:
                t_ns = int(self.frame_no * 1e9 / self.engine.fps)
            with self.engine.lock:
                r = self.pipe.process(bgr, t_ns)
            self.frame_no += 1
            self.last_used = time.monotonic()
            rec = to_json(r)
            rec.update(width=w, height=h, frame_index=r["frame"], t_s=t_ns / 1e9, fuc_status=fuc_status(self.pipe))
            self.engine.observe(rec)
            self._last_raw = r
            return rec

    def close(self) -> None:
        """Release the pipeline. Call only when no request uses the session (Engine guarantees refs == 0)."""
        with self.lock:
            pipe, self.pipe = self.pipe, None
        if pipe is not None:
            pipe.close()


class Engine:
    def __init__(self, cfg_path: Path | None = None, backend: str | None = None, with_lane: bool = True,
                 observer=None):
        from adas.config import load_config

        self.cfg = load_config(cfg_path or CONFIG_PATH)
        backend = backend or os.environ.get("DETECTOR_BACKEND", "pt")
        if backend not in ("pt", "onnx"):
            raise ValueError(f"DETECTOR_BACKEND must be pt or onnx, got {backend!r}")
        self.cfg["detector"]["backend"] = backend
        self.fps = float(self.cfg["ttc"]["fps"])
        self.default_camera = json.loads(CAMERA_PATH.read_text(encoding="utf-8"))
        self.lock = threading.Lock()
        self.observer = observer  # callable(record) for metrics
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self._sess_lock = threading.Lock()

        import torch
        from adas.detect import Detector
        from adas.lane import LaneModule, load_profile

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = Detector(self.cfg)  # device: cuda if available else cpu (adas.detect)
        self.lane_base = None
        if with_lane:
            w0 = int(self.default_camera["image_width"])
            self.lane_base = LaneModule(self.cfg, load_profile(self.default_camera, w0))
        self.vendor = vendor_check()

    # -- sessions -----------------------------------------------------------------------------
    def new_session(self, camera=None) -> Session:
        return Session(self, camera)

    def acquire_session(self, session_id: str) -> Session:
        """Existing session of this id (or a new one), marked in use. Pair with `release_session`.

        Idle sessions beyond SESSION_TTL_S / MAX_SESSIONS are dropped from the table (least recently used first);
        a session that is in use is never evicted, so the table may temporarily exceed MAX_SESSIONS. Dropped
        sessions are closed here after the table lock is released (they are unreachable and idle by then)."""
        doomed: list[Session] = []
        with self._sess_lock:
            now = time.monotonic()
            for sid in [k for k, s in self.sessions.items() if s.refs == 0 and now - s.last_used > SESSION_TTL_S]:
                doomed.append(self.sessions.pop(sid))
            s = self.sessions.get(session_id)
            if s is None:
                s = self.sessions[session_id] = self.new_session()
            self.sessions.move_to_end(session_id)
            s.refs += 1
            if len(self.sessions) > MAX_SESSIONS:
                for sid in [k for k, v in self.sessions.items() if v.refs == 0]:  # LRU order, idle only
                    if len(self.sessions) <= MAX_SESSIONS:
                        break
                    doomed.append(self.sessions.pop(sid))
        for d in doomed:
            d.close()
        return s

    def release_session(self, s: Session) -> None:
        with self._sess_lock:
            s.refs -= 1

    def process_frame(self, bgr: np.ndarray, session_id: str | None = None) -> dict:
        if session_id:
            s = self.acquire_session(session_id)
            try:
                return s.process(bgr)
            finally:
                self.release_session(s)
        s = self.new_session()  # stateless call: fresh state, nothing kept
        try:
            return s.process(bgr)
        finally:
            s.close()

    def observe(self, rec: dict) -> None:
        if self.observer:
            self.observer(rec)

    # -- video --------------------------------------------------------------------------------
    def run_video(self, path: str, out_dir: str, camera=None, progress=None) -> dict:
        """Run a video file (shared volume) through a fresh session. Writes frames.jsonl + overlay.mp4 into out_dir.
        `progress(n_done, n_total)` is called after every frame. Returns {n_frames, codec, ...}."""
        from adas.overlay import draw
        from adas.sources import video_source

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        src = video_source(path, "unused", self.fps, self.cfg["lane"]["frame_size"])
        total = estimate_video_frames(path, self.fps)
        sess = self.new_session(camera)
        sink, n = None, 0
        try:
            with open(out / "frames.jsonl", "w", encoding="utf-8") as fj:
                for bgr, t_ns in src["frames"]:
                    rec = sess.process(bgr, t_ns)
                    fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if sink is None:
                        sink = VideoSink(out / "overlay.mp4", self.fps, bgr.shape[1], bgr.shape[0])
                    sink.write(draw(bgr, sess._last_raw))
                    n += 1
                    if progress:
                        progress(n, max(total, n))
        finally:
            codec = sink.close() if sink else None
            sess.close()
        if n == 0:
            raise ValueError("video has no decodable frames")
        return {"n_frames": n, "codec": codec, "out_dir": str(out)}

    # -- info ---------------------------------------------------------------------------------
    def info(self) -> dict:
        lane = self.lane_base
        return {
            "models_loaded": True,
            "device": self.device,
            "detector_backend": self.cfg["detector"]["backend"],
            "detector_sha256": self.detector.sha256[:8],
            "lane_providers": lane.providers if lane is not None else None,
            "fusion_gp_enabled": bool(self.cfg["range"]["fusion_gp"]["enabled"]),
            "vendor": self.vendor,
            "sessions": len(self.sessions),
        }

    def close(self) -> None:
        with self._sess_lock:
            doomed = list(self.sessions.values())
            self.sessions.clear()
        for s in doomed:
            s.close()


def estimate_video_frames(path: str, fps_out: float) -> int:
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = max(1, int(round(fps / fps_out)))
    return int(n // step) if n and n > 0 else 0


class VideoSink:
    """overlay.mp4 writer. H.264 (browser playable) via the bundled ffmpeg of imageio-ffmpeg (libx264), else OpenCV
    avc1, else mp4v (not playable in browsers; `codec` tells). `close()` returns the codec used."""

    def __init__(self, path: Path, fps: float, w: int, h: int):
        self.path, self.codec, self.proc, self.cv = Path(path), None, None, None
        exe = None
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - optional dependency
            exe = shutil.which("ffmpeg")
        if exe:
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart",
                   str(self.path)]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                self.codec = "h264"
                return
            except OSError:
                self.proc = None
        for tag, name in (("avc1", "h264"), ("mp4v", "mp4v")):
            vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*tag), fps, (w, h))
            if vw.isOpened():
                self.cv, self.codec = vw, name
                return
        raise RuntimeError("no video writer available")

    def write(self, bgr: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.cv.write(bgr)

    def close(self) -> str | None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode overlay.mp4")
        elif self.cv is not None:
            self.cv.release()
        return self.codec


def new_job_id() -> str:
    return uuid.uuid4().hex
