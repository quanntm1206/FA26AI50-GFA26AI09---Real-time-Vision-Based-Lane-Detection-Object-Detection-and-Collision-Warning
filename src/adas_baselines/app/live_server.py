"""PC live server: TCP phone ingest + perception + HTTP dashboard."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import shlex
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from adas_baselines.app.backends import FakeBackend, Frame, FrameResult, KhangBackend, PerceptionBackend
from adas_baselines.app.gap_engine import GapEngine
from adas_baselines.app.lane_events import FrameLaneEvents, LaneEventEngine, load_camera_profile
from adas_baselines.app.marking_ref import MarkDecision, MarkingRef, ego_geometry_indices
from adas_baselines.app.overlay import draw
from adas_baselines.app.protocol import MessageReader, ProtocolError
from adas_baselines.app.speed_source import LiveSpeed
from adas_baselines.lane.intrusion import CameraProfile

# Session recordings; the team PC passes --record-dir (scripts/app/run_live_khang.sh). Override with ADAS_DEMO_HOME.
DEFAULT_RECORD_DIR = str(Path(os.environ.get("ADAS_DEMO_HOME") or (Path.home() / "adas_demo")) / "sessions")

DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
NOTE = "Research prototype - not a safety system"


def _percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    arr = sorted(float(v) for v in xs)
    if len(arr) == 1:
        return arr[0]
    rank = (q / 100.0) * (len(arr) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(arr) - 1)
    frac = rank - lo
    return arr[lo] * (1.0 - frac) + arr[hi] * frac




def _rename_stage_ms(stage: dict | None) -> dict:
    if not stage:
        return {}
    out = {str(k): v for k, v in stage.items()}
    if "e2e" in out:
        out["pipeline_e2e"] = out.pop("e2e")
    return out


def _gt_from_header(header: dict) -> dict:
    raw = header.get("gt")
    if isinstance(raw, dict):
        out: dict = {}
        if raw.get("gt_speed_mps") is not None:
            out["gt_speed_mps"] = float(raw["gt_speed_mps"])
        if raw.get("gt_gap_m") is not None:
            out["gt_gap_m"] = float(raw["gt_gap_m"])
        return out
    out = {}
    if header.get("gt_speed_mps") is not None:
        out["gt_speed_mps"] = float(header["gt_speed_mps"])
    if header.get("gt_gap_m") is not None:
        out["gt_gap_m"] = float(header["gt_gap_m"])
    return out


def _query_gpu() -> dict | None:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 5:
            return None
        return {
            "name": parts[0],
            "util_pct": float(parts[1]),
            "mem_used_mb": float(parts[2]),
            "mem_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

def _synthetic_camera_profile(W: int, H: int) -> CameraProfile:
    """Build a synthetic pinhole CameraProfile from frame dimensions.

    Uses fx=fy=0.9*W, cx=W/2, cy=H/2, height=1.5 m, pitch=8 deg (task ruling).
    """
    return CameraProfile(
        camera_id="synthetic_pinhole",
        image_width=int(W),
        image_height=int(H),
        fx=0.9 * W,
        fy=0.9 * W,
        cx=W / 2.0,
        cy=H / 2.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=1.5,
        camera_pitch_deg=8.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="synthetic_pinhole",
        calibration_error=0.0,
    )


def _lanes_as_pts(lane_row: dict | None) -> list[dict]:
    """Convert lane_row lanes to list of {"pts": ndarray} for engine consumption."""
    if not lane_row:
        return []
    out = []
    for ln in lane_row.get("lanes") or []:
        raw = ln.get("pts") or ln.get("points_px") or ln.get("points_xy_px") or ln.get("points") or []
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1 and len(arr) == 0:
            arr = np.empty((0, 2), dtype=np.float64)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 2)
        out.append({"pts": arr})
    return out


def _ego_indices_from_row(lane_row: dict | None) -> tuple[int, int]:
    """Find ego left/right indices from lane_row ego_side annotations."""
    left_idx, right_idx = -1, -1
    for i, ln in enumerate((lane_row or {}).get("lanes") or []):
        side = ln.get("ego_side") or ""
        if side == "left" and left_idx < 0:
            left_idx = i
        elif side == "right" and right_idx < 0:
            right_idx = i
    return left_idx, right_idx


class LiveApp:
    def __init__(
        self,
        backend: str = "fake",
        tcp_port: int = 5600,
        http_port: int = 8765,
        record_dir: str | Path = DEFAULT_RECORD_DIR,
        khang_args: list[str] | None = None,
        host: str = "0.0.0.0",
        fake_sleep_s: float = 0.02,
        lead_mode: str = "hybrid_img",
        camera_profile_path: Path | None = None,
        marking_onnx_path: Path | None = None,
        lane_events_enabled: bool = True,
    ) -> None:
        self.backend_name = backend
        self.tcp_port = int(tcp_port)
        self.http_port = int(http_port)
        self.record_dir = Path(record_dir)
        self.khang_args = list(khang_args or [])
        self.host = host
        self.fake_sleep_s = float(fake_sleep_s)
        self.lead_mode = str(lead_mode)
        # Lane events config
        self._lane_events_enabled: bool = lane_events_enabled
        self._camera_profile_path: Path | None = camera_profile_path
        self._marking_onnx_path: Path | None = marking_onnx_path
        self._stop = threading.Event()
        self.speed = LiveSpeed()
        self.gap_engine = GapEngine(lead_mode=self.lead_mode)
        self.frame_q: queue.Queue = queue.Queue(maxsize=2)
        self.dropped_frames = 0
        self._frames_by_id: dict[int, tuple[np.ndarray, float, dict]] = {}
        self._frame_order: deque[int] = deque(maxlen=8)
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._sse_cond = threading.Condition()
        self._sse_seq = 0
        self._e2e_ms: deque[float] = deque(maxlen=300)
        self._stage_ms: dict[str, deque[float]] = {}
        self._in_times: deque[float] = deque(maxlen=120)
        self._out_times: deque[float] = deque(maxlen=120)
        self._client = {"device": None, "source": None, "connected": False, "seq": 0, "fps_hint": None}
        self._metrics_hist: deque[dict] = deque()
        self._session_id: str | None = None
        self._session_dir: Path | None = None
        self._last_session: str | None = None
        self._latest_gt: dict = {}
        self._writer = None
        self._writer_fps = 15.0
        self._metrics_fh = None
        self._n_results = 0
        self._n_in = 0
        self._gpu = None
        self._gpu_ts = 0.0
        self._latest_gap: dict = {}
        self._latest_lane: dict = {}
        self._overlay_size = None
        self._backend: PerceptionBackend | None = None
        self._tcp_sock = None
        self._http: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self._client_sock = None
        self._client_lock = threading.Lock()
        # Lane events runtime state (initialised lazily per session)
        self._camera_profile: CameraProfile | None = None
        self._lane_engine: LaneEventEngine | None = None
        self._marking_ref: MarkingRef | None = None
        self._marking_onnx = None  # onnxruntime.InferenceSession or None
        self._mark_frame_counter: int = 0
        self._last_marking_frame = None  # MarkingFrame | None
        self._latest_lane_events_dict: dict = {}
        self._latest_marking_voted: dict = {}
        self._latest_ego_idx: tuple[int, int] | None = None
        self._lane_event_history: deque = deque(maxlen=10)
        self._banner_text: str | None = None
        self._banner_until_ns: float = 0.0


    def _begin_session(self) -> None:
        self._close_recording()
        self._session_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self._session_dir = self.record_dir / self._session_id
        self._session_dir.mkdir(parents=True, exist_ok=True)
        # Look for camera_stream.json in session dir or env
        cam_json = self._session_dir / "camera_stream.json"
        if not cam_json.is_file():
            env_cam = os.environ.get("GEODEPTH_CAMERA") or os.environ.get("CAMERA_STREAM_JSON")
            if env_cam and Path(env_cam).is_file():
                cam_json = Path(env_cam)
        if self._camera_profile_path is None and cam_json.is_file():
            try:
                self._camera_profile = load_camera_profile(cam_json)
            except Exception:
                self._camera_profile = None
        meta = {
            "session_id": self._session_id,
            "start": time.time(),
            "backend": self.backend_name,
            "args": self.khang_args,
            "note": NOTE,
        }
        (self._session_dir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._writer = None
        self._metrics_fh = None
        self._overlay_size = None
        self._n_in = 0
        self._n_results = 0
        self.dropped_frames = 0
        self.gap_engine.reset_lead_hold()
        # Reset lane-events per-session state (voter persists within session)
        self._mark_frame_counter = 0
        self._last_marking_frame = None
        self._latest_lane_events_dict = {}
        self._latest_marking_voted = {}
        self._latest_ego_idx = None
        self._lane_event_history.clear()
        self._banner_text = None
        self._banner_until_ns = 0.0
        # Reset lane engine and marking ref (new session may have a different profile)
        self._lane_engine = None
        self._marking_ref = None

    def _enqueue_frame(self, frame_id: int, t_ns: int, rgb: np.ndarray, recv_t: float, gt: dict) -> None:
        item = (frame_id, t_ns, rgb, recv_t, gt)
        while True:
            try:
                self.frame_q.put_nowait(item)
                break
            except queue.Full:
                try:
                    self.frame_q.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    pass
        self._n_in += 1
        self._in_times.append(recv_t)
        self._frames_by_id[frame_id] = (rgb, recv_t, gt)
        self._frame_order.append(frame_id)
        while len(self._frames_by_id) > 8:
            old = None
            for fid in list(self._frames_by_id):
                if fid not in self._frame_order:
                    old = fid
                    break
            if old is None:
                old = next(iter(self._frames_by_id))
            self._frames_by_id.pop(old, None)

    def _frame_source(self):
        while not self._stop.is_set():
            try:
                item = self.frame_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            frame_id, t_ns, rgb, _recv, _gt = item
            yield Frame(frame_id=frame_id, t_ns=t_ns, rgb=rgb)


    def _append_metrics_hist(self, rec: dict) -> None:
        now = time.time()
        rec = dict(rec)
        rec["ts"] = now
        self._metrics_hist.append(rec)
        while self._metrics_hist and now - float(self._metrics_hist[0]["ts"]) > 60.0:
            self._metrics_hist.popleft()

    def _summary_60s(self) -> dict:
        now = time.time()
        with self._metrics_lock:
            rows = [r for r in self._metrics_hist if now - float(r["ts"]) <= 60.0]
        e2e_vals = [float(r["server_e2e_latency_ms"]) for r in rows if r.get("server_e2e_latency_ms") is not None]
        ranges = [float(r["gap"]["range_m"]) for r in rows if isinstance(r.get("gap"), dict) and r["gap"].get("range_m") is not None]
        states = [str(r["gap"]["state"]) for r in rows if isinstance(r.get("gap"), dict) and r["gap"].get("state") is not None]
        state_counts: dict[str, int] = {}
        for s in states:
            state_counts[s] = state_counts.get(s, 0) + 1
        return {
            "window_s": 60.0,
            "n_samples": len(rows),
            "server_e2e_latency_ms": {"p50": _percentile(e2e_vals, 50), "p95": _percentile(e2e_vals, 95)},
            "gap_range_m": {"p50": _percentile(ranges, 50), "min": min(ranges) if ranges else None, "max": max(ranges) if ranges else None},
            "gap_state_counts": state_counts,
        }

    def _init_lane_engine(self, W: int, H: int) -> None:
        """Initialise LaneEventEngine + MarkingRef (called once per session on first frame)."""
        if not self._lane_events_enabled:
            return
        # Load camera profile from path if specified
        if self._camera_profile is None and self._camera_profile_path is not None:
            try:
                self._camera_profile = load_camera_profile(self._camera_profile_path)
            except Exception as exc:
                print(json.dumps({"warn": "camera_profile_load_failed", "exc": str(exc)}), flush=True)
        # Fall back to synthetic pinhole if still no profile
        if self._camera_profile is None:
            self._camera_profile = _synthetic_camera_profile(W, H)
        self._lane_engine = LaneEventEngine(self._camera_profile)
        self._marking_ref = MarkingRef()
        if self._marking_onnx_path is not None and self._marking_onnx is None:
            try:
                import onnxruntime as ort  # noqa: PLC0415
                self._marking_onnx = ort.InferenceSession(str(self._marking_onnx_path))
            except Exception:
                self._marking_onnx = None

    def _process_lane_events(self, result: FrameResult, bgr: np.ndarray) -> dict | None:
        """Run marking (every 3rd frame) and LaneEventEngine (every frame).

        Returns FrameLaneEvents.to_dict() or None if lane events are disabled / unavailable.
        """
        if not self._lane_events_enabled:
            return None
        lane_row = result.lane_row
        lanes_pts = _lanes_as_pts(lane_row)
        if not lanes_pts:
            return None

        H, W = bgr.shape[:2]
        if self._lane_engine is None:
            self._init_lane_engine(W, H)
        if self._lane_engine is None:
            return None

        # Run MarkingRef every 3rd frame (voter persists between frames)
        self._mark_frame_counter += 1
        if self._mark_frame_counter % 3 == 1:
            try:
                mf = self._marking_ref.process(bgr, lanes_pts, onnx_session=self._marking_onnx)
                self._last_marking_frame = mf
                self._latest_marking_voted = {
                    "left": mf.results["left"].voted.to_dict() if "left" in mf.results else None,
                    "right": mf.results["right"].voted.to_dict() if "right" in mf.results else None,
                }
            except Exception:
                pass

        # Determine ego boundary indices
        # ego indices from THIS frame's lanes (as LaneEvents.kt and the offline runner); the last marking
        # frame is up to 2 frames old and its indices point into a different lane list
        geo = ego_geometry_indices(lanes_pts, W, H)
        left_idx, right_idx = (int(geo[0]), int(geo[1])) if geo is not None else (-1, -1)
        if left_idx < 0 or right_idx < 0:
            left_idx, right_idx = _ego_indices_from_row(lane_row)
        if left_idx < 0 or right_idx < 0:
            self._latest_ego_idx = None
            return None
        # overlay styles these two lanes by voted marking (backend lane rows carry no ego_side)
        self._latest_ego_idx = (int(left_idx), int(right_idx))

        # Get voted marking decisions
        mk_left: MarkDecision | None = None
        mk_right: MarkDecision | None = None
        if self._last_marking_frame is not None:
            lr = self._last_marking_frame.results
            mk_left = lr["left"].voted if "left" in lr else None
            mk_right = lr["right"].voted if "right" in lr else None

        try:
            frame_events: FrameLaneEvents = self._lane_engine.update(
                result.t_ns,
                lanes_pts,
                left_idx,
                right_idx,
                mk_left,
                mk_right,
            )
        except Exception:
            return None

        d = frame_events.to_dict()
        self._latest_lane_events_dict = d

        # Update event history and banner
        for ev in frame_events.events:
            self._lane_event_history.append(ev.to_dict())
            et = ev.type
            if any(k in et for k in ("NEAR_", "CROSSING_", "LANE_CHANGE_", "VIOLATION_SOLID")):
                self._banner_text = et
                self._banner_until_ns = float(time.monotonic_ns() + int(1.5e9))

        return d

    def _on_result(self, result: FrameResult) -> None:
        now = time.perf_counter()
        # GPS/IMU timestamps come from the sender clock -> query speed on that clock (pipeline clock is unrelated)
        speed = self.speed.speed(result.src_t_ns if result.src_t_ns is not None else result.t_ns)
        gap = self.gap_engine.step(
            result.frame_id,
            result.t_ns,
            result.risk_rows,
            result.corridor_row,
            speed,
            track_rows=result.track_rows,
            lane_row=result.lane_row,
        )
        recv_t = None
        gt: dict = {}
        pair = self._frames_by_id.get(result.frame_id)
        if pair is not None:
            rgb, recv_t, gt = pair
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            bgr = np.zeros((360, 640, 3), dtype=np.uint8)
        if gt:
            self._latest_gt = dict(gt)
        lane_events_dict = self._process_lane_events(result, bgr)
        metrics = self.snapshot_metrics()
        overlay = draw(bgr, result, gap, metrics)
        ok, enc = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with self._latest_jpeg_lock:
                self._latest_jpeg = enc.tobytes()
        # open the writer on the first REAL frame (a missing-frame placeholder must not fix the video size)
        if self._writer is None and self._overlay_size is None and pair is not None:
            self._overlay_size = (overlay.shape[1], overlay.shape[0])
            self._open_recording()
        if self._writer is not None:
            if (overlay.shape[1], overlay.shape[0]) != self._overlay_size:
                overlay = cv2.resize(overlay, self._overlay_size, interpolation=cv2.INTER_AREA)
            self._writer.write(overlay)
        server_e2e = None if recv_t is None else (now - recv_t) * 1000.0
        if server_e2e is not None:
            self._e2e_ms.append(server_e2e)
        renamed_stage = _rename_stage_ms(result.stage_ms)
        for k, v in renamed_stage.items():
            self._stage_ms.setdefault(k, deque(maxlen=300)).append(float(v))
        self._out_times.append(now)
        self._n_results += 1
        self._latest_gap = gap
        lane = result.lane_row or {}
        self._latest_lane = {
            "n_lanes": len(lane.get("lanes") or []),
            "departure": lane.get("departure") or lane.get("lane_departure"),
        }
        if self._metrics_fh is not None:
            rec = {
                "frame_id": result.frame_id,
                "t_ns": result.t_ns,
                "gap": gap,
                "server_e2e_latency_ms": server_e2e,
                "e2e_latency_ms": server_e2e,
                "stage_ms": renamed_stage,
                "gt": dict(gt) if gt else None,
                "lane_events": lane_events_dict,
            }
            self._metrics_fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
            self._metrics_fh.flush()
            self._append_metrics_hist(rec)
        with self._sse_cond:
            self._sse_seq += 1
            self._sse_cond.notify_all()

    def _fps(self, times: deque) -> float:
        if len(times) < 2:
            return 0.0
        dt = times[-1] - times[0]
        if dt <= 1e-6:
            return 0.0
        return (len(times) - 1) / dt

    def snapshot_metrics(self) -> dict:
        now = time.time()
        if now - self._gpu_ts > 2.0:
            self._gpu = _query_gpu()
            self._gpu_ts = now
        with self._metrics_lock:
            stage = {}
            for name, vals in self._stage_ms.items():
                stage[name] = {
                    "p50": _percentile(list(vals), 50),
                    "p95": _percentile(list(vals), 95),
                }
            server_e2e = {
                "p50": _percentile(list(self._e2e_ms), 50),
                "p95": _percentile(list(self._e2e_ms), 95),
            }
            recording = None if self._session_dir is None else str(self._session_dir)
            now_ns = time.monotonic_ns()
            banner_active = (self._banner_text is not None
                             and float(now_ns) < self._banner_until_ns)
            last_event = list(self._lane_event_history)[-1] if self._lane_event_history else None
            lev = self._latest_lane_events_dict
            lane_events_live = {
                "position_state": lev.get("position_state"),
                "marking_left": self._latest_marking_voted.get("left"),
                "marking_right": self._latest_marking_voted.get("right"),
                "ego_idx": list(self._latest_ego_idx) if self._latest_ego_idx else None,
                "last_event": last_event,
                "events": list(self._lane_event_history),
                "banner_text": self._banner_text if banner_active else None,
                "banner_active": banner_active,
            }
            return {
                "fps_in": self._fps(self._in_times),
                "fps_out": self._fps(self._out_times),
                "dropped_frames": self.dropped_frames,
                "server_e2e_latency_ms": server_e2e,
                "e2e_latency_ms": dict(server_e2e),
                "stage_ms": stage,
                "gap": dict(self._latest_gap),
                "lane": dict(self._latest_lane),
                "lane_events_live": lane_events_live,
                "gt": dict(self._latest_gt) if self._latest_gt else None,
                "gpu": self._gpu,
                "client": dict(self._client),
                "session_id": self._session_id,
                "recording": recording,
                "last_session": self._last_session,
                "n_results": self._n_results,
                "adverse": self.gap_engine.adverse,
                "note": NOTE,
            }

    def _open_recording(self) -> None:
        if self._session_dir is None:
            self._begin_session()
        assert self._session_dir is not None
        self._session_dir.mkdir(parents=True, exist_ok=True)
        if self._overlay_size is None:
            return
        w, h = self._overlay_size
        path = self._session_dir / "overlay.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = max(1.0, float(self._writer_fps))
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (int(w), int(h)))
        self._metrics_fh = (self._session_dir / "metrics.jsonl").open("w", encoding="utf-8")

    def _close_recording(self) -> None:
        if self._session_dir is None and self._writer is None and self._metrics_fh is None:
            return
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._metrics_fh is not None:
            self._metrics_fh.close()
            self._metrics_fh = None
        if self._session_dir is not None:
            meta_path = self._session_dir / "session.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["end"] = time.time()
                meta["counts"] = {"n_in": self._n_in, "n_results": self._n_results, "dropped": self.dropped_frames}
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._last_session = str(self._session_dir)

    def _handle_client(self, conn: socket.socket, addr) -> None:
        with self._client_lock:
            old = self._client_sock
            self._client_sock = conn
        if old is not None:
            try:
                old.close()
            except OSError:
                pass
        self._client["connected"] = True
        reader = MessageReader(conn)
        try:
            while not self._stop.is_set():
                try:
                    msg = reader.read()
                except ProtocolError:
                    break
                if msg is None:
                    break
                header, payload = msg
                mtype = header.get("type")
                self._client["seq"] = int(header.get("seq") or 0)
                if mtype == "hello":
                    self._client["device"] = header.get("device")
                    self._client["source"] = header.get("source")
                    fps_hint = header.get("fps_hint")
                    self._client["fps_hint"] = fps_hint
                    if fps_hint:
                        try:
                            self._writer_fps = float(fps_hint)
                        except (TypeError, ValueError):
                            pass
                    self._begin_session()
                elif mtype == "frame":
                    arr = np.frombuffer(payload, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    # camera profile is scaled to STREAM_W (run_live_khang.sh); other sizes would break range/lateral
                    want_w = int(os.environ.get("STREAM_W", "0") or 0)
                    if want_w and bgr.shape[1] != want_w:
                        h = round(bgr.shape[0] * want_w / bgr.shape[1])
                        bgr = cv2.resize(bgr, (want_w, h), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    fid = int(header.get("frame_id", header.get("seq", 0)))
                    t_ns = int(header.get("t_ns") or time.monotonic_ns())
                    gt = _gt_from_header(header)
                    self._enqueue_frame(fid, t_ns, rgb, time.perf_counter(), gt)
                elif mtype == "sensor":
                    for g in header.get("gps") or []:
                        self.speed.on_gps(g)
                    imu = header.get("imu") or []
                    if imu:
                        self.speed.on_imu(imu)
                elif mtype == "bye":
                    break
        finally:
            self._close_recording()
            self._client["connected"] = False
            try:
                conn.close()
            except OSError:
                pass
            with self._client_lock:
                if self._client_sock is conn:
                    self._client_sock = None


    def _stats_loop(self) -> None:
        while not self._stop.is_set():
            if self._stop.wait(10.0):
                break
            m = self.snapshot_metrics()
            e2e_p50 = (m.get("server_e2e_latency_ms") or m.get("e2e_latency_ms") or {}).get("p50")
            line = {
                "fps_in": m.get("fps_in"),
                "fps_out": m.get("fps_out"),
                "e2e_p50_ms": e2e_p50,
                "drop": m.get("dropped_frames"),
                "n_results": m.get("n_results"),
                "note": NOTE,
            }
            print(json.dumps(line, ensure_ascii=False), flush=True)

    def _tcp_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.tcp_port))
        sock.listen(1)
        sock.settimeout(0.5)
        self._tcp_sock = sock
        if self.tcp_port == 0:
            self.tcp_port = sock.getsockname()[1]
        while not self._stop.is_set():
            try:
                conn, addr = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
            t.start()
            self._threads.append(t)

    def _make_handler(self):
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/" or path == "/index.html":
                    data = (DASHBOARD_DIR / "index.html").read_bytes()
                    self._send(200, data, "text/html; charset=utf-8")
                    return
                if path.startswith("/static/"):
                    rel = path[len("/static/"):]
                    fp = (DASHBOARD_DIR / rel).resolve()
                    if not str(fp).startswith(str(DASHBOARD_DIR.resolve())) or not fp.is_file():
                        self._send(404, b"not found", "text/plain")
                        return
                    ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                    self._send(200, fp.read_bytes(), ctype)
                    return
                if path in ("/app.js", "/style.css"):
                    fp = DASHBOARD_DIR / path.lstrip("/")
                    ctype = "application/javascript" if path.endswith(".js") else "text/css"
                    self._send(200, fp.read_bytes(), ctype)
                    return
                if path == "/api/health":
                    self._send(200, b'{"ok":true}', "application/json")
                    return
                if path == "/api/state":
                    body = json.dumps(app.snapshot_metrics(), ensure_ascii=False).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                if path == "/api/snapshot.jpg":
                    with app._latest_jpeg_lock:
                        jpg = app._latest_jpeg
                    if not jpg:
                        self._send(404, b"no snapshot yet", "text/plain")
                        return
                    self._send(200, jpg, "image/jpeg")
                    return
                if path == "/api/evidence":
                    payload = {
                        "state": app.snapshot_metrics(),
                        "summary_60s": app._summary_60s(),
                    }
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                if path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    last_bucket = -1
                    try:
                        while not app._stop.is_set():
                            bucket = int(time.time() * 5)
                            if bucket == last_bucket:
                                time.sleep(0.05)
                                continue
                            last_bucket = bucket
                            payload = json.dumps(app.snapshot_metrics(), ensure_ascii=False)
                            msg = "data: " + payload + chr(10) + chr(10)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return
                if path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while not app._stop.is_set():
                            with app._latest_jpeg_lock:
                                jpg = app._latest_jpeg
                            if jpg:
                                crlf = chr(13) + chr(10)
                                self.wfile.write(("--frame" + crlf).encode("ascii"))
                                self.wfile.write(("Content-Type: image/jpeg" + crlf).encode("ascii"))
                                self.wfile.write(("Content-Length: " + str(len(jpg)) + crlf + crlf).encode("ascii"))
                                self.wfile.write(jpg)
                                self.wfile.write(crlf.encode("ascii"))
                                self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return
                self._send(404, b"not found", "text/plain")

            def do_POST(self):
                parsed = urlparse(self.path)
                if parsed.path == "/api/adverse":
                    qs = parse_qs(parsed.query)
                    on = (qs.get("on") or ["1"])[0]
                    app.gap_engine.set_adverse(on not in ("0", "false", "False"))
                    body = json.dumps({"adverse": app.gap_engine.adverse}).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                self._send(404, b"not found", "text/plain")

        return Handler

    def start(self) -> None:
        self._stop.clear()
        self.record_dir.mkdir(parents=True, exist_ok=True)
        if self.backend_name == "fake":
            self._backend = FakeBackend(sleep_s=self.fake_sleep_s)
        elif self.backend_name == "khang":
            argv = list(self.khang_args)
            tag = self._session_id or uuid.uuid4().hex[:8]
            if "--video" not in argv:
                argv = ["--video", f"live_{tag}", *argv]
            if "--source-fps" not in argv:
                argv += ["--source-fps", "0"]
            if "--max-inflight" not in argv:
                argv += ["--max-inflight", "2"]
            self._backend = KhangBackend(argv)
        else:
            raise ValueError(f"unknown backend {self.backend_name}")
        self._backend.start(self._frame_source(), self._on_result)
        t_tcp = threading.Thread(target=self._tcp_loop, name="tcp", daemon=True)
        t_tcp.start()
        self._threads.append(t_tcp)
        t_stats = threading.Thread(target=self._stats_loop, name="stats", daemon=True)
        t_stats.start()
        self._threads.append(t_stats)
        for _ in range(50):
            if self._tcp_sock is not None:
                break
            time.sleep(0.02)
        handler = self._make_handler()
        self._http = ThreadingHTTPServer((self.host, self.http_port), handler)
        if self.http_port == 0:
            self.http_port = self._http.server_address[1]
        t_http = threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        t_http.start()
        self._threads.append(t_http)

    def stop(self) -> None:
        self._stop.set()
        try:
            self.frame_q.put_nowait(None)
        except Exception:
            pass
        if self._backend is not None:
            self._backend.stop()
            self._backend = None
        if self._tcp_sock is not None:
            try:
                self._tcp_sock.close()
            except OSError:
                pass
            self._tcp_sock = None
        with self._client_lock:
            if self._client_sock is not None:
                try:
                    self._client_sock.close()
                except OSError:
                    pass
                self._client_sock = None
        if self._http is not None:
            try:
                self._http.shutdown()
            except Exception:
                pass
            try:
                self._http.server_close()
            except Exception:
                pass
            self._http = None
        with self._sse_cond:
            self._sse_cond.notify_all()
        self._close_recording()

    def wait(self) -> None:
        while not self._stop.is_set():
            time.sleep(0.2)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ADAS live PC server (research prototype)")
    ap.add_argument("--backend", choices=("fake", "khang"), default="fake")
    ap.add_argument("--tcp-port", type=int, default=5600)
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--record-dir", type=Path, default=Path(DEFAULT_RECORD_DIR))
    ap.add_argument("--khang-args", type=str, default="", help="extra argv for KhangBackend")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--lead-mode", choices=("hybrid", "hybrid_img"), default="hybrid_img")
    ap.add_argument(
        "--camera-profile",
        type=Path,
        default=None,
        metavar="PATH",
        help="camera-profile-v1 JSON for lane events; if absent, a synthetic pinhole is built "
             "from the first frame size (fx=fy=0.9*W, cx=W/2, cy=H/2, h=1.5m, pitch=8deg)",
    )
    ap.add_argument(
        "--marking-onnx",
        type=Path,
        default=None,
        metavar="PATH",
        help="path to marking C16 ONNX model; if absent, marking still provides ego geometry "
             "via C4 rule but CNN probs are None → LOW_CONFIDENCE decisions",
    )
    ap.add_argument(
        "--no-lane-events",
        action="store_true",
        default=False,
        help="disable lane event engine entirely (old behaviour, loopback-safe)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    khang = shlex.split(args.khang_args) if args.khang_args else []  # POSIX quoting: the Khang backend runs in WSL
    app = LiveApp(
        backend=args.backend,
        tcp_port=args.tcp_port,
        http_port=args.http_port,
        record_dir=args.record_dir,
        khang_args=khang,
        host=args.host,
        lead_mode=args.lead_mode,
        camera_profile_path=args.camera_profile,
        marking_onnx_path=args.marking_onnx,
        lane_events_enabled=not args.no_lane_events,
    )

    def _sig(*_a):
        app.stop()

    signal.signal(signal.SIGINT, _sig)
    try:
        signal.signal(signal.SIGTERM, _sig)
    except (AttributeError, ValueError):
        pass
    app.start()
    print(json.dumps({"tcp_port": app.tcp_port, "http_port": app.http_port, "session": app._session_id}, ensure_ascii=False))
    try:
        app.wait()
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
