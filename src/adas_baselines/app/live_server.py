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
from adas_baselines.app.overlay import draw
from adas_baselines.app.protocol import MessageReader, ProtocolError
from adas_baselines.app.speed_source import LiveSpeed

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

class LiveApp:
    def __init__(
        self,
        backend: str = "fake",
        tcp_port: int = 5600,
        http_port: int = 8765,
        record_dir: str | Path = "C:/adas_demo/sessions",
        khang_args: list[str] | None = None,
        host: str = "0.0.0.0",
        fake_sleep_s: float = 0.02,
    ) -> None:
        self.backend_name = backend
        self.tcp_port = int(tcp_port)
        self.http_port = int(http_port)
        self.record_dir = Path(record_dir)
        self.khang_args = list(khang_args or [])
        self.host = host
        self.fake_sleep_s = float(fake_sleep_s)
        self._stop = threading.Event()
        self.speed = LiveSpeed()
        self.gap_engine = GapEngine()
        self.frame_q: queue.Queue = queue.Queue(maxsize=2)
        self.dropped_frames = 0
        self._frames_by_id: dict[int, tuple[np.ndarray, float]] = {}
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
        self._client = {"device": None, "source": None, "connected": False, "seq": 0}
        self._session_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self._session_dir = self.record_dir / self._session_id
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

    def _enqueue_frame(self, frame_id: int, t_ns: int, rgb: np.ndarray, recv_t: float) -> None:
        item = (frame_id, t_ns, rgb, recv_t)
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
        self._frames_by_id[frame_id] = (rgb, recv_t)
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
            frame_id, t_ns, rgb, _recv = item
            yield Frame(frame_id=frame_id, t_ns=t_ns, rgb=rgb)

    def _on_result(self, result: FrameResult) -> None:
        now = time.perf_counter()
        speed = self.speed.speed(result.t_ns)
        gap = self.gap_engine.step(
            result.frame_id, result.t_ns, result.risk_rows, result.corridor_row, speed
        )
        recv_t = None
        pair = self._frames_by_id.get(result.frame_id)
        if pair is not None:
            rgb, recv_t = pair
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            bgr = np.zeros((360, 640, 3), dtype=np.uint8)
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
        e2e = None if recv_t is None else (now - recv_t) * 1000.0
        if e2e is not None:
            self._e2e_ms.append(e2e)
        for k, v in (result.stage_ms or {}).items():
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
                "e2e_latency_ms": e2e,
                "stage_ms": result.stage_ms,
            }
            self._metrics_fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
            self._metrics_fh.flush()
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
            return {
                "fps_in": self._fps(self._in_times),
                "fps_out": self._fps(self._out_times),
                "dropped_frames": self.dropped_frames,
                "e2e_latency_ms": {
                    "p50": _percentile(list(self._e2e_ms), 50),
                    "p95": _percentile(list(self._e2e_ms), 95),
                },
                "stage_ms": stage,
                "gap": dict(self._latest_gap),
                "lane": dict(self._latest_lane),
                "gpu": self._gpu,
                "client": dict(self._client),
                "session_id": self._session_id,
                "recording": str(self._session_dir),
                "n_results": self._n_results,
                "adverse": self.gap_engine.adverse,
                "note": NOTE,
            }

    def _open_recording(self) -> None:
        self._session_dir.mkdir(parents=True, exist_ok=True)
        if self._overlay_size is None:
            return
        w, h = self._overlay_size
        path = self._session_dir / "overlay.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = max(1.0, float(self._writer_fps))
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (int(w), int(h)))
        self._metrics_fh = (self._session_dir / "metrics.jsonl").open("w", encoding="utf-8")
        meta = {
            "session_id": self._session_id,
            "start": time.time(),
            "backend": self.backend_name,
            "args": self.khang_args,
            "note": NOTE,
        }
        (self._session_dir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _close_recording(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._metrics_fh is not None:
            self._metrics_fh.close()
            self._metrics_fh = None
        meta_path = self._session_dir / "session.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["end"] = time.time()
            meta["counts"] = {"n_in": self._n_in, "n_results": self._n_results, "dropped": self.dropped_frames}
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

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
                    if fps_hint:
                        try:
                            self._writer_fps = float(fps_hint)
                        except (TypeError, ValueError):
                            pass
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
                    self._enqueue_frame(fid, t_ns, rgb, time.perf_counter())
                elif mtype == "sensor":
                    for g in header.get("gps") or []:
                        self.speed.on_gps(g)
                    imu = header.get("imu") or []
                    if imu:
                        self.speed.on_imu(imu)
                elif mtype == "bye":
                    break
        finally:
            self._client["connected"] = False
            try:
                conn.close()
            except OSError:
                pass
            with self._client_lock:
                if self._client_sock is conn:
                    self._client_sock = None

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
        self._session_dir.mkdir(parents=True, exist_ok=True)
        if self.backend_name == "fake":
            self._backend = FakeBackend(sleep_s=self.fake_sleep_s)
        elif self.backend_name == "khang":
            argv = list(self.khang_args)
            if "--video" not in argv:
                argv = ["--video", f"live_{self._session_id}", *argv]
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
    ap.add_argument("--record-dir", type=Path, default=Path("C:/adas_demo/sessions"))
    ap.add_argument("--khang-args", type=str, default="", help="extra argv for KhangBackend")
    ap.add_argument("--host", default="0.0.0.0")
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
