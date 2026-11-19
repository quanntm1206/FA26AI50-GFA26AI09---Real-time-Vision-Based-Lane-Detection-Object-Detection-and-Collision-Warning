from __future__ import annotations

import json
import socket
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from adas_baselines.app.live_server import LiveApp
from adas_baselines.app.protocol import encode


def _jpeg(w: int = 320, h: int = 240, color=(40, 80, 120)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    assert ok
    return buf.tobytes()


def _wait_until(pred, timeout_s: float = 30.0, interval_s: float = 0.05) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval_s)
    return False


def test_live_loopback(tmp_path: Path):
    app = LiveApp(
        backend="fake",
        tcp_port=0,
        http_port=0,
        record_dir=tmp_path / "sessions",
        host="127.0.0.1",
        fake_sleep_s=0.005,
    )
    app.start()
    session_dir = None
    metrics_path = None
    try:
        assert _wait_until(lambda: app.tcp_port > 0 and app.http_port > 0, timeout_s=10.0)
        assert app.tcp_port > 0 and app.http_port > 0

        sock = socket.create_connection(("127.0.0.1", app.tcp_port), timeout=5)
        seq = 0
        t0 = time.monotonic_ns()

        def send(header: dict, payload: bytes = b""):
            nonlocal seq
            h = dict(header)
            h.setdefault("session", "loopback")
            h.setdefault("seq", seq)
            h.setdefault("t_ns", time.monotonic_ns() - t0)
            sock.sendall(encode(h, payload))
            seq += 1

        send({
            "type": "hello",
            "device": "test",
            "camera": None,
            "source": "sim",
            "fps_hint": 20,
        })
        assert _wait_until(lambda: app._session_dir is not None, timeout_s=5.0)

        jpg = _jpeg()
        target = 30
        i = 0
        while i < target:
            before = app._n_results
            send({
                "type": "sensor",
                "gps": [{
                    "t_ns": time.monotonic_ns() - t0,
                    "speed_mps": 50.0 / 3.6,
                    "speed_acc_mps": 0.1,
                    "lat": 0.0,
                    "lon": 0.0,
                    "h_acc_m": 1.0,
                    "bearing_deg": 0.0,
                }],
                "imu": [],
            })
            send({
                "type": "frame",
                "frame_id": i,
                "w": 320,
                "h": 240,
            }, jpg)
            i += 1
            if i < target:
                _wait_until(lambda b=before: app._n_results > b, timeout_s=2.0, interval_s=0.01)

        send({"type": "bye"})
        sock.close()

        assert _wait_until(lambda: app._n_results >= 25, timeout_s=30.0)
        assert app._n_results >= 25

        health = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{app.http_port}/api/health", timeout=5).read())
        assert health == {"ok": True}
        state = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{app.http_port}/api/state", timeout=5).read())
        assert "gap" in state
        assert "fps_in" in state or "fps_out" in state
        assert "server_e2e_latency_ms" in state
        assert "last_session" in state
        evidence = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{app.http_port}/api/evidence", timeout=5).read())
        assert "state" in evidence and "summary_60s" in evidence
        snap = urllib.request.urlopen(
            f"http://127.0.0.1:{app.http_port}/api/snapshot.jpg", timeout=5)
        assert snap.headers.get_content_type() == "image/jpeg"
        assert len(snap.read()) > 100

        session_dir = Path(app._session_dir)
        metrics_path = session_dir / "metrics.jsonl"
    finally:
        app.stop()

    assert session_dir is not None and metrics_path is not None
    assert _wait_until(lambda: metrics_path.is_file() and metrics_path.stat().st_size > 0, timeout_s=10.0)
    lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 25

    overlay = session_dir / "overlay.mp4"
    assert overlay.is_file()
    assert overlay.stat().st_size > 0
