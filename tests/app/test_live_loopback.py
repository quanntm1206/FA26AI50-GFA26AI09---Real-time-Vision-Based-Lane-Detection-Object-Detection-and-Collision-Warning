from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from adas_baselines.app.live_server import LiveApp
from adas_baselines.app.protocol import encode


def _jpeg(w: int = 320, h: int = 240, color=(40, 80, 120)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    assert ok
    return buf.tobytes()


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
    try:
        # wait for ports
        for _ in range(100):
            if app.tcp_port and app.http_port:
                break
            time.sleep(0.02)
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

        jpg = _jpeg()
        for i in range(30):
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
            time.sleep(0.03)
        send({"type": "bye"})
        sock.close()

        # wait for results
        deadline = time.time() + 20
        while time.time() < deadline:
            if app._n_results >= 25:
                break
            time.sleep(0.05)
        assert app._n_results >= 25

        import urllib.request
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{app.http_port}/api/health", timeout=5).read())
        assert health == {"ok": True}
        state = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{app.http_port}/api/state", timeout=5).read())
        assert "gap" in state
        assert "fps_in" in state or "fps_out" in state

        metrics_path = app._session_dir / "metrics.jsonl"
        # may still be open; stop flushes
    finally:
        app.stop()

    metrics_path = Path(app._session_dir) / "metrics.jsonl"
    assert metrics_path.is_file()
    lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 25

    overlay = Path(app._session_dir) / "overlay.mp4"
    assert overlay.is_file()
    assert overlay.stat().st_size > 0
