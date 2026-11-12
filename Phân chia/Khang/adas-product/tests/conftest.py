"""Shared fixtures. The two services both have an `app.py`, so each is loaded under a unique module name; their other
modules have unique names and are importable once the service folders are on sys.path."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "services" / "gateway", ROOT / "services" / "inference", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_app_module(service: str):
    name = f"{service}_app"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "services" / service / "app.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def png_bytes(w: int = 64, h: int = 48) -> bytes:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 1] = 120
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


MP4_HEAD = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"  # enough for the signature check


def make_record(frame_index: int = 0, level: int = 0, w: int = 1242, h: int = 375) -> dict:
    """What services/inference returns: ADAS to_json + width/height/frame_index/t_s/fuc_status."""
    return {
        "frame": frame_index, "t_ns": frame_index * 100_000_000,
        "objects": [{"track_id": 7, "cls": "car", "conf": 0.91, "box": [100.0, 120.0, 220.5, 200.0],
                     "z_m": 18.4, "z_lat_m": 18.1, "ttc_rate": 0.2, "ttc_s": None if level == 0 else 2.2,
                     "level": level, "in_path": True, "fuc_status": "warmup", "z_v2m_m": 18.4}],
        "lane": {"lanes": [[[10.0, 370.0], [300.5, 200.0]], [[800.0, 370.0], [600.0, 200.0]]], "ego_idx": [0, 1],
                 "marking": {"left": "solid", "right": "dashed"}, "state": {}, "events": []},
        "corridor_rule": "fixed", "fcw_level": level, "cutin_alert": False, "ego_speed_mps": None, "thw_s": None,
        "fcw_muted_low_speed": False,
        "ms": {"detect_track": 12.0, "lane": 20.0, "fusion": 0.5, "e2e": 21.0 + frame_index},
        "width": w, "height": h, "frame_index": frame_index, "t_s": frame_index * 0.1, "fuc_status": "warmup",
    }


class FakeInference:
    """httpx MockTransport handler standing in for the inference service."""

    def __init__(self, levels=(0, 0, 1, 1, 0, 2), delay: float = 0.0):
        self.levels, self.delay = list(levels), delay
        self.calls: list[tuple[str, str]] = []
        self.mode = "ok"  # ok | timeout | error500 | bad_image | down
        self.progress: dict[str, dict] = {}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        self.calls.append((req.method, path))
        if self.mode == "timeout":
            raise httpx.ReadTimeout("slow", request=req)
        if self.mode == "down":
            raise httpx.ConnectError("refused", request=req)
        if path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "models_loaded": True})
        if path == "/infer/frame":
            if self.mode == "error500":
                return httpx.Response(500, json={"detail": "boom"})
            if self.mode == "bad_image":
                return httpx.Response(400, json={"detail": "not a decodable image"})
            return httpx.Response(200, json=make_record())
        if path == "/infer/video":
            body = json.loads(req.content)
            if self.delay:
                time.sleep(self.delay)
            if self.mode == "error500":
                return httpx.Response(500, json={"detail": "video inference failed"})
            out = Path(body["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "frames.jsonl", "w", encoding="utf-8") as f:
                for i, lvl in enumerate(self.levels):
                    f.write(json.dumps(make_record(i, lvl)) + "\n")
            (out / "overlay.mp4").write_bytes(MP4_HEAD + b"\x00" * 2048)
            return httpx.Response(200, json={"job_id": body["job_id"], "n_frames": len(self.levels), "codec": "h264"})
        if path.startswith("/infer/progress/"):
            return httpx.Response(404, json={"detail": "unknown job"})
        return httpx.Response(404)


@pytest.fixture
def fake():
    return FakeInference()


@pytest.fixture
def make_gateway(tmp_path, fake):
    """Factory: (settings overrides) -> TestClient on a gateway with a file sqlite DB and the fake inference."""
    gw = load_app_module("gateway")
    from settings import Settings
    from starlette.testclient import TestClient

    opened = []
    counter = itertools.count()

    def factory(start_workers=True, db_url=None, **kw):
        if db_url is None:  # per-call file DB: request + worker threads get separate pooled connections (as with Postgres)
            db_url = f"sqlite:///{(tmp_path / f'gw_{next(counter)}.db').as_posix()}"
        s = Settings(database_url=db_url, shared_dir=tmp_path / "shared", progress_poll_s=0.05, retry_after_s=7, **kw)
        app = gw.create_app(s, transport=httpx.MockTransport(fake), start_workers=start_workers)
        c = TestClient(app)
        c.__enter__()
        opened.append(c)
        return c

    yield factory
    for c in opened:
        c.__exit__(None, None, None)


def wait_job(client, job_id: str, timeout: float = 10.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200, f"GET /api/jobs/{job_id} -> {r.status_code}: {r.text}"
        j = r.json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")
