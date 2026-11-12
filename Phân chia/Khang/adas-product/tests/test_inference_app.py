"""Inference FastAPI app with a stub engine (no models, no torch)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from conftest import load_app_module, make_record, png_bytes
from starlette.testclient import TestClient


class StubEngine:
    def __init__(self):
        self.observer = None
        self.sessions_seen: list[str | None] = []
        self.fail = False

    def decode_image(self, data):
        import numpy as np
        from engine import decode_image

        img = decode_image(data)
        assert isinstance(img, np.ndarray)
        return img

    def process_frame(self, bgr, session_id=None):
        self.sessions_seen.append(session_id)
        if self.fail:
            raise RuntimeError("cuda out of memory")
        rec = make_record(w=bgr.shape[1], h=bgr.shape[0])
        if self.observer:
            self.observer(rec)
        return rec

    def run_video(self, path, out_dir, camera=None, progress=None):
        if self.fail:
            raise RuntimeError("decode failed")
        for i in range(1, 4):
            progress(i, 3)
            time.sleep(0.01)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "frames.jsonl").write_text(json.dumps(make_record()) + "\n")
        return {"n_frames": 3, "codec": "h264", "out_dir": out_dir}

    def info(self):
        return {"models_loaded": True, "device": "cpu", "detector_backend": "pt", "vendor": {"ok": True},
                "lane_providers": ["CPUExecutionProvider"]}

    def close(self):
        pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    mod = load_app_module("inference")
    eng = StubEngine()
    with TestClient(mod.create_app(eng)) as c:
        c.stub, c.shared = eng, tmp_path
        yield c


def test_frame_ok_and_session_forwarding(client):
    r = client.post("/infer/frame", content=png_bytes(80, 60), params={"session_id": "s1"})
    assert r.status_code == 200
    j = r.json()
    assert (j["width"], j["height"]) == (80, 60) and j["objects"][0]["cls"] == "car"
    assert client.stub.sessions_seen == ["s1"]


def test_frame_bad_bodies(client):
    assert client.post("/infer/frame", content=b"").status_code == 400
    assert client.post("/infer/frame", content=b"definitely not an image").status_code == 400


def test_frame_engine_error_counted(client):
    client.stub.fail = True
    assert client.post("/infer/frame", content=png_bytes()).status_code == 500
    assert "adas_inference_errors_total 1.0" in client.get("/metrics").text


def test_video_job_progress_and_path_guard(client):
    src = client.shared / "in.mp4"
    src.write_bytes(b"x")
    out = client.shared / "out"
    r = client.post("/infer/video", json={"path": str(src), "out_dir": str(out), "job_id": "j1"})
    assert r.status_code == 200 and r.json()["n_frames"] == 3
    p = client.get("/infer/progress/j1").json()
    assert p["status"] == "done" and p["n_done"] == 3
    assert client.get("/infer/progress/zzz").status_code == 404
    assert (out / "frames.jsonl").exists()
    # path outside the shared volume, and a missing file
    assert client.post("/infer/video", json={"path": "/etc/passwd", "out_dir": str(out)}).status_code == 403
    assert client.post("/infer/video", json={"path": str(client.shared / "no.mp4"), "out_dir": str(out)}).status_code == 404


def test_video_error_status(client):
    src = client.shared / "in.mp4"
    src.write_bytes(b"x")
    client.stub.fail = True
    r = client.post("/infer/video", json={"path": str(src), "out_dir": str(client.shared / "o"), "job_id": "j2"})
    assert r.status_code == 500
    assert client.get("/infer/progress/j2").json()["status"] == "error"


def test_healthz_and_metrics(client):
    h = client.get("/healthz").json()
    assert h["status"] == "ok" and h["models_loaded"] and h["vendor"]["ok"]
    client.post("/infer/frame", content=png_bytes())
    m = client.get("/metrics").text
    for stage in ("detect_track", "lane", "fusion", "e2e"):
        assert f'adas_stage_ms_count{{stage="{stage}"}} 1.0' in m
    assert "adas_frames_total 1.0" in m
    assert "adas_process_rss_bytes" in m and "adas_gpu_memory_used_bytes" in m
