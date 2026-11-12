"""Inference service (FastAPI, port 9000). `create_app(engine)` takes any object with the Engine interface (tests pass a stub).

  POST /infer/frame            raw image bytes (+ ?session_id= to keep tracking across frames) -> record
  POST /infer/video            {path, out_dir, camera?, job_id?} on the shared volume -> frames.jsonl + overlay.mp4
  GET  /infer/progress/{job}   {status, n_done, n_total, error}
  GET  /healthz, GET /metrics
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

STAGES = ("detect_track", "lane", "fusion", "e2e")
MS_BUCKETS = (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 250, 500, 1000, 2500)  # B5: latency buckets (ms)


def shared_dir() -> Path | None:
    p = os.environ.get("SHARED_DIR")
    return Path(p).resolve() if p else None


def inside_shared(p: str) -> Path:
    """Resolve p; if SHARED_DIR is set it must be inside it (no path traversal through the API)."""
    q = Path(p).resolve()
    root = shared_dir()
    if root is not None and root != q and root not in q.parents:
        raise HTTPException(403, f"path outside the shared volume: {p}")
    return q


class VideoRequest(BaseModel):
    path: str
    out_dir: str
    camera: str | dict | None = None
    job_id: str | None = None


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.stage_ms = Histogram("adas_stage_ms", "Pipeline stage latency (ms), from r['ms']", ["stage"],
                                  buckets=MS_BUCKETS, registry=self.registry)
        self.frames = Counter("adas_frames_total", "Frames processed", registry=self.registry)
        self.errors = Counter("adas_inference_errors_total", "Inference errors", registry=self.registry)
        self.gpu_used = Gauge("adas_gpu_memory_used_bytes", "GPU memory used", registry=self.registry)
        self.gpu_total = Gauge("adas_gpu_memory_total_bytes", "GPU memory total", registry=self.registry)
        self.gpu_util = Gauge("adas_gpu_utilization_percent", "GPU utilization (NVML)", registry=self.registry)
        self.rss = Gauge("adas_process_rss_bytes", "Process resident set size", registry=self.registry)

    def observe(self, rec: dict) -> None:
        self.frames.inc()
        for st in STAGES:
            v = (rec.get("ms") or {}).get(st)
            if v is not None:
                self.stage_ms.labels(stage=st).observe(v)

    def refresh(self) -> None:
        try:
            import psutil

            self.rss.set(psutil.Process().memory_info().rss)
        except Exception:  # noqa: BLE001, S110 - metric is optional
            pass
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self.gpu_util.set(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            self.gpu_used.set(mem.used)
            self.gpu_total.set(mem.total)
        except Exception:  # noqa: BLE001, S110 - no NVIDIA driver / pynvml: gauges stay at 0
            pass


def create_app(engine=None) -> FastAPI:
    metrics = Metrics()
    jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eng = engine
        if eng is None:
            from engine import Engine  # imported here: heavy (torch, ultralytics)

            eng = Engine(observer=metrics.observe)
        elif hasattr(eng, "observer") and eng.observer is None:
            eng.observer = metrics.observe
        app.state.engine = eng
        yield
        eng.close()

    app = FastAPI(title="ADAS inference", version="1.0", lifespan=lifespan)
    app.state.metrics, app.state.jobs = metrics, jobs

    @app.post("/infer/frame")
    async def infer_frame(request: Request, session_id: str | None = None):
        data = await request.body()
        if not data:
            raise HTTPException(400, "empty body")
        from_engine = request.app.state.engine
        try:
            img = _decode(from_engine, data)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        try:
            return await run_in_threadpool(from_engine.process_frame, img, session_id)
        except ValueError as e:  # e.g. frame size changed inside a session
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # noqa: BLE001
            metrics.errors.inc()
            raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}") from e

    @app.post("/infer/video")
    def infer_video(req: VideoRequest, request: Request):
        eng = request.app.state.engine
        src, out = inside_shared(req.path), inside_shared(req.out_dir)
        if not src.is_file():
            raise HTTPException(404, f"video not found: {req.path}")
        job = req.job_id or os.urandom(8).hex()
        with jobs_lock:
            if job in jobs and jobs[job]["status"] == "running":
                raise HTTPException(409, f"job {job} already running")
            jobs[job] = {"status": "running", "n_done": 0, "n_total": 0, "error": None}
            while len(jobs) > 256:  # B5: bounded progress table, oldest finished first
                jobs.pop(next(iter(jobs)))

        def on_progress(n, total):
            jobs[job].update(n_done=n, n_total=total)

        try:
            res = eng.run_video(str(src), str(out), req.camera, on_progress)
        except Exception as e:  # noqa: BLE001
            metrics.errors.inc()
            jobs[job].update(status="error", error=f"{type(e).__name__}: {e}")
            raise HTTPException(500, f"video inference failed: {type(e).__name__}: {e}") from e
        jobs[job].update(status="done", n_done=res["n_frames"], n_total=res["n_frames"])
        return {"job_id": job, **res}

    @app.get("/infer/progress/{job}")
    def progress(job: str):
        j = jobs.get(job)
        if j is None:
            raise HTTPException(404, "unknown job")
        return {"job_id": job, **j}

    @app.get("/healthz")
    def healthz(request: Request):
        eng = getattr(request.app.state, "engine", None)
        if eng is None:
            return Response(status_code=503, content="engine not loaded")
        return {"status": "ok", **eng.info()}

    @app.get("/metrics")
    def metrics_endpoint():
        metrics.refresh()
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def _decode(engine, data: bytes):
    dec = getattr(engine, "decode_image", None)
    if dec is not None:
        return dec(data)
    from engine import decode_image

    return decode_image(data)


def app_factory() -> FastAPI:  # uvicorn --factory app:app_factory
    return create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app_factory(), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "9000")))  # noqa: S104
