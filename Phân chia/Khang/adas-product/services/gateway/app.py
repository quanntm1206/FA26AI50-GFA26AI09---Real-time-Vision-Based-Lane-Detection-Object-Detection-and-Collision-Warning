"""Gateway (FastAPI, port 8000). Swagger at /docs.

  POST /api/frame            multipart file (jpg/png) -> objects, lanes, fcw_level, fuc_status, ms (e2e number), ms_detail   (?session_id= keeps tracking)
  POST /api/jobs             multipart file (mp4) -> {job_id}; 503 + Retry-After when the queue is full
  GET  /api/jobs/{id}        status / progress / video_url / summary
  GET  /api/jobs/{id}/frames per-frame records (offset, limit);  GET /api/jobs/{id}/video overlay.mp4
  GET  /api/history, POST /api/feedback, GET /healthz, GET /metrics
Run: uvicorn app:app_factory --factory --port 8000   (from services/gateway, DATABASE_URL / INFERENCE_URL in the env)
"""

from __future__ import annotations

import logging
import queue
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
from db import Database
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from inference_client import InferenceClient, InferenceRejected, InferenceUnavailable
from ingest import read_limited, save_video_limited, validate_image
from jobs import JobManager, job_paths
from mapping import map_record
from models import Feedback, Item, JobFrame
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
    generate_latest,
)
from schemas import (
    FeedbackIn,
    FrameResponse,
    HistoryItem,
    JobCreated,
    JobFrameOut,
    JobOut,
    Ok,
)
from settings import Settings, get_settings
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

log = logging.getLogger("gateway")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)  # B5: seconds


def iso(dt: datetime) -> str:
    """UTC ISO-8601 with Z (SQLite returns naive datetimes: they were stored as UTC)."""
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.isoformat().replace("+00:00", "Z")


def create_app(settings: Settings | None = None, db: Database | None = None,
               transport: httpx.BaseTransport | None = None, start_workers: bool = True) -> FastAPI:
    cfg = settings or get_settings()
    database = db or Database(cfg.database_url)
    client = InferenceClient(cfg.inference_url, cfg.inference_timeout_s, cfg.job_timeout_s, transport=transport)
    manager = JobManager(cfg, database, client)

    reg = CollectorRegistry()
    ProcessCollector(registry=reg)  # process_resident_memory_bytes, cpu (Linux /proc)
    m_lat = Histogram("gateway_request_seconds", "Request latency", ["route", "method"], buckets=LATENCY_BUCKETS,
                      registry=reg)
    m_req = Counter("gateway_requests_total", "Requests by route and status code", ["route", "method", "status"],
                    registry=reg)
    m_inf_err = Counter("gateway_inference_errors_total", "Failed calls to the inference service", registry=reg)
    m_queue = Gauge("gateway_queue_length", "Jobs waiting in the queue", registry=reg)
    m_queue.set_function(lambda: manager.q.qsize())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            database.create_all()
        except Exception:  # noqa: BLE001 - gateway still serves frames without a DB
            log.warning("database not reachable at startup", exc_info=True)
        if start_workers:
            manager.start()
        yield
        manager.shutdown()
        client.close()
        database.dispose()

    app = FastAPI(title="ADAS gateway", version="1.0", lifespan=lifespan)
    app.state.db, app.state.manager, app.state.client, app.state.settings = database, manager, client, cfg
    app.add_middleware(CORSMiddleware, allow_origins=cfg.cors_list, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def metrics_mw(request: Request, call_next):
        t0, status = time.perf_counter(), 500
        try:
            resp = await call_next(request)
            status = resp.status_code
            return resp
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            m_lat.labels(path, request.method).observe(time.perf_counter() - t0)
            m_req.labels(path, request.method, str(status)).inc()

    @app.exception_handler(SQLAlchemyError)
    async def db_error(_: Request, exc: SQLAlchemyError):
        log.warning("database error: %s", exc)
        return JSONResponse({"detail": "database unavailable"}, status_code=503,
                            headers={"Retry-After": str(cfg.retry_after_s)})

    def unavailable(e: Exception) -> HTTPException:
        m_inf_err.inc()
        return HTTPException(503, str(e), headers={"Retry-After": str(cfg.retry_after_s)})

    # ---- frame --------------------------------------------------------------------------------
    @app.post("/api/frame", response_model=FrameResponse, tags=["frame"])
    def post_frame(file: UploadFile = File(...), session_id: str | None = Query(default=None, max_length=64)):
        """One image -> detections with distance / TTC / warning level, lane polylines, FCW level.
        Without `session_id` the frame is analysed alone (TTC needs history: it is null). With a `session_id`, frames
        of the same id share tracking and TTC filters. `history_saved=false` means the DB was down: result still valid."""
        data = read_limited(file.file, int(cfg.max_image_mb * (1 << 20)))
        validate_image(data)
        try:
            rec = client_frame(data, session_id)
        except InferenceRejected as e:
            raise HTTPException(422 if e.status == 400 else e.status, e.detail) from e
        except InferenceUnavailable as e:
            raise unavailable(e) from e
        out = map_record(rec)
        out.update(frame_id=uuid.uuid4().hex, width=int(rec["width"]), height=int(rec["height"]), history_saved=True)
        try:
            with database.session() as s:
                s.add(Item(id=out["frame_id"], kind="frame", filename=(file.filename or None),
                           fcw_level=out["fcw_level"], result={k: v for k, v in out.items() if k != "history_saved"}))
        except Exception:  # noqa: BLE001 - DB down must not lose the result
            log.warning("history not saved", exc_info=True)
            out["history_saved"] = False
        return out

    def client_frame(data: bytes, session_id: str | None) -> dict:
        return client.frame(data, session_id)

    # ---- jobs ---------------------------------------------------------------------------------
    def queue_full() -> HTTPException:
        return HTTPException(503, "job queue is full, retry later", headers={"Retry-After": str(cfg.retry_after_s)})

    @app.post("/api/jobs", response_model=JobCreated, status_code=202, tags=["jobs"])
    def post_job(file: UploadFile = File(...)):
        """Upload an mp4; it is analysed in the background (poll GET /api/jobs/{id})."""
        if manager.full:  # reject before receiving a large body
            raise queue_full()
        job_id = uuid.uuid4().hex
        src, _ = job_paths(cfg, job_id)
        save_video_limited(file.file, src, int(cfg.max_video_mb * (1 << 20)))
        try:
            with database.session() as s:
                s.add(Item(id=job_id, kind="job", filename=(file.filename or None), status="queued", progress=0.0))
            manager.submit(job_id)
        except queue.Full:
            with database.session() as s:
                s.delete(s.get(Item, job_id))
            src.unlink(missing_ok=True)
            raise queue_full() from None
        except Exception:
            src.unlink(missing_ok=True)
            raise
        return {"job_id": job_id}

    def get_job(job_id: str) -> Item:
        with database.session() as s:
            it = s.get(Item, job_id)
        if it is None or it.kind != "job":
            raise HTTPException(404, "unknown job")
        return it

    @app.get("/api/jobs/{job_id}", response_model=JobOut, tags=["jobs"])
    def job_status(job_id: str):
        it = get_job(job_id)
        return {"status": it.status, "progress": it.progress or 0.0, "n_frames": it.n_frames,
                "video_url": f"/api/jobs/{job_id}/video" if it.status == "done" else None,
                "summary": it.summary, "error": it.error}

    @app.get("/api/jobs/{job_id}/frames", response_model=list[JobFrameOut], tags=["jobs"])
    def job_frames(job_id: str, offset: int = Query(0, ge=0),
                   limit: int = Query(100, ge=1)):
        get_job(job_id)
        limit = min(limit, cfg.frames_page_max)
        with database.session() as s:
            rows = s.scalars(select(JobFrame.record).where(JobFrame.item_id == job_id)
                             .order_by(JobFrame.frame_index).offset(offset).limit(limit)).all()
        return rows

    @app.get("/api/jobs/{job_id}/video", tags=["jobs"])
    def job_video(job_id: str):
        it = get_job(job_id)
        if it.status != "done" or not it.video_path:
            raise HTTPException(409, f"job is {it.status}")
        return FileResponse(it.video_path, media_type="video/mp4", filename="overlay.mp4",
                            content_disposition_type="inline")

    # ---- history / feedback ---------------------------------------------------------------------
    @app.get("/api/history", response_model=list[HistoryItem], tags=["history"])
    def history(limit: int = Query(50, ge=1)):
        limit = min(limit, cfg.history_max)
        with database.session() as s:
            items = s.scalars(select(Item).order_by(Item.created_at.desc(), Item.id).limit(limit)).all()
            fb: dict[str, str | None] = {}
            if items:
                rows = s.execute(select(Feedback.item_id, Feedback.thumbs)
                                 .where(Feedback.item_id.in_([i.id for i in items]))
                                 .order_by(Feedback.id)).all()
                for item_id, thumbs in rows:  # latest row wins
                    fb[item_id] = thumbs
        return [{"id": i.id, "kind": i.kind, "created_at": iso(i.created_at), "filename": i.filename,
                 "fcw_level": i.fcw_level, "feedback": fb.get(i.id)} for i in items]

    @app.post("/api/feedback", response_model=Ok, tags=["history"])
    def post_feedback(body: FeedbackIn):
        with database.session() as s:
            it = s.get(Item, body.item_id)
            if it is None:
                raise HTTPException(404, "unknown item_id")
            if it.kind == "job" and body.frame_index is not None and it.n_frames is not None \
                    and body.frame_index >= it.n_frames:
                raise HTTPException(422, "frame_index out of range")
            s.add(Feedback(item_id=body.item_id, frame_index=body.frame_index, thumbs=body.thumbs,
                           corrected_level=body.corrected_level, wrong_track_ids=body.wrong_track_ids,
                           note=body.note))
        return {"ok": True}

    # ---- ops ----------------------------------------------------------------------------------
    @app.get("/healthz", tags=["ops"])
    def healthz():
        db_ok = database.ping()
        try:
            inf = {"ok": True, **client.healthz()}
        except (InferenceUnavailable, InferenceRejected) as e:
            inf = {"ok": False, "detail": str(e)}
        return {"status": "ok" if db_ok and inf["ok"] else "degraded", "gateway": {"ok": True},
                "inference": inf, "db": {"ok": db_ok}, "queue": {"length": manager.q.qsize(), "max": cfg.max_queue}}

    @app.get("/metrics", tags=["ops"])
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app


def app_factory() -> FastAPI:
    return create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app_factory(), host="0.0.0.0", port=8000)  # noqa: S104
