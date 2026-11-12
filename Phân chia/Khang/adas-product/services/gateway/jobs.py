"""Bounded job queue + background workers. A worker takes a job id, asks the inference service to process the uploaded
video (shared volume), then loads frames.jsonl into job_frames and computes the summary."""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import statistics
import threading
from pathlib import Path

from db import Database
from inference_client import InferenceClient, InferenceRejected, InferenceUnavailable
from mapping import map_record
from models import Item, JobFrame
from settings import Settings

log = logging.getLogger("gateway.jobs")
BATCH = 500  # B5: job_frames rows per DB transaction


def job_paths(settings: Settings, job_id: str) -> tuple[Path, Path]:
    """(uploaded source, output dir) on the shared volume."""
    return settings.shared_dir / "uploads" / f"{job_id}.mp4", settings.shared_dir / "jobs" / job_id


class JobManager:
    def __init__(self, settings: Settings, db: Database, client: InferenceClient):
        self.settings, self.db, self.client = settings, db, client
        self.q: queue.Queue[str] = queue.Queue(maxsize=settings.max_queue)
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []

    # -- lifecycle ----------------------------------------------------------------------------
    def start(self, workers: int | None = None) -> None:
        self._fail_interrupted()
        for i in range(workers if workers is not None else self.settings.job_workers):
            t = threading.Thread(target=self._loop, name=f"job-worker-{i}", daemon=True)
            t.start()
            self.threads.append(t)

    def shutdown(self) -> None:
        self.stop.set()
        for t in self.threads:
            t.join(timeout=2.0)

    def _fail_interrupted(self) -> None:
        """Jobs left queued/running by a previous process cannot continue: mark them as errors."""
        try:
            with self.db.session() as s:
                for it in s.query(Item).filter(Item.kind == "job", Item.status.in_(("queued", "running"))):
                    it.status, it.error = "error", "interrupted by gateway restart"
        except Exception:  # noqa: BLE001 - DB may be down at boot; endpoints report it
            log.warning("could not clean up interrupted jobs", exc_info=True)

    # -- queue --------------------------------------------------------------------------------
    @property
    def full(self) -> bool:
        return self.q.full()

    def submit(self, job_id: str) -> None:
        self.q.put_nowait(job_id)  # raises queue.Full

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                job_id = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.run(job_id)
            except Exception:  # noqa: BLE001 - never kill the worker
                log.exception("job %s crashed", job_id)

    # -- one job ------------------------------------------------------------------------------
    def _set(self, job_id: str, **fields) -> None:
        with self.db.session() as s:
            it = s.get(Item, job_id)
            for k, v in fields.items():
                setattr(it, k, v)

    def run(self, job_id: str) -> None:
        src, out = job_paths(self.settings, job_id)
        self._set(job_id, status="running", progress=0.0)
        done = threading.Event()
        poller = threading.Thread(target=self._poll, args=(job_id, done), daemon=True)
        poller.start()
        try:
            self.client.video(job_id, str(src), str(out))
            done.set()
            poller.join(timeout=2.0)
            summary, n = self._ingest(job_id, out / "frames.jsonl")
            self._set(job_id, status="done", progress=1.0, n_frames=n, summary=summary,
                      fcw_level=summary["max_level"], out_dir=str(out), video_path=str(out / "overlay.mp4"))
        except (InferenceUnavailable, InferenceRejected) as e:
            self._fail(job_id, str(getattr(e, "detail", e)))
        except Exception as e:  # noqa: BLE001
            log.exception("job %s failed", job_id)
            self._fail(job_id, f"{type(e).__name__}: {e}")
        finally:
            done.set()
            src.unlink(missing_ok=True)  # the overlay + frames are kept, the upload is not

    def _fail(self, job_id: str, msg: str) -> None:
        try:
            self._set(job_id, status="error", error=msg[:500])
        except Exception:  # noqa: BLE001
            log.warning("could not record error of job %s", job_id, exc_info=True)

    def _poll(self, job_id: str, done: threading.Event) -> None:
        while not done.wait(self.settings.progress_poll_s):
            p = self.client.progress(job_id)
            if p and p.get("n_total"):
                with contextlib.suppress(Exception):  # progress is best effort
                    self._set(job_id, progress=min(0.99, p["n_done"] / p["n_total"]), n_frames=p["n_total"])

    def _ingest(self, job_id: str, jsonl: Path) -> tuple[dict, int]:
        """frames.jsonl -> job_frames (batched, streamed: memory stays flat for long videos) + summary."""
        n, events, in_event, max_level, e2e = 0, 0, False, 0, []
        batch: list[JobFrame] = []

        def flush():
            with self.db.session() as s:
                s.add_all(batch)
            batch.clear()

        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                m = map_record(rec)
                idx, t_s = int(rec["frame_index"]), float(rec["t_s"])
                lvl = m["fcw_level"]
                events += lvl >= 1 and not in_event
                in_event = lvl >= 1
                max_level = max(max_level, lvl)
                if "e2e" in m["ms"]:
                    e2e.append(m["ms"]["e2e"])
                batch.append(JobFrame(item_id=job_id, frame_index=idx, t_s=t_s, fcw_level=lvl,
                                      max_obj_level=max((o["level"] for o in m["objects"]), default=0),
                                      ms_e2e=m["ms"].get("e2e"), record={**m, "frame_index": idx, "t_s": t_s}))
                n += 1
                if len(batch) >= BATCH:
                    flush()
        if batch:
            flush()
        summary = {"fcw_events": events, "max_level": max_level,
                   "ms_p50": round(statistics.median(e2e), 2) if e2e else None}
        return summary, n
