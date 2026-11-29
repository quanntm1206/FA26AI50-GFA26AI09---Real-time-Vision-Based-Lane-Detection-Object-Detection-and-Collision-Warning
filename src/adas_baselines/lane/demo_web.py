"""Single-user localhost web UI for the bounded Lane-only video demo."""

from __future__ import annotations

import hmac
import json
from pathlib import Path
import secrets
import shutil
import tempfile
from threading import Lock, Thread
import time
from typing import Callable
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from .demo_video import UfldOnnxPredictor, VideoLimits, _sha256, audit_demo_run, probe_video, process_video


def _observation_for_job(manifest: dict) -> dict:
    """Keep pre-v2 runs visible without inventing unrecorded coverage."""
    if manifest.get("schema") == "quan-lane-demo-v2":
        return manifest["lane_observation"]
    return {
        "frames_with_lane_geometry": None,
        "frames_without_lane_geometry": None,
        "fraction_with_lane_geometry": None,
        "claim_scope": "not_recorded_legacy",
    }


def create_app(
    *, artifact_root: Path, model_path: Path, model_sha256: str,
    predictor_factory: Callable[[Path], object] = UfldOnnxPredictor,
    synchronous: bool = False,
    limits: VideoLimits = VideoLimits(),
) -> Flask:
    app = Flask(__name__, template_folder="demo_templates",
                static_folder="demo_templates/static")
    app.config["MAX_CONTENT_LENGTH"] = limits.max_bytes + 1024 * 1024
    app.config["JSON_SORT_KEYS"] = False
    root = Path(artifact_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    lock = Lock()
    jobs: dict[str, dict] = {}
    job_time: dict[str, int] = {}
    integrity: dict[str, dict] = {}
    active = {"value": False}
    runs_root = root / "runs"
    if runs_root.is_dir():
        current_model = Path(model_path)
        current_model_digest = _sha256(current_model) if current_model.is_file() else None
        candidates = sorted(runs_root.iterdir(), key=lambda path: path.lstat().st_mtime,
                            reverse=True)[:10]
        for candidate in candidates:
            if (candidate.is_symlink() or not candidate.is_dir() or len(candidate.name) != 32
                    or any(c not in "0123456789abcdef" for c in candidate.name)):
                continue
            job_time[candidate.name] = candidate.stat().st_mtime_ns
            audit = audit_demo_run(candidate)
            if audit["status"] != "complete":
                jobs[candidate.name] = {"job_id": candidate.name, "status": "incomplete",
                                        "error": "PERSISTED_RUN_AUDIT_FAILED"}
                continue
            manifest = json.loads((candidate / "run_manifest.json").read_text(encoding="utf-8"))
            if (manifest.get("model_sha256") != model_sha256
                    or current_model_digest != model_sha256):
                jobs[candidate.name] = {"job_id": candidate.name, "status": "incomplete",
                                        "error": "PERSISTED_MODEL_HASH_MISMATCH"}
                continue
            upload_dir = root / "uploads" / candidate.name
            sources = list(upload_dir.glob("source.*")) if upload_dir.is_dir() else []
            if (len(sources) != 1 or sources[0].is_symlink()
                    or sources[0].suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}
                    or _sha256(sources[0]) != manifest.get("source_sha256")):
                jobs[candidate.name] = {"job_id": candidate.name, "status": "incomplete",
                                        "error": "PERSISTED_SOURCE_HASH_MISMATCH"}
                continue
            jobs[candidate.name] = {
                "job_id": candidate.name, "status": "complete",
                "processed_frames": manifest["processed_frames"],
                "lane_observation": _observation_for_job(manifest),
                "input_domain": manifest["input_domain"],
                "source_sha256": manifest["source_sha256"],
                "model_sha256": manifest["model_sha256"],
            }
            integrity[candidate.name] = {
                "manifest_sha256": _sha256(candidate / "run_manifest.json"),
                "artifacts": dict(manifest["artifacts"]),
            }

    @app.after_request
    def local_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; media-src 'self'; connect-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="UPLOAD_TOO_LARGE"), 413

    @app.get("/")
    def index():
        return render_template("lane_demo.html", demo_token=token,
                               max_mb=limits.max_bytes // (1024 * 1024),
                               max_bytes=limits.max_bytes,
                               max_duration=int(limits.max_duration_s))

    @app.post("/api/jobs")
    def submit():
        supplied = request.headers.get("X-Demo-Token", "")
        if not hmac.compare_digest(supplied, token):
            return jsonify(error="INVALID_TOKEN"), 403
        estimated_upload = request.content_length or limits.max_bytes
        required_free = max(2 * 1024 ** 3, estimated_upload * 3)
        if (shutil.disk_usage(root).free < required_free
                or shutil.disk_usage(tempfile.gettempdir()).free < required_free):
            return jsonify(error="DISK_SPACE_LOW", required_free_bytes=required_free), 507
        upload = request.files.get("video")
        if upload is None or not upload.filename:
            return jsonify(error="VIDEO_REQUIRED"), 400
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
            return jsonify(error="UNSUPPORTED_VIDEO_TYPE"), 400
        with lock:
            if active["value"]:
                return jsonify(error="DEMO_BUSY"), 429
            active["value"] = True
        job_id = uuid4().hex
        upload_dir = root / "uploads" / job_id
        source = upload_dir / ("source" + suffix)
        try:
            upload_dir.mkdir(parents=True)
            upload.save(source)
            probe_video(source, limits)
        except OSError as exc:
            with lock:
                active["value"] = False
            return jsonify(error="ARTIFACT_STORAGE_UNAVAILABLE", detail=str(exc)), 507
        except ValueError as exc:
            with lock:
                active["value"] = False
            return jsonify(error="INVALID_VIDEO", detail=str(exc)), 400
        except Exception:
            app.logger.exception("video upload probe failed")
            with lock:
                active["value"] = False
            return jsonify(error="VIDEO_PROBE_FAILED"), 500
        run_dir = root / "runs" / job_id
        with lock:
            jobs[job_id] = {"job_id": job_id, "status": "processing", "processed_frames": 0}
            job_time[job_id] = time.time_ns()

        def run() -> None:
            try:
                model = Path(model_path)
                if not model.is_file() or _sha256(model) != model_sha256:
                    run_dir.mkdir(parents=True, exist_ok=False)
                    (run_dir / "run_manifest.json").write_text(
                        json.dumps({"schema": "quan-lane-demo-v1", "status": "incomplete",
                                    "reason_codes": ["MODEL_HASH_MISMATCH"],
                                    "warnings_enabled": False}) + "\n", encoding="utf-8")
                    raise ValueError("MODEL_HASH_MISMATCH")
                predictor = predictor_factory(Path(model_path))
                report = process_video(source, run_dir, predictor=predictor,
                                       model_sha256=model_sha256, limits=limits)
                evidence = {"manifest_sha256": _sha256(run_dir / "run_manifest.json"),
                            "artifacts": dict(report["artifacts"])}
                result = {"job_id": job_id, "status": "complete",
                          "processed_frames": report["processed_frames"],
                          "lane_observation": _observation_for_job(report),
                          "input_domain": report["input_domain"],
                          "source_sha256": report["source_sha256"],
                          "model_sha256": report["model_sha256"]}
            except Exception as exc:
                result = {"job_id": job_id, "status": "incomplete",
                          "error": type(exc).__name__ + ": " + str(exc)}
            with lock:
                jobs[job_id] = result
                if result["status"] == "complete":
                    integrity[job_id] = evidence
                active["value"] = False

        if synchronous:
            run()
        else:
            Thread(target=run, name=f"lane-demo-{job_id}", daemon=True).start()
        return jsonify(job_id=job_id, status=jobs[job_id]["status"]), 202

    def job_or_404(job_id: str) -> dict:
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            abort(404)
        with lock:
            job = jobs.get(job_id)
            if job is None:
                abort(404)
            job = dict(job)
            expected = integrity.get(job_id)
        if job["status"] == "complete" and expected is not None:
            run_dir = root / "runs" / job_id
            files = {"run_manifest.json": expected["manifest_sha256"],
                     **expected["artifacts"]}
            if any(not (run_dir / name).is_file() or _sha256(run_dir / name) != digest
                   for name, digest in files.items()):
                job = {"job_id": job_id, "status": "incomplete",
                       "error": "ARTIFACT_HASH_MISMATCH"}
                with lock:
                    jobs[job_id] = job
                (run_dir / "integrity_failure.json").write_text(
                    json.dumps({"status": "incomplete",
                                "reason_codes": ["ARTIFACT_HASH_MISMATCH"]}) + "\n",
                    encoding="utf-8")
        return job

    @app.get("/api/jobs")
    def list_jobs():
        with lock:
            identifiers = sorted(jobs, key=lambda identifier: job_time[identifier], reverse=True)[:10]
        return jsonify(jobs=[job_or_404(identifier) for identifier in identifiers])

    @app.get("/api/jobs/<job_id>")
    def status(job_id: str):
        return jsonify(job_or_404(job_id))

    @app.get("/api/jobs/<job_id>/<kind>")
    def download(job_id: str, kind: str):
        job = job_or_404(job_id)
        if kind not in {"video", "preview", "manifest", "records"}:
            abort(404)
        if job["status"] != "complete":
            return jsonify(error="JOB_NOT_COMPLETE"), 409
        filename = {"video": "annotated.mp4", "preview": "annotated.webm",
                    "manifest": "run_manifest.json",
                    "records": "frames.jsonl"}[kind]
        path = root / "runs" / job_id / filename
        if not path.is_file():
            return jsonify(error="ARTIFACT_MISSING"), 409
        return send_file(path, as_attachment=kind not in {"video", "preview"},
                         download_name=filename,
                         mimetype={"video": "video/mp4", "preview": "video/webm",
                                   "manifest": "application/json",
                                   "records": "application/x-ndjson"}[kind])

    return app
