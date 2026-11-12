from __future__ import annotations

import json
import time

import pytest
from conftest import MP4_HEAD, png_bytes, wait_job

PNG = png_bytes()


def post_frame(c, data=PNG, name="a.png", **params):
    return c.post("/api/frame", files={"file": (name, data, "image/png")}, params=params)


def post_job(c, data=MP4_HEAD + b"\x00" * 1000, name="clip.mp4"):
    return c.post("/api/jobs", files={"file": (name, data, "video/mp4")})


# ---- /api/frame ---------------------------------------------------------------------------------
def test_frame_contract_and_mapping(make_gateway):
    c = make_gateway()
    r = post_frame(c)
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) == {"frame_id", "width", "height", "objects", "lanes", "fcw_level", "fuc_status", "ms", "ms_detail", "history_saved"}
    assert (j["width"], j["height"]) == (1242, 375)
    assert j["history_saved"] is True
    o = j["objects"][0]
    assert set(o) == {"track_id", "cls", "conf", "box", "z_m", "ttc_s", "level", "in_path"}  # extras dropped
    assert o["ttc_s"] is None and o["in_path"] is True and o["box"] == [100.0, 120.0, 220.5, 200.0]
    assert len(j["lanes"]) == 2 and j["lanes"][0][0] == [10.0, 370.0]
    assert j["fuc_status"] == "warmup" and j["ms"] == 21.0
    assert j["ms_detail"] == {"detect_track": 12.0, "lane": 20.0, "fusion": 0.5, "e2e": 21.0}


def test_frame_session_id_is_forwarded(make_gateway, fake):
    c = make_gateway()
    assert post_frame(c, session_id="cam1").status_code == 200
    assert ("POST", "/infer/frame") in fake.calls


def test_frame_rejects_wrong_type_and_empty(make_gateway):
    c = make_gateway()
    assert post_frame(c, data=b"GIF89a....", name="a.gif").status_code == 415
    assert post_frame(c, data=b"").status_code == 400


def test_frame_too_large_413(make_gateway):
    c = make_gateway(max_image_mb=0.001)  # ~1 KB
    assert post_frame(c, data=PNG + b"\x00" * 5000).status_code == 413


@pytest.mark.parametrize(("mode", "status"), [("timeout", 503), ("down", 503), ("error500", 503), ("bad_image", 422)])
def test_frame_inference_failures(make_gateway, fake, mode, status):
    c = make_gateway()
    fake.mode = mode
    r = post_frame(c)
    assert r.status_code == status
    if status == 503:
        assert r.headers["retry-after"] == "7"


def test_frame_db_down_still_returns_result(make_gateway, tmp_path):
    c = make_gateway(db_url=f"sqlite:///{(tmp_path / 'no_such_dir' / 'x.db').as_posix()}")
    r = post_frame(c)
    assert r.status_code == 200
    assert r.json()["history_saved"] is False and r.json()["objects"]
    assert c.get("/api/history").status_code == 503
    h = c.get("/healthz").json()
    assert h["db"]["ok"] is False and h["status"] == "degraded"


# ---- jobs ---------------------------------------------------------------------------------------
def test_job_lifecycle(make_gateway, fake):
    c = make_gateway()
    r = post_job(c)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    j = wait_job(c, job_id)
    assert j["status"] == "done", j
    assert j["n_frames"] == 6 and j["progress"] == 1.0
    assert j["video_url"] == f"/api/jobs/{job_id}/video"
    # levels 0,0,1,1,0,2 -> two warning events (frames 2-3 and 5), max level 2, p50 of e2e 21..26 = 23.5
    assert j["summary"] == {"fcw_events": 2, "max_level": 2, "ms_p50": 23.5}

    fr = c.get(f"/api/jobs/{job_id}/frames", params={"offset": 2, "limit": 3}).json()
    assert [f["frame_index"] for f in fr] == [2, 3, 4]
    assert fr[0]["t_s"] == pytest.approx(0.2) and fr[0]["fcw_level"] == 1
    assert set(fr[0]["objects"][0]) == {"track_id", "cls", "conf", "box", "z_m", "ttc_s", "level", "in_path"}
    assert fr[0]["ms"] == 23.0 and fr[0]["ms_detail"]["e2e"] == 23.0
    assert len(c.get(f"/api/jobs/{job_id}/frames").json()) == 6

    v = c.get(f"/api/jobs/{job_id}/video")
    assert v.status_code == 200 and v.headers["content-type"] == "video/mp4" and v.content[4:8] == b"ftyp"
    part = c.get(f"/api/jobs/{job_id}/video", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and len(part.content) == 10
    # the upload is removed after processing
    assert not (c.app.state.settings.shared_dir / "uploads" / f"{job_id}.mp4").exists()


def test_job_unknown_and_not_ready(make_gateway):
    c = make_gateway(start_workers=False)
    assert c.get("/api/jobs/nope").status_code == 404
    assert c.get("/api/jobs/nope/frames").status_code == 404
    job_id = post_job(c).json()["job_id"]
    j = c.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "queued" and j["video_url"] is None and j["summary"] is None
    assert c.get(f"/api/jobs/{job_id}/video").status_code == 409


def test_job_inference_error_is_reported(make_gateway, fake):
    c = make_gateway()
    fake.mode = "error500"
    j = wait_job(c, post_job(c).json()["job_id"])
    assert j["status"] == "error" and "video inference failed" in j["error"]


def test_job_rejects_non_mp4_and_too_large(make_gateway):
    c = make_gateway(max_video_mb=0.001)
    assert post_job(c, data=b"not a video at all").status_code == 415
    assert post_job(c, data=MP4_HEAD + b"\x00" * 5000).status_code == 413


def test_queue_full_returns_503_retry_after(make_gateway):
    c = make_gateway(start_workers=False, max_queue=2)
    assert post_job(c).status_code == 202
    assert post_job(c).status_code == 202
    r = post_job(c)
    assert r.status_code == 503 and r.headers["retry-after"] == "7"
    assert "gateway_queue_length 2.0" in c.get("/metrics").text
    assert len(c.get("/api/history").json()) == 2  # the rejected one left no row behind


def test_interrupted_jobs_are_failed_on_restart(make_gateway, tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'g.db').as_posix()}"
    c = make_gateway(start_workers=False, db_url=db_url)
    job_id = post_job(c).json()["job_id"]
    c.__exit__(None, None, None)
    c2 = make_gateway(start_workers=True, db_url=db_url)
    j = c2.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "error" and "restart" in j["error"]


# ---- history / feedback -------------------------------------------------------------------------
def test_history_and_feedback(make_gateway):
    c = make_gateway()
    fid = post_frame(c, name="shot.png").json()["frame_id"]
    time.sleep(0.01)
    job_id = post_job(c, name="clip.mp4").json()["job_id"]
    wait_job(c, job_id)
    h = c.get("/api/history", params={"limit": 10}).json()
    assert [x["kind"] for x in h] == ["job", "frame"]  # newest first
    assert h[0]["fcw_level"] == 2 and h[1]["filename"] == "shot.png" and h[1]["feedback"] is None
    assert h[1]["created_at"].endswith("Z")
    assert len(c.get("/api/history", params={"limit": 1}).json()) == 1

    ok = c.post("/api/feedback", json={"item_id": fid, "thumbs": "down", "corrected_level": 1,
                                       "wrong_track_ids": [7], "note": "no car there"})
    assert ok.status_code == 200 and ok.json() == {"ok": True}
    assert c.post("/api/feedback", json={"item_id": job_id, "frame_index": 3, "thumbs": "up"}).json() == {"ok": True}
    assert c.post("/api/feedback", json={"item_id": job_id, "thumbs": None}).json() == {"ok": True}
    fb = {x["id"]: x["feedback"] for x in c.get("/api/history").json()}
    assert fb[fid] == "down" and fb[job_id] is None  # latest feedback row wins (thumbs removed)


def test_feedback_validation(make_gateway):
    c = make_gateway()
    fid = post_frame(c).json()["frame_id"]
    assert c.post("/api/feedback", json={"item_id": "missing", "thumbs": "up"}).status_code == 404
    assert c.post("/api/feedback", json={"item_id": fid, "thumbs": "sideways"}).status_code == 422
    assert c.post("/api/feedback", json={"item_id": fid, "corrected_level": 3}).status_code == 422
    job_id = post_job(c).json()["job_id"]
    wait_job(c, job_id)
    assert c.post("/api/feedback", json={"item_id": job_id, "frame_index": 99}).status_code == 422


# ---- ops ----------------------------------------------------------------------------------------
def test_healthz_ok_and_degraded(make_gateway, fake):
    c = make_gateway()
    h = c.get("/healthz").json()
    assert h["status"] == "ok" and h["inference"]["ok"] and h["db"]["ok"] and h["gateway"]["ok"]
    fake.mode = "down"
    h = c.get("/healthz").json()
    assert h["status"] == "degraded" and h["inference"]["ok"] is False


def test_metrics_and_docs_and_cors(make_gateway):
    c = make_gateway()
    post_frame(c)
    c.get("/api/history")
    m = c.get("/metrics").text
    assert 'gateway_request_seconds_count{method="POST",route="/api/frame"}' in m
    assert 'gateway_requests_total{method="POST",route="/api/frame",status="200"}' in m
    assert "gateway_queue_length" in m
    assert c.get("/docs").status_code == 200
    spec = c.get("/openapi.json").json()
    assert {"/api/frame", "/api/jobs", "/api/jobs/{job_id}", "/api/jobs/{job_id}/frames", "/api/jobs/{job_id}/video",
            "/api/history", "/api/feedback", "/healthz", "/metrics"} <= set(spec["paths"])
    r = c.options("/api/frame", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    json.dumps(spec)
