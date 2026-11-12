"""Pydantic request/response schemas = the HTTP contract (also what Swagger at /docs shows)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Level = Literal[0, 1, 2]


class ObjectOut(BaseModel):
    track_id: int
    cls: str
    conf: float
    box: list[float] = Field(min_length=4, max_length=4)
    z_m: float
    ttc_s: float | None
    level: Level
    in_path: bool


class FrameOut(BaseModel):
    objects: list[ObjectOut]
    lanes: list[list[list[float]]]
    fcw_level: Level
    fuc_status: str
    ms: float | None  # end-to-end ms
    ms_detail: dict[str, float]  # per-stage ms (detect_track, lane, fusion, e2e)


class FrameResponse(FrameOut):
    frame_id: str
    width: int
    height: int
    history_saved: bool = True


class JobFrameOut(FrameOut):
    frame_index: int
    t_s: float


class JobCreated(BaseModel):
    job_id: str


class JobSummary(BaseModel):
    fcw_events: int
    max_level: Level
    ms_p50: float | None


class JobOut(BaseModel):
    status: Literal["queued", "running", "done", "error"]
    progress: float
    n_frames: int | None
    video_url: str | None
    summary: JobSummary | None
    error: str | None = None


class HistoryItem(BaseModel):
    id: str
    kind: Literal["frame", "job"]
    created_at: str
    filename: str | None
    fcw_level: int | None
    feedback: Literal["up", "down"] | None


class FeedbackIn(BaseModel):
    item_id: str
    frame_index: int | None = Field(default=None, ge=0)
    thumbs: Literal["up", "down"] | None = None
    corrected_level: Level | None = None
    wrong_track_ids: list[int] | None = None
    note: str | None = Field(default=None, max_length=2000)


class Ok(BaseModel):
    ok: bool
