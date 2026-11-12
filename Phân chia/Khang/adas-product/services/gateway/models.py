"""ORM tables: items (frame | job), job_frames (per-frame summary + mapped record), feedback."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)  # B4: store UTC


class Base(DeclarativeBase):
    pass


class Item(Base):
    __tablename__ = "items"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(8))  # frame | job
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    filename: Mapped[str | None] = mapped_column(String(255))
    fcw_level: Mapped[int | None] = mapped_column(Integer)  # frame: its level; job: max level (set when done)
    status: Mapped[str | None] = mapped_column(String(8))  # jobs: queued | running | done | error
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    n_frames: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)
    out_dir: Mapped[str | None] = mapped_column(Text)
    video_path: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[dict | None] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON)  # frame items: the mapped /api/frame response


class JobFrame(Base):
    __tablename__ = "job_frames"
    __table_args__ = (UniqueConstraint("item_id", "frame_index"), Index("ix_job_frames_item", "item_id", "frame_index"))
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"))
    frame_index: Mapped[int] = mapped_column(Integer)
    t_s: Mapped[float] = mapped_column(Float)
    fcw_level: Mapped[int] = mapped_column(Integer)
    max_obj_level: Mapped[int] = mapped_column(Integer, default=0)
    ms_e2e: Mapped[float | None] = mapped_column(Float)
    record: Mapped[dict] = mapped_column(JSON)  # mapped per-frame record served by /api/jobs/{id}/frames


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int | None] = mapped_column(Integer)
    thumbs: Mapped[str | None] = mapped_column(String(4))  # up | down | NULL
    corrected_level: Mapped[int | None] = mapped_column(Integer)
    wrong_track_ids: Mapped[list | None] = mapped_column(JSON)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
