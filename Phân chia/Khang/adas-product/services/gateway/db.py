"""SQLAlchemy 2 engine/session helpers. DATABASE_URL: postgresql+psycopg://... in compose, sqlite in tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from models import Base
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

SQLITE_BUSY_TIMEOUT_S = 15.0  # B5: file sqlite waits this long for another writer's lock instead of failing at once


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kw: dict = {"connect_args": {"check_same_thread": False, "timeout": SQLITE_BUSY_TIMEOUT_S}}
        if ":memory:" in url or url in ("sqlite://", "sqlite:///"):
            # One in-memory DB = ONE shared DBAPI connection: threads' transactions interleave. Only for callers that
            # ask for "sqlite://" explicitly; tests default to a file DB (conftest.make_gateway).
            kw["poolclass"] = StaticPool
        return create_engine(url, **kw)
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, connect_args={"connect_timeout": 3})


class Database:
    def __init__(self, url: str):
        self.engine = make_engine(url)
        self._factory = sessionmaker(self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._factory()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def ping(self) -> bool:
        try:
            with self.engine.connect() as c:
                c.execute(text("SELECT 1"))
            return True
        except Exception:  # noqa: BLE001 - any failure means "down"
            return False

    def dispose(self) -> None:
        self.engine.dispose()
