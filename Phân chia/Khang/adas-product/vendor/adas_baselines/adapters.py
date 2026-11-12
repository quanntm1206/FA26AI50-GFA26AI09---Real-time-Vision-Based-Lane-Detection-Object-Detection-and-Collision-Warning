# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/adapters.py
"""Lifecycle contract implemented by lane, detection, depth, and fusion adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from .contracts import FrameRecord


class BaseAdapter(ABC):
    name: str

    def __init__(self) -> None:
        self._state = "new"

    @property
    def is_loaded(self) -> bool:
        return self._state == "loaded"

    def load(self) -> BaseAdapter:
        if self._state == "closed":
            raise RuntimeError("adapter is closed")
        if self._state == "new":
            self._state = "loading"
            try:
                self._load()
            except BaseException as error:
                cleanup_error: BaseException | None = None
                try:
                    self._close()
                except BaseException as caught:
                    cleanup_error = caught
                self._state = "closed"
                if cleanup_error is not None:
                    raise error from cleanup_error
                raise
            else:
                self._state = "loaded"
        return self

    def predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        self._require_loaded()
        result = self._predict(frame, frame_id=frame_id, timestamp_seconds=timestamp_seconds)
        if not isinstance(result, FrameRecord):
            raise TypeError("adapter predict() must return a FrameRecord")
        return result

    def evaluate(self, records: Sequence[FrameRecord]) -> dict[str, Any]:
        self._require_loaded()
        if any(not isinstance(record, FrameRecord) for record in records):
            raise TypeError("evaluate() records must be FrameRecord values")
        result = self._evaluate(records)
        if not isinstance(result, dict):
            raise TypeError("adapter evaluate() must return a dictionary")
        return result

    def close(self) -> None:
        if self._state == "loaded":
            try:
                self._close()
            finally:
                self._state = "closed"
        elif self._state == "new":
            self._state = "closed"

    def _require_loaded(self) -> None:
        if self._state != "loaded":
            raise RuntimeError("adapter must be loaded and not closed")

    def __enter__(self) -> BaseAdapter:
        return self.load()

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        self.close()

    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def _predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord: ...

    def _evaluate(self, records: Sequence[FrameRecord]) -> dict[str, Any]:
        return {}

    def _close(self) -> None:
        return None
