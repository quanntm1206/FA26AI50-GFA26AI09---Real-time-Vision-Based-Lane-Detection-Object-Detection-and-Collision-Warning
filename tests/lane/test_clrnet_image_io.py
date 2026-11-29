import importlib.util
import sys
from types import ModuleType
from pathlib import Path
from unittest.mock import patch

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "external"
    / "lane"
    / "clrnet"
    / "clrnet"
    / "datasets"
    / "image_io.py"
)


def load_image_io():
    fake_cv2 = ModuleType("cv2")
    fake_cv2.IMREAD_COLOR = 1
    fake_cv2.imread = lambda path, flags: object()
    spec = importlib.util.spec_from_file_location("clrnet_image_io", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"cv2": fake_cv2}):
        spec.loader.exec_module(module)
    return module


def test_read_image_retries_transient_failure(monkeypatch):
    image_io = load_image_io()
    expected = object()
    reads = iter([None, expected])
    sleeps = []

    monkeypatch.setattr(image_io.cv2, "imread", lambda path, flags: next(reads))
    monkeypatch.setattr(image_io.time, "sleep", sleeps.append)

    result = image_io.read_image("mask.png", flags=17, attempts=3, retry_delay=0.25)

    assert result is expected
    assert sleeps == [0.25]


def test_read_image_raises_actionable_error_after_retries(monkeypatch):
    image_io = load_image_io()
    calls = []

    monkeypatch.setattr(
        image_io.cv2,
        "imread",
        lambda path, flags: calls.append((path, flags)),
    )
    monkeypatch.setattr(image_io.time, "sleep", lambda _: None)

    with pytest.raises(OSError, match=r"failed to decode image after 3 attempts: mask\.png"):
        image_io.read_image("mask.png", flags=23, attempts=3, retry_delay=0)

    assert calls == [("mask.png", 23)] * 3


def test_read_image_rejects_invalid_attempt_count():
    image_io = load_image_io()

    with pytest.raises(ValueError, match="attempts must be at least 1"):
        image_io.read_image("mask.png", attempts=0)
