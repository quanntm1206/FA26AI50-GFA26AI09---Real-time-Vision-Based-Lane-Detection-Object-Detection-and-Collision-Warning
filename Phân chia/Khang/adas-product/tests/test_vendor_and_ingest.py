"""Vendor integrity, upload validation, image decode, video frame iteration (vendored adas.sources)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
import vendor_sync
from conftest import MP4_HEAD, ROOT, png_bytes
from fastapi import HTTPException
from ingest import read_limited, save_video_limited, sniff_image, sniff_video, validate_image


# ---- vendor ---------------------------------------------------------------------------------------
def test_vendor_check_passes():
    assert vendor_sync.check(False, {}) == []
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "vendor_sync.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and "vendor check: ok" in r.stdout


def test_vendor_manifest_pins_commits_and_headers():
    files = json.loads((ROOT / "vendor" / "VENDOR.json").read_text(encoding="utf-8"))["files"]
    assert {f["commit"][:7] for f in files} == {"c0e7743", "f4c7ada", "f4332e7"}
    for f in files:
        if f["header"]:
            first = (ROOT / "vendor" / f["vendored"]).read_text(encoding="utf-8").splitlines()[0]
            assert first == f"# vendored from {f['repo']}@{f['commit'][:7]}:{f['path']}"


def test_vendor_check_detects_tampering(tmp_path, monkeypatch):
    v = tmp_path / "vendor"
    shutil.copytree(ROOT / "vendor", v)
    monkeypatch.setattr(vendor_sync, "VENDOR", v)
    monkeypatch.setattr(vendor_sync, "MANIFEST", v / "VENDOR.json")
    assert vendor_sync.check(False, {}) == []
    f = v / "dtt" / "ttc.py"
    f.write_bytes(f.read_bytes() + b"\n# local edit\n")
    (v / "adas" / "extra.py").write_text("x = 1\n")
    (v / "adas" / "config.py").unlink()
    problems = " | ".join(vendor_sync.check(False, {}))
    assert "sha256 mismatch dtt/ttc.py" in problems
    assert "untracked file in vendor/: adas/extra.py" in problems
    assert "missing adas/config.py" in problems


def test_vendor_modules_import():
    sys.path.insert(0, str(ROOT / "vendor"))
    try:
        from adas import config, sources  # noqa: F401
        from dtt import ttc, ttc_kf  # noqa: F401
    finally:
        sys.path.remove(str(ROOT / "vendor"))


# ---- ingestion ------------------------------------------------------------------------------------
def test_sniffing():
    assert sniff_image(png_bytes()[:16]) == "png"
    ok, jpg = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    assert ok and sniff_image(jpg.tobytes()[:16]) == "jpeg"
    assert sniff_image(b"GIF89a") is None and sniff_video(MP4_HEAD) == "mp4" and sniff_video(b"RIFFxxxxAVI ") is None


def test_validate_and_limits():
    with pytest.raises(HTTPException) as e:
        validate_image(b"hello world 123456")
    assert e.value.status_code == 415
    with pytest.raises(HTTPException) as e:
        read_limited(io.BytesIO(b"x" * 11), 10)
    assert e.value.status_code == 413
    with pytest.raises(HTTPException) as e:
        read_limited(io.BytesIO(b""), 10)
    assert e.value.status_code == 400
    assert read_limited(io.BytesIO(b"x" * 10), 10) == b"x" * 10


def test_save_video_limited(tmp_path):
    dest = tmp_path / "up" / "a.mp4"
    assert save_video_limited(io.BytesIO(MP4_HEAD + b"y" * 100), dest, 10_000) == len(MP4_HEAD) + 100
    assert dest.read_bytes().startswith(MP4_HEAD)
    big = tmp_path / "up" / "b.mp4"
    with pytest.raises(HTTPException) as e:
        save_video_limited(io.BytesIO(MP4_HEAD + b"y" * 5_000_000), big, 1_000_000)
    assert e.value.status_code == 413 and not big.exists()  # partial file removed
    with pytest.raises(HTTPException) as e:
        save_video_limited(io.BytesIO(b"\x00" * 64), tmp_path / "c.mp4", 1000)
    assert e.value.status_code == 415


def test_decode_image():
    from engine import decode_image

    img = decode_image(png_bytes(40, 30))
    assert img.shape == (30, 40, 3) and img.dtype == np.uint8
    for bad in (b"", b"not an image", png_bytes()[:20]):
        with pytest.raises(ValueError):
            decode_image(bad)


def test_video_frame_iteration(tmp_path):
    """adas.sources.video_source: every k-th frame so the rate is ~10 fps, resized to the lane frame size."""
    path = tmp_path / "t.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    assert w.isOpened()
    for i in range(30):
        w.write(np.full((120, 160, 3), i * 8, np.uint8))
    w.release()
    sys.path.insert(0, str(ROOT / "vendor"))
    try:
        from adas.sources import video_source
    finally:
        sys.path.remove(str(ROOT / "vendor"))
    src = video_source(str(path), "unused", 10.0, [320, 240])
    frames = list(src["frames"])
    assert len(frames) == 10  # 30 fps / 10 fps -> every 3rd frame
    assert all(f.shape == (240, 320, 3) for f, _ in frames)
    t = [t_ns for _, t_ns in frames]
    assert t == sorted(t) and t[0] >= 0
