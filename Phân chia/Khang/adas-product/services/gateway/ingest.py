"""Upload validation: size limits and file-type sniffing (magic bytes, not the client's content-type)."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from fastapi import HTTPException

CHUNK = 1 << 20


def sniff_image(head: bytes) -> str | None:
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def sniff_video(head: bytes) -> str | None:
    """ISO base media file (mp4 / m4v / mov): 'ftyp' box at offset 4."""
    return "mp4" if len(head) >= 12 and head[4:8] == b"ftyp" else None


def read_limited(f: BinaryIO, max_bytes: int) -> bytes:
    data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"file larger than {max_bytes // (1 << 20)} MB")
    if not data:
        raise HTTPException(400, "empty file")
    return data


def validate_image(data: bytes) -> str:
    kind = sniff_image(data[:16])
    if kind is None:
        raise HTTPException(415, "only jpg/png images are accepted")
    return kind


def save_video_limited(f: BinaryIO, dest: Path, max_bytes: int) -> int:
    """Stream the upload to `dest`, checking the mp4 signature and the size limit; removes the partial file on error."""
    head = f.read(16)
    if not head:
        raise HTTPException(400, "empty file")
    if sniff_video(head) is None:
        raise HTTPException(415, "only mp4 videos are accepted")
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = len(head)
    try:
        with open(dest, "wb") as out:
            out.write(head)
            while chunk := f.read(CHUNK):
                n += len(chunk)
                if n > max_bytes:
                    raise HTTPException(413, f"file larger than {max_bytes // (1 << 20)} MB")
                out.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return n
