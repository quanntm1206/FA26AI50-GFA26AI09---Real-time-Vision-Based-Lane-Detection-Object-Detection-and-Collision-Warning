"""Assemble the role-khang submission folder (handoff SUBMISSION_LAYOUT.md) and its manifest."""
from __future__ import annotations

from pathlib import Path

from geodepth.io import sha256_file


def build_manifest(sub: Path, *, run_id: str, author: str, git_revision: str, created_utc: str) -> dict:
    files = {p.relative_to(sub).as_posix(): sha256_file(p) for p in sorted(Path(sub).rglob("*"))
             if p.is_file() and p.name != "manifest.json"}
    return {"schema": "handoff-submission-v1", "role": "khang", "run_id": run_id, "created_utc": created_utc,
            "author": author, "git_revision": git_revision, "files": files}


def merge_track_rows(by_seq: dict[str, list[dict]]) -> list[dict]:
    """Concatenate per-sequence rows; track ids are only unique within a sequence, so prefix them."""
    out = []
    for seq in sorted(by_seq):
        for r in by_seq[seq]:
            out.append({**r, "track_id": f"{seq}:{r['track_id']}"})
    return out
