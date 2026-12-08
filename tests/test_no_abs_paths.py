"""New code under src/ and scripts/ must not hard-code a machine-specific absolute path.

Files that already did on 2026-12-08 are listed in tests/abs_path_allowlist.txt; the list may shrink, never grow.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"C:/Users|C:\\Users|/home/[a-z]|[A-Z]:[\/]+FA26|[DE]:/week_runs|E:\\\\")


def _allowlist() -> set[str]:
    lines = (ROOT / "tests" / "abs_path_allowlist.txt").read_text(encoding="utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def test_no_new_absolute_paths() -> None:
    allowed = _allowlist()
    offenders = []
    for base in ("src", "scripts"):
        for path in (ROOT / base).rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            if rel in allowed:
                continue
            if PATTERN.search(path.read_text(encoding="utf-8", errors="replace")):
                offenders.append(rel)
    assert not offenders, f"absolute paths in: {offenders}"
