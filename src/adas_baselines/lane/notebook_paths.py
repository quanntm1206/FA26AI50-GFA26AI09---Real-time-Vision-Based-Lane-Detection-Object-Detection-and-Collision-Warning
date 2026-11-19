"""Path discovery shared by portable lane-training notebooks."""

from __future__ import annotations

import os
from pathlib import Path


def _has_clrnet(root: Path) -> bool:
    return (root / "external" / "lane" / "clrnet" / "main.py").is_file()


def resolve_lane_project_root(bundle_root: Path, *, data_root: Path, start: Path) -> Path:
    """Locate the full project while artifacts may live in a portable bundle."""

    explicit = os.environ.get("ADAS_PROJECT_ROOT")
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not _has_clrnet(candidate):
            raise FileNotFoundError(f"ADAS_PROJECT_ROOT không chứa official CLRNet: {candidate}")
        return candidate

    ordered_candidates = [bundle_root, *bundle_root.parents, start, *start.parents]
    seen: set[Path] = set()
    for raw_candidate in ordered_candidates:
        candidate = raw_candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if _has_clrnet(candidate):
            return candidate

    sibling_root = data_root.resolve().parent
    matches = sorted(
        (path.resolve() for path in sibling_root.iterdir() if path.is_dir() and _has_clrnet(path)),
        key=str,
    ) if sibling_root.is_dir() else []
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(
            f"Có nhiều project chứa CLRNet cạnh data root {sibling_root}; hãy đặt ADAS_PROJECT_ROOT: {matches}"
        )
    raise FileNotFoundError(
        "Không tìm thấy official CLRNet. Hãy mở đúng WSL project hoặc đặt ADAS_PROJECT_ROOT tới project đầy đủ."
    )
