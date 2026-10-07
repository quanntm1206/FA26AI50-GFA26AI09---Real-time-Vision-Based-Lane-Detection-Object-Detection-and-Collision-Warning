from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any, *, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def new_run_dir(root: str | Path, name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(root) / f"{stamp}_{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update_runs(runs_file: str | Path, key: str, run_dir: str | Path) -> None:
    """Record the run directory name (relative to outputs) used as input by later steps."""
    import yaml

    runs_file = Path(runs_file)
    data = yaml.safe_load(runs_file.read_text(encoding="utf-8")) if runs_file.exists() else {}
    data = data or {}
    data[key] = Path(run_dir).name
    runs_file.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def run_path(key: str) -> Path:
    import yaml

    from geodepth.config import PROJECT_ROOT, paths

    data = yaml.safe_load((PROJECT_ROOT / "configs" / "runs.yaml").read_text(encoding="utf-8")) or {}
    if key not in data:
        raise KeyError(f"configs/runs.yaml has no '{key}' — run the step that produces it first")
    return paths()["outputs"] / data[key]
