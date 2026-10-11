from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"environment variable {name} is not set")
        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return _expand(yaml.safe_load(fh) or {})


def paths() -> dict[str, Path | None]:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "paths.yaml")
    out: dict[str, Path | None] = {}
    for key, value in cfg.items():
        if not value:
            out[key] = None
            continue
        p = Path(value)
        out[key] = p if p.is_absolute() else PROJECT_ROOT / p
    return out


def require(key: str, env: str):
    """paths()[key], or a clear error naming the env var to set."""
    value = paths().get(key)
    if value is None:
        raise SystemExit(f"{key} is not configured: set the environment variable {env} (see .env.example)")
    return value
