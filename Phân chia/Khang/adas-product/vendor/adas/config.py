# vendored from ADAS_Pipeline_v1@009d7c4:src/adas/config.py
"""Load config.yaml and resolve ${ENV:-default}, {root}, {drive} and {paths.*} placeholders."""

import hashlib
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[2]  # .../ADAS_Pipeline_v1
CONFIG_PATH = HERE / "config.yaml"


def _expand_env(s: str) -> str:
    """Replace ${VAR} / ${VAR:-default}; the default may itself contain {placeholders}."""
    out, i = [], 0
    while True:
        j = s.find("${", i)
        if j < 0:
            return "".join(out) + s[i:]
        out.append(s[i:j])
        k, depth = j + 2, 1
        while depth:  # find the matching closing brace
            depth += {"{": 1, "}": -1}.get(s[k], 0)
            k += 1
        body = s[j + 2 : k - 1]
        name, _, default = body.partition(":-")
        out.append(os.environ.get(name, default))
        i = k


def _fill(s: str, mapping: dict) -> str:
    """str.format for the known keys only (other {braces} are left alone)."""
    for k, v in mapping.items():
        if isinstance(v, str):
            s = s.replace("{" + k + "}", v)
    return s


def _walk(obj, fn):
    if isinstance(obj, dict):
        return {k: _walk(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, fn) for v in obj]
    return fn(obj) if isinstance(obj, str) else obj


def load_config(path=CONFIG_PATH) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    root = Path(os.environ.get("DOAN_ROOT", HERE.parent))
    base = {"root": root.as_posix(), "drive": Path(root.anchor).as_posix().rstrip("/")}
    cfg = _walk(cfg, lambda s: _fill(_expand_env(s), base))
    cfg = _walk(cfg, lambda s: _fill(s, cfg["paths"]))
    return cfg


def config_sha256(path=CONFIG_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_import_paths(cfg: dict) -> None:
    """Make Quân's lane code (src/) and Khang's dtt package importable; lane code reads its JSON
    parameters from QUAN_LANE_ARTIFACTS at import time."""
    for p in (
        Path(cfg["paths"]["quan_repo"]) / "src",
        Path(cfg["paths"]["dtt_repo"]) / "src",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ.setdefault("QUAN_LANE_ARTIFACTS", cfg["models"]["lane_artifacts"])
