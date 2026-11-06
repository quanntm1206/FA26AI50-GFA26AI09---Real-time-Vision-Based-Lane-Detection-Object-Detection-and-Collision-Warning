"""Config loading, path resolution and output folders. Nothing is hardcoded: everything comes from config.yaml."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]          # .../Distance_TTC_v2
CONFIG_PATH = PROJECT_DIR / "config.yaml"


def root() -> Path:
    """Do_an root: env DTT_ROOT or the parent of the project folder."""
    return Path(os.environ.get("DTT_ROOT", PROJECT_DIR.parent))


def load_config(path=None) -> dict:
    path = Path(path) if path else CONFIG_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] (or cfg['paths_extra'][key]) against the Do_an root."""
    rel = cfg["paths"].get(key) or cfg.get("paths_extra", {}).get(key)
    return root() / rel


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def out_dir(cfg: dict, name: str) -> Path:
    """Create outputs/<UTC-timestamp>_<name>/ and return it."""
    d = path_of(cfg, "outputs") / f"{utc_stamp()}_{name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


PINS_PATH = PROJECT_DIR / "protocols" / "inputs.json"   # run name -> pinned run folder (the inputs of the reported numbers)
RESULTS_DIR = PROJECT_DIR / "results"                    # committed snapshot of the pinned runs (scripts/90_snapshot_results.py)
USED_RUNS = {}                                           # name -> folder actually used in this process (written to _meta)


def pinned_runs() -> dict:
    return json.loads(PINS_PATH.read_text(encoding="utf-8"))["pins"] if PINS_PATH.exists() else {}


def latest_run(cfg: dict, name: str) -> Path:
    """Input run folder for `name`.
    Pinned in protocols/inputs.json -> that folder: outputs/<pin>, else the committed copy results/<pin>.
    Not pinned (or env DTT_UNPINNED=1) -> the newest outputs/*_<name>/ folder (timestamps sort alphabetically)."""
    pin = None if os.environ.get("DTT_UNPINNED") == "1" else pinned_runs().get(name)
    if pin:
        for base in (path_of(cfg, "outputs"), RESULTS_DIR):
            if (base / pin).is_dir():
                USED_RUNS[name] = str((base / pin).relative_to(base.parent))
                return base / pin
        raise FileNotFoundError(f"pinned run {pin} not found in outputs/ or results/")
    runs = sorted(path_of(cfg, "outputs").glob(f"*_{name}"))
    if not runs:
        raise FileNotFoundError(f"no outputs/*_{name} folder yet - run the script that makes it first")
    USED_RUNS[name] = runs[-1].name + " (newest, not pinned)"
    return runs[-1]


def git_state() -> dict:
    """Commit and dirty flag of the project repo (None outside git)."""
    import subprocess
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
        dirty = [l for l in run("status", "--porcelain").splitlines() if not l.startswith("?? .claude")]
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def write_json(path, obj: dict, cfg: dict = None, n_samples: int = None, seed: int = None) -> None:
    """Write obj plus a _meta block (argv, seed, config hash, UTC time, number of samples)."""
    obj = dict(obj)
    obj["_meta"] = {
        "argv": sys.argv,
        "seed": seed if seed is not None else (cfg or {}).get("seed"),
        "config_sha256": (cfg or {}).get("_sha256"),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "n_samples": n_samples,
        "inputs_used": dict(USED_RUNS),
        "git": git_state(),
    }
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
