"""Vendor the ADAS pipeline code (and what it imports) from pinned git commits into vendor/.

Every file is read with `git show <commit>:<path>` (never from a working tree), so the result depends only on the
commit. Python files get the first line `# vendored from <repo-name>@<commit>:<path>`; data files (JSON) are copied
verbatim. vendor/VENDOR.json records path, commit and sha256 of the ORIGINAL content of every file.

  python scripts/vendor_sync.py            # (re)write vendor/ and VENDOR.json
  python scripts/vendor_sync.py --check    # verify vendor/ against VENDOR.json and the headers (no git needed)
  python scripts/vendor_sync.py --check --against-git   # additionally compare with the commits (needs the repos)

Repo locations (only needed for sync / --against-git): env ADAS_PIPELINE_REPO, QUAN_REPO, DTT_REPO, or --repo NAME=PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PRODUCT = Path(__file__).resolve().parents[1]
VENDOR = PRODUCT / "vendor"
MANIFEST = VENDOR / "VENDOR.json"

# One row per vendored source tree. `files` are paths relative to the repo root; `glob` is a directory whose *.py
# files (non-recursive) are all taken. `dest` is relative to vendor/ and replaces the `strip` prefix of the path.
SOURCES = [
    {
        "name": "ADAS_Pipeline_v1",
        "env": "ADAS_PIPELINE_REPO",
        "commit": "009d7c4",
        "strip": "src/adas/",
        "dest": "adas/",
        "glob": "src/adas",
    },
    {
        "name": "Distance_TTC_v2",
        "env": "DTT_REPO",
        "commit": "f4c7ada",
        "strip": "src/dtt/",
        "dest": "dtt/",
        "files": [f"src/dtt/{m}.py" for m in ("__init__", "ttc", "ttc_kf", "fusion", "geometry")],
    },
    {
        "name": "Distance_TTC_v2",
        "env": "DTT_REPO",
        "commit": "f4c7ada",
        "strip": "protocols/",
        "dest": "data/dtt/protocols/",
        "header": False,  # JSON: copied verbatim
        "files": [f"protocols/{m}.json" for m in ("priors_near_v2m", "priors_eff", "protocol_v6")],
    },
    {
        "name": "FA26AI71-vision-adas",
        "env": "QUAN_REPO",
        "commit": "f4332e7",
        "strip": "src/adas_baselines/",
        "dest": "adas_baselines/",
        "files": ["src/adas_baselines/" + m for m in ["__init__.py", "adapters.py", "contracts.py", "contracts_v2.py", "pipeline.py", "app/__init__.py", "app/lane_events.py", "app/marking_ref.py", "app/phone_lane.py", "lane/__init__.py", "lane/canny_hough.py", "lane/carla_intrusion.py", "lane/culane.py", "lane/external.py", "lane/intrusion.py", "lane/legal.py", "lane/lstr.py", "lane/position.py", "lane/relation.py", "lane/rv2/__init__.py", "lane/rv2/bdd_marking.py", "lane/rv2/bdd_stream.py", "lane/rv2/boundary_geometry_v2.py", "lane/rv2/marking_a_r4.py", "lane/rv2/marking_cnn_v5.py", "lane/rv2/marking_v5.py", "lane/rv2/paths.py", "lane/rv2/predictor_ch.py", "lane/rv2/screen_score_v1.py", "lane/rv3/__init__.py", "lane/rv3/clrnet_decode.py", "lane/rv3/fast_marking.py"]],
    },
]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def repo_path(src: dict, overrides: dict) -> Path:
    p = overrides.get(src["name"]) or os.environ.get(src["env"])
    if not p:
        sys.exit(f"repo path for {src['name']} unknown: set env {src['env']} or pass --repo {src['name']}=PATH")
    return Path(p)


def header_for(src: dict, commit: str, path: str) -> bytes:
    return f"# vendored from {src['name']}@{commit}:{path}\n".encode()


def split_header(data: bytes) -> tuple[bytes, bytes]:
    head, _, rest = data.partition(b"\n")
    return head, rest


def sync(overrides: dict) -> None:
    entries = []
    for src in SOURCES:
        repo = repo_path(src, overrides)
        full = git(repo, "rev-parse", src["commit"]).decode().strip()
        if "glob" in src:
            listed = git(repo, "ls-tree", "--name-only", src["commit"], src["glob"] + "/").decode().split()
            files = sorted(f for f in listed if f.endswith(".py"))
        else:
            files = src["files"]
        for path in files:
            data = git(repo, "show", f"{src['commit']}:{path}")
            out = VENDOR / (src["dest"] + path[len(src["strip"]):])
            out.parent.mkdir(parents=True, exist_ok=True)
            body = (header_for(src, src["commit"], path) + data) if src.get("header", True) else data
            out.write_bytes(body)
            entries.append({
                "vendored": out.relative_to(VENDOR).as_posix(), "repo": src["name"], "commit": full,
                "path": path, "sha256": sha256(data), "header": src.get("header", True),
            })
    entries.sort(key=lambda e: e["vendored"])
    MANIFEST.write_text(json.dumps({"files": entries}, indent=1) + "\n", encoding="utf-8")
    print(f"vendored {len(entries)} files -> {VENDOR}")


def check(against_git: bool, overrides: dict) -> list[str]:
    """Return a list of problems (empty = ok)."""
    if not MANIFEST.exists():
        return [f"{MANIFEST} missing"]
    problems = []
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    known = {e["vendored"] for e in entries}
    for e in entries:
        f = VENDOR / e["vendored"]
        if not f.exists():
            problems.append(f"missing {e['vendored']}")
            continue
        raw = f.read_bytes()
        if e["header"]:
            head, orig = split_header(raw)
            want = f"# vendored from {e['repo']}@{e['commit'][:7]}:{e['path']}".encode()
            if head != want:
                problems.append(f"bad header in {e['vendored']}")
        else:
            orig = raw
        if sha256(orig) != e["sha256"]:
            problems.append(f"sha256 mismatch {e['vendored']}")
    for f in VENDOR.rglob("*"):
        rel = f.relative_to(VENDOR).as_posix()
        if f.is_file() and rel != "VENDOR.json" and "__pycache__" not in rel and rel not in known:
            problems.append(f"untracked file in vendor/: {rel}")
    if against_git:
        repos = {s["name"]: repo_path(s, overrides) for s in SOURCES}
        for e in entries:
            if sha256(git(repos[e["repo"]], "show", f"{e['commit']}:{e['path']}")) != e["sha256"]:
                problems.append(f"git content differs from VENDOR.json: {e['vendored']}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--against-git", action="store_true")
    ap.add_argument("--repo", action="append", default=[], metavar="NAME=PATH")
    a = ap.parse_args()
    overrides = dict(r.split("=", 1) for r in a.repo)
    if not a.check:
        sync(overrides)
        return 0
    problems = check(a.against_git, overrides)
    for p in problems:
        print("FAIL", p)
    n = len(json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]) if MANIFEST.exists() else 0
    print(f"vendor check: {'FAILED' if problems else 'ok'} ({n} files)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
