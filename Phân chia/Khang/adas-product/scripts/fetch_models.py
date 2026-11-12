"""Download the model files listed in configs/models.lock.json into MODELS_DIR, verifying sha256 (stdlib only).

  python scripts/fetch_models.py [--models-dir DIR] [--local-src DIR] [--check] [--force]

  MODELS_DIR         target (default env MODELS_DIR, else ./models)
  MODELS_BASE_URL    release download base (default: the `default_base_url` of the lock); url = <base>/<asset>
  --repo OWNER/REPO  build the base from a public GitHub Release instead:
  --tag TAG            https://github.com/<owner>/<repo>/releases/download/<tag>/<asset>
                     (env MODELS_REPO / MODELS_TAG; --tag alone keeps the repo of the lock's default_base_url;
                     an explicit --repo/--tag wins over MODELS_BASE_URL)
  --local-src DIR    copy from a local MODELS_DIR-shaped tree instead of downloading (the directory entry is packed
                     with the same deterministic tar as pack_models.py, so its sha256 is verified too)
  --check            only verify what is already in MODELS_DIR (exit 1 if anything is missing or differs)
Files whose sha256 already matches are skipped. `tar.gz` entries are verified as an archive, then extracted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_models import LOCK, ROOT, pack_dir, sha256_file  # noqa: E402

CHUNK = 1 << 20  # B5: download / hash chunk
TIMEOUT_S = 60  # B5: per-request socket timeout


def load_lock() -> dict:
    return json.loads(LOCK.read_text(encoding="utf-8"))


def present_ok(entry: dict, models: Path) -> bool:
    """Already installed and matching? Files: sha of the file. Archives: a marker next to the directory."""
    target = models / entry["path"]
    if entry["kind"] == "file":
        return target.is_file() and target.stat().st_size == entry["size"] and sha256_file(target) == entry["sha256"]
    marker = models / f".{Path(entry['path']).name}.sha256"
    return target.is_dir() and marker.is_file() and marker.read_text().strip() == entry["sha256"]


def release_base(repo: str, tag: str) -> str:
    if repo.count("/") != 1 or not all(repo.split("/")) or not tag or "/" in tag:
        sys.exit(f"bad --repo/--tag: repo must be OWNER/REPO, tag a plain name (got {repo!r}, {tag!r})")
    return f"https://github.com/{repo}/releases/download/{tag}"


def resolve_base(lock: dict, repo: str | None, tag: str | None) -> str:
    default = lock["default_base_url"].rstrip("/")
    if repo or tag:
        # default form: https://github.com/<owner>/<repo>/releases/download/<tag>
        head, _, dtag = default.rpartition("/")
        downer_repo = "/".join(head.split("/")[3:5])
        return release_base(repo or downer_repo, tag or dtag)
    return os.environ.get("MODELS_BASE_URL") or default


def download(url: str, dest: Path) -> None:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, dest.open("wb") as f:  # noqa: S310 - https release URL
        while chunk := r.read(CHUNK):
            f.write(chunk)
            h.update(chunk)


def extract(archive: Path, models: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(models, filter="data")  # noqa: S202 - 'data' filter rejects absolute/outside paths


def install(entry: dict, models: Path, base: str, local: Path | None) -> None:
    name, kind = entry["name"], entry["kind"]
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        staged = Path(tmp) / entry["asset"]
        if local is not None:
            src = local / entry["path"]
            if kind == "file":
                shutil.copyfile(src, staged)
            else:
                pack_dir(src, staged)
        else:
            url = f"{base.rstrip('/')}/{entry['asset']}"
            print(f"  GET {url}")
            try:
                download(url, staged)
            except urllib.error.HTTPError as ex:
                sys.exit(f"FAIL {name}: HTTP {ex.code} for {url} (is the release published?)")
        got = sha256_file(staged)
        if got != entry["sha256"]:
            sys.exit(f"FAIL {name}: sha256 {got} != expected {entry['sha256']}")
        target = models / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == "file":
            os.replace(staged, target)
        else:
            if target.exists():
                shutil.rmtree(target)
            extract(staged, models)
            (models / f".{target.name}.sha256").write_text(entry["sha256"] + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", str(ROOT / "models")))
    ap.add_argument("--repo", default=os.environ.get("MODELS_REPO"), help="GitHub OWNER/REPO of the models release")
    ap.add_argument("--tag", default=os.environ.get("MODELS_TAG"), help="release tag, e.g. task3-models-v1")
    ap.add_argument("--local-src", help="copy from this local tree instead of downloading")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lock = load_lock()
    models = Path(a.models_dir)
    models.mkdir(parents=True, exist_ok=True)
    local = Path(a.local_src) if a.local_src else None
    # only a download needs a URL; --local-src / --check must not depend on MODELS_REPO/MODELS_TAG
    base = resolve_base(lock, a.repo, a.tag) if local is None and not a.check else ""
    bad = 0
    for e in lock["files"]:
        ok = present_ok(e, models)
        if a.check:
            print(f"{'ok     ' if ok else 'MISSING'} {e['path']}")
            bad += not ok
            continue
        if ok and not a.force:
            print(f"ok (cached) {e['path']}")
            continue
        print(f"fetch {e['path']} ({e['size'] / 1e6:.1f} MB)")
        install(e, models, base, local)
        print(f"ok {e['path']} sha256={e['sha256'][:12]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
