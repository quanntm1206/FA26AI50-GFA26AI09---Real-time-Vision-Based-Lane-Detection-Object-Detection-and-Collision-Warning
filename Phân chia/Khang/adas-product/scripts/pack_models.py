"""Build the release assets for the model files (nothing is uploaded; attach the output dir to a GitHub release by hand).

  python scripts/pack_models.py --src <MODELS_DIR> --out <dir> [--write-lock]

Output in --out: every file of MODELS (copied by asset name), `lane_artifacts.tar.gz` (deterministic: sorted members,
mtime 0, uid/gid 0, gzip mtime 0 -> the same tree always gives the same sha256) and `SHA256SUMS` (sha256sum format).
With --write-lock, `configs/models.lock.json` is regenerated from the files in --src (name, relative path, size, sha256).
`scripts/fetch_models.py` consumes that lock file.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs" / "models.lock.json"
DEFAULT_BASE_URL = "https://github.com/quanntm1206/FA26AI71-vision-adas/releases/download/task3-models-v1"
CHUNK = 1 << 20  # B5: read size when hashing

# (release asset name, path relative to MODELS_DIR, kind). kind "tar.gz" = a directory shipped as one archive.
ENTRIES = [
    ("yolov8s_best.pt", "object/yolov8s_best.pt", "file"),
    ("d1_rfs_960.onnx", "object/d1_rfs_960.onnx", "file"),
    ("marking_c16_ensemble.onnx", "marking_c16_ensemble.onnx", "file"),
    ("clrnet-r18.onnx", "lane_onnx/clrnet-r18.onnx", "file"),
    ("lane_artifacts.tar.gz", "lane_artifacts", "tar.gz"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def pack_dir(src: Path, dest: Path) -> None:
    """Deterministic tar.gz of directory `src`; archive members are rooted at the directory name."""
    files = sorted(p for p in src.rglob("*") if p.is_file())
    with dest.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            rel = f"{src.name}/{p.relative_to(src).as_posix()}"
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = p.stat().st_size, 0, 0o644, 0, 0, "", ""
            with p.open("rb") as f:
                tar.addfile(ti, f)


def build_assets(src: Path, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for asset, rel, kind in ENTRIES:
        s, d = src / rel, out / asset
        if kind == "file":
            if not s.is_file():
                sys.exit(f"missing model file: {s}")
            if not d.exists() or sha256_file(d) != sha256_file(s):
                shutil.copyfile(s, d)
        else:
            if not s.is_dir():
                sys.exit(f"missing model directory: {s}")
            pack_dir(s, d)
        rows.append({"name": asset, "path": rel, "kind": kind, "asset": asset, "size": d.stat().st_size,
                     "sha256": sha256_file(d)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.environ.get("MODELS_DIR", str(ROOT / "models")), help="MODELS_DIR to pack")
    ap.add_argument("--out", required=True, help="output directory for the release assets")
    ap.add_argument("--write-lock", action="store_true", help=f"rewrite {LOCK.relative_to(ROOT).as_posix()}")
    a = ap.parse_args()
    rows = build_assets(Path(a.src), Path(a.out))
    sums = "".join(f"{r['sha256']}  {r['asset']}\n" for r in rows)
    (Path(a.out) / "SHA256SUMS").write_bytes(sums.encode())
    print(sums, end="")
    if a.write_lock:
        lock = {"version": 1, "base_url_env": "MODELS_BASE_URL", "default_base_url": DEFAULT_BASE_URL, "files": rows}
        LOCK.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
