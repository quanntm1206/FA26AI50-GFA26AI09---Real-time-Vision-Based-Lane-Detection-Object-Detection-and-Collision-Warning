"""Extract the single BDD100K YOLO pack, verify SHA-256 and write data.yaml with an absolute path.

Usage:
  python setup_dataset.py --zip <path>\\bdd100k_det_yolo_v1.zip --dest <local_fast_disk>\\datasets
  python setup_dataset.py --zip ... --dest ... --skip-hash   # only if hash already verified on this machine
Idempotent: if the extracted folder and data.yaml exist and PACK_MANIFEST counts match, it does nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = "bdd100k_det_yolo"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_hash(zip_path: Path) -> str | None:
    side = zip_path.with_suffix(".zip.sha256.json")
    if side.is_file():
        return json.loads(side.read_text(encoding="utf-8"))["sha256"]
    return None


def count_files(folder: Path, pattern: str) -> int:
    return sum(1 for _ in folder.glob(pattern)) if folder.is_dir() else 0


def setup(zip_path: Path, dest: Path, skip_hash: bool = False) -> Path:
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    root = dest / ROOT
    data_yaml = root / "data.yaml"
    manifest_path = root / "PACK_MANIFEST.json"
    if data_yaml.is_file() and manifest_path.is_file():
        counts = json.loads(manifest_path.read_text(encoding="utf-8"))["counts"]
        if all(count_files(root / "images" / s, "*.jpg") == n and count_files(root / "labels" / s, "*.txt") == n
               for s, n in counts.items()):
            print(f"already set up: {data_yaml}")
            return data_yaml
    if not skip_hash:
        want = expected_hash(zip_path)
        if want is None:
            raise SystemExit("missing <zip>.sha256.json next to the zip; copy it too or pass --skip-hash")
        got = sha256(zip_path)
        if got != want:
            raise SystemExit(f"SHA-256 mismatch: got {got}, expected {want}")
        print(f"sha256 ok: {got}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.startswith(ROOT + "/") or ".." in Path(name).parts:
                raise SystemExit(f"unsafe or unexpected member: {name}")
        z.extractall(dest)
    counts = json.loads(manifest_path.read_text(encoding="utf-8"))["counts"]
    for split, n in counts.items():
        imgs, labs = count_files(root / "images" / split, "*.jpg"), count_files(root / "labels" / split, "*.txt")
        if imgs != n or labs != n:
            raise SystemExit(f"{split}: expected {n}, found images={imgs} labels={labs}")
    template = (root / "data_template.yaml").read_text(encoding="utf-8")
    data_yaml.write_text(template.replace("__DATASET_ROOT__", root.resolve().as_posix()), encoding="utf-8")
    print(f"data.yaml written: {data_yaml}  counts={counts}")
    return data_yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--skip-hash", action="store_true")
    a = ap.parse_args(argv)
    setup(a.zip, a.dest, a.skip_hash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
