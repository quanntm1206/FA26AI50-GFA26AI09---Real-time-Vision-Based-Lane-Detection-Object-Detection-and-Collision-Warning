"""Extract one YOLO dataset pack (bdd100k_det_yolo_v2.zip or bdd100k_insseg_yolo_v1.zip), verify SHA-256, write data.yaml.

Usage: python setup_pack.py --zip <pack.zip> --dest <work>/datasets
The expected sha256 comes from <pack>.zip.sha256.json next to the zip and must equal protocol/dataset_registry_v1.json
(unless the registry still says PENDING_PACK_BUILD); packs marked INVALID are refused. After extraction every class must have
training boxes. Idempotent: a folder extracted from exactly this zip (.pack_sha256 marker) with matching counts is reused;
any other existing folder is refused, never reused.
Prints the data.yaml path (detection/segmentation) or the pack root (classification) on the last line (the runners read it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REGISTRY = PACKAGE / "protocol" / "dataset_registry_v1.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _count(folder: Path, pattern: str) -> int:
    return sum(1 for _ in folder.glob(pattern)) if folder.is_dir() else 0


def class_ids_missing(root: Path, split: str = "train") -> list[str]:
    """Class names from data_template.yaml that have NO box in <split> labels (v1 det pack lost 3 classes silently)."""
    names = {}
    for line in (root / "data_template.yaml").read_text(encoding="utf-8").splitlines():
        k, _, v = line.strip().partition(":")
        if k.isdigit() and v.strip():
            names[int(k)] = v.strip()
    seen = set()
    for lab in (root / "labels" / split).glob("*.txt"):
        for line in lab.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(int(line.split()[0]))
        if len(seen) >= len(names):
            break
    return [f"{i}:{n}" for i, n in sorted(names.items()) if i not in seen]


def _is_cls(manifest: Path) -> bool:
    return str(json.loads(manifest.read_text(encoding="utf-8")).get("schema", "")).startswith("vehicle-type-cls")


def _counts_ok(root: Path, manifest: Path) -> str | None:
    """None when the extracted files match PACK_MANIFEST counts, else the first mismatch."""
    counts = json.loads(manifest.read_text(encoding="utf-8"))["counts"]
    if _is_cls(manifest):  # classification pack: counts["<split>/<class>"] images in <split>/<class>/
        for key, c in counts.items():
            got = _count(root / key, "*.jpg")
            if got != c:
                return f"{key}: expected {c}, found {got}"
        return None
    for split, c in counts.items():
        imgs, labs = _count(root / "images" / split, "*.jpg"), _count(root / "labels" / split, "*.txt")
        if imgs != c or labs != c:
            return f"{split}: expected {c}, found images={imgs} labels={labs}"
    return None


def setup(zip_path: Path, dest: Path) -> Path:
    if not zip_path.is_file():
        raise SystemExit(f"dataset zip not found: {zip_path}")
    key = zip_path.stem  # bdd100k_det_yolo_v2 | bdd100k_insseg_yolo_v1
    packs = json.loads(REGISTRY.read_text(encoding="utf-8"))["packs"]
    if key not in packs:
        raise SystemExit(f"{zip_path.name} is not a registered pack {sorted(packs)}")
    if str(packs[key].get("status", "")).startswith("INVALID"):
        raise SystemExit(f"{zip_path.name} is {packs[key]['status']}: {packs[key].get('defect', '')}")
    side = zip_path.with_suffix(".zip.sha256.json")
    if not side.is_file():
        raise SystemExit(f"missing {side.name} next to the zip - copy it together with the zip")
    want = json.loads(side.read_text(encoding="utf-8"))["sha256"]
    reg = packs[key]["sha256"]
    if reg != "PENDING_PACK_BUILD" and want != reg:
        raise SystemExit(f"{side.name} sha {want} != registered {reg} (protocol/dataset_registry_v1.json)")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    root_name = names[0].split("/", 1)[0]
    for n in names:
        if not n.startswith(root_name + "/") or ".." in Path(n).parts:
            raise SystemExit(f"unsafe or unexpected member: {n}")
    root = dest / root_name
    data_yaml = root / "data.yaml"
    manifest = root / "PACK_MANIFEST.json"
    marker = root / ".pack_sha256"  # written only after a verified extraction of exactly this zip
    if root.exists():
        if not (marker.is_file() and marker.read_text(encoding="utf-8").strip() == want):
            raise SystemExit(f"{root} exists but was not extracted from {zip_path.name} (sha {want}); "
                             "move that folder away (never reuse an unverified dataset folder) and re-run")
        target = root if _is_cls(manifest) else data_yaml
        if target.exists() and _counts_ok(root, manifest) is None:
            print(f"already set up: {target}")
            return target
    got = sha256(zip_path)
    if got != want:
        raise SystemExit(f"SHA-256 mismatch for {zip_path.name}: got {got}, expected {want}")
    print(f"sha256 ok: {got}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    bad = _counts_ok(root, manifest)
    if bad:
        raise SystemExit(bad)
    if _is_cls(manifest):  # every class needs train AND val images; Ultralytics classify reads the folder itself
        counts = json.loads(manifest.read_text(encoding="utf-8"))["counts"]
        classes = {k.split("/", 1)[1] for k in counts}
        empty = sorted(f"{sp}/{c}" for c in classes for sp in ("train", "val") if not counts.get(f"{sp}/{c}"))
        if empty:
            raise SystemExit(f"{zip_path.name}: empty class folders {empty} - broken pack, do not train")
        marker.write_text(want, encoding="utf-8")
        return root
    missing = class_ids_missing(root)
    if missing:
        raise SystemExit(f"{zip_path.name}: classes with no training box {missing} - broken pack, do not train")
    template = (root / "data_template.yaml").read_text(encoding="utf-8")
    data_yaml.write_text(template.replace("__DATASET_ROOT__", root.resolve().as_posix()), encoding="utf-8")
    marker.write_text(want, encoding="utf-8")
    return data_yaml


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args(argv)
    print(setup(a.zip, a.dest).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
