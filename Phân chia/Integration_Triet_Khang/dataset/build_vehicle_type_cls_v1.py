"""Build vehicle_type_cls_v1.zip - an image-classification pack (Ultralytics "classify" folder layout) of vehicle BODY TYPES,
so a 2nd stage can label each car/truck detection with a type and pick a type-specific size prior for distance estimation.

Sources (both official):
  CompCars web-nature data (https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/, instruction.txt: data.zip + data.z01-z22,
    password published in instruction.txt). Extracted folder `data/` with
      image/<make>/<model>/<year>/<img>.jpg, label/<make>/<model>/<year>/<img>.txt (line1 viewpoint, line3 "x1 y1 x2 y2"),
      misc/attributes.txt ("model_id max_speed displacement doors seats type", type 1..12, 0 = unavailable),
      misc/car_type.mat (names of types 1..12).
  MIO-TCD-Localization.tar (optional, --miotcd-tar) for truck/van types CompCars lacks: work_van, single_unit_truck,
    articulated_truck (its pickup_truck is NOT used, see MIOTCD_TO_TYPE). Fixed traffic cameras -> recorded as a separate source.

Split: by CompCars MODEL (hash of model_id) so validation measures generalisation to unseen car models, ~15 % of models in val;
MIO-TCD crops follow the det pack split (val = image id % 10 == 0). Crops = bbox + 8 % margin, longer side resized to <= 320 px,
JPEG q95. Images with type 0 / unknown viewpoint are kept only if they have a type; viewpoint counts are recorded.
License: CompCars non-commercial research only, no redistribution; MIO-TCD CC BY-NC-SA 4.0.

Usage: python build_vehicle_type_cls_v1.py --compcars <extracted .../data> [--miotcd-tar <MIO-TCD-Localization.tar>] --out <pack.zip>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = "vehicle_type_cls"
MAX_SIDE = 320
MARGIN = 0.08
# MIO-TCD only supplies types CompCars lacks. Its pickup_truck crops are NOT merged into "pickup": that would make the
# class ~96 % elevated surveillance views and let the classifier key on the camera domain instead of the body shape.
MIOTCD_TO_TYPE = {"work_van": "work_van", "single_unit_truck": "single_unit_truck", "articulated_truck": "articulated_truck"}
VIEWPOINTS = {-1: "uncertain", 1: "front", 2: "rear", 3: "side", 4: "front_side", 5: "rear_side"}
# CompCars has 12 types, several with only 13-22 car models. The classifier exists to pick a SIZE prior, so body types of
# similar dimensions are merged (recorded in PACK_MANIFEST.json -> type_merge); unlisted types keep their own class.
TYPE_MERGE = {"fastback": "sedan", "estate": "sedan", "crossover": "suv", "convertible": "sports", "hardtop_convertible": "sports"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def slug(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def compcars_type_names(mat_path: Path) -> dict[int, str]:
    """car_type.mat -> {1: 'mpv', ...}: the only cell/char array variable in the file, in type-id order."""
    from scipy.io import loadmat
    m = loadmat(str(mat_path))
    vars_ = [v for k, v in m.items() if not k.startswith("__")]
    if len(vars_) != 1:
        raise SystemExit(f"{mat_path}: expected one variable, got {[k for k in m if not k.startswith('__')]}")
    flat = [x for x in np.asarray(vars_[0]).ravel()]
    names = [str(np.asarray(x).ravel()[0]) if np.asarray(x).size else "" for x in flat]
    return {i + 1: slug(n) for i, n in enumerate(names)}


def is_val_model(model_id: str, val_pct: int = 15) -> bool:
    return int(hashlib.sha256(f"compcars-model-{model_id}".encode()).hexdigest(), 16) % 100 < val_pct


def crop_jpg(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> bytes | None:
    h, w = img.shape[:2]
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    a, b = int(max(0, x1 - mx)), int(max(0, y1 - my))
    c, d = int(min(w, x2 + mx)), int(min(h, y2 + my))
    if c - a < 16 or d - b < 16:
        return None
    crop = img[b:d, a:c]
    s = MAX_SIDE / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes() if ok else None


def add_compcars(z: zipfile.ZipFile, data: Path, counts: Counter, notes: Counter) -> dict:
    types = compcars_type_names(data / "misc" / "car_type.mat")
    model_type = {}
    for line in (data / "misc" / "attributes.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 6 and parts[0].isdigit():
            model_type[parts[0]] = int(float(parts[5]))
    for lab in sorted((data / "label").rglob("*.txt")):
        rel = lab.relative_to(data / "label")
        make, model = rel.parts[0], rel.parts[1]
        t = model_type.get(model, 0)
        if t not in types:
            notes["compcars_no_type"] += 1
            continue
        lines = lab.read_text(encoding="utf-8").split("\n")
        try:
            view = int(lines[0])
            x1, y1, x2, y2 = (float(v) for v in lines[2].split()[:4])
        except (ValueError, IndexError):
            notes["compcars_bad_label"] += 1
            continue
        img_path = data / "image" / rel.with_suffix(".jpg")
        # np.fromfile + imdecode: cv2.imread cannot open non-ASCII paths on Windows (e.g. "E:\Đồ án")
        buf = np.fromfile(str(img_path), np.uint8) if img_path.is_file() else np.empty(0, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None  # 0-byte files = parts lost from a split archive
        if img is None:
            notes["compcars_missing_image"] += 1
            continue
        jpg = crop_jpg(img, x1 - 1, y1 - 1, x2, y2)  # CompCars boxes are 1-based
        if jpg is None:
            notes["compcars_tiny_box"] += 1
            continue
        split = "val" if is_val_model(model) else "train"
        cls = TYPE_MERGE.get(types[t], types[t])
        z.writestr(f"{ROOT}/{split}/{cls}/cc_{make}_{model}_{rel.parts[2]}_{lab.stem}.jpg", jpg)
        counts[f"{split}/{cls}"] += 1
        notes[f"viewpoint_{VIEWPOINTS.get(view, 'other')}"] += 1
    return {"type_names": types, "type_merge": TYPE_MERGE, "val_split": "15 % of model_ids by sha256 hash (unseen models in val)"}


def add_miotcd(z: zipfile.ZipFile, tar_path: Path, counts: Counter, notes: Counter) -> None:
    prefix = "MIO-TCD-Localization/"
    with tarfile.open(tar_path, "r:") as tf:
        gt = tf.extractfile(prefix + "gt_train.csv")
        if gt is None:
            raise SystemExit("gt_train.csv missing in MIO-TCD tar")
        boxes = defaultdict(list)
        for row in csv.reader(io.TextIOWrapper(gt, encoding="utf-8")):
            if row[1] in MIOTCD_TO_TYPE:
                boxes[row[0]].append((MIOTCD_TO_TYPE[row[1]], *(float(v) for v in row[2:6])))
        for m in tf:
            if not (m.isfile() and m.name.startswith(prefix + "train/")):
                continue
            iid = Path(m.name).stem
            if iid not in boxes:
                continue
            fh = tf.extractfile(m)
            img = cv2.imdecode(np.frombuffer(fh.read(), np.uint8), cv2.IMREAD_COLOR) if fh else None
            if img is None:
                notes["miotcd_bad_image"] += 1
                continue
            split = "val" if int(iid) % 10 == 0 else "train"
            for k, (cls, x1, y1, x2, y2) in enumerate(boxes[iid]):
                jpg = crop_jpg(img, x1, y1, x2, y2)
                if jpg is None:
                    notes["miotcd_tiny_box"] += 1
                    continue
                z.writestr(f"{ROOT}/{split}/{cls}/mio_{iid}_{k}.jpg", jpg)
                counts[f"{split}/{cls}"] += 1


def build(compcars: Path, out: Path, miotcd_tar: Path | None = None) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    counts, notes = Counter(), Counter()
    part = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        cc = add_compcars(z, compcars, counts, notes)
        if not sum(counts.values()):
            raise SystemExit(f"CompCars produced no crops from {compcars} (notes: {dict(notes)}) - check the extraction/paths")
        if miotcd_tar:
            add_miotcd(z, miotcd_tar, counts, notes)
        classes = sorted({k.split("/", 1)[1] for k in counts})
        missing_val = [c for c in classes if not counts[f"val/{c}"]]
        if missing_val:
            raise SystemExit(f"classes without validation images: {missing_val}")
        z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
            "schema": "vehicle-type-cls-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "classes": classes, "counts": dict(sorted(counts.items())), "notes": dict(notes), "compcars": cc,
            "crop": {"margin": MARGIN, "max_side_px": MAX_SIDE, "jpeg_quality": 95},
            "sources": {"compcars": {"path": str(compcars), "attributes_sha256": sha256(compcars / "misc" / "attributes.txt"),
                                     "url": "https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/"},
                        "miotcd": ({"tar": miotcd_tar.name, "sha256": sha256(miotcd_tar)} if miotcd_tar else None)},
            "builder_sha256": sha256(Path(__file__)),
            "license": "CompCars: non-commercial research only, no redistribution; MIO-TCD: CC BY-NC-SA 4.0",
            "citation": ["Yang et al., A Large-Scale Car Dataset for Fine-Grained Categorization and Verification, CVPR 2015",
                         "Luo et al., MIO-TCD, IEEE TIP 2018"]}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "classes": classes, "counts": dict(sorted(counts.items()))}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compcars", type=Path, required=True, help="extracted CompCars 'data' folder")
    ap.add_argument("--miotcd-tar", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.compcars, a.out, a.miotcd_tar), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
