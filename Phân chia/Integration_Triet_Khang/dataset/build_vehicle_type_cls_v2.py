"""Build the two vehicle-type classification packs of protocol/vehicle_type_protocol_v1.json (VTC-01, v2):

  --head car   -> car_type_cls_v2.zip   : CompCars web-nature ONLY, 4 size groups (low / tall / pickup / minibus_van)
  --head truck -> truck_type_cls_v2.zip : MIO-TCD ONLY (pickup / work_van / single_unit_truck / articulated_truck)

Why v2 (dataset/VEHICLE_TYPE.md): the v1 single classifier mixed sources per class and learned the camera domain
(66 % of BDD car boxes -> truck types). Here each head sees one source, is applied only to its detector class, and 50 % of
TRAIN crops are degraded to look like dash-cam crops (night, blur, low resolution, JPEG) so clean-image cues are not enough.
Validation crops are never degraded. Every random choice is seeded by the crop name -> rebuilds are byte-identical.

Usage:
  python build_vehicle_type_cls_v2.py --head car   --compcars <extracted .../data> --out <car_type_cls_v2.zip>
  python build_vehicle_type_cls_v2.py --head truck --miotcd-tar <MIO-TCD-Localization.tar> --out <truck_type_cls_v2.zip>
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

from build_vehicle_type_cls_v1 import VIEWPOINTS, compcars_type_names, crop_jpg, is_val_model, sha256

PACKAGE = Path(__file__).resolve().parents[1]
VTP_FILE = PACKAGE / "protocol" / "vehicle_type_protocol_v1.json"
VTP = json.loads(VTP_FILE.read_text(encoding="utf-8"))
ROOTS = {"car": "car_type_cls", "truck": "truck_type_cls"}
MIOTCD_TRUCK = {"pickup_truck": "pickup", "work_van": "work_van", "single_unit_truck": "single_unit_truck",
                "articulated_truck": "articulated_truck"}
DEGRADE_FRACTION = 0.5


def rng_for(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def degrade(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """Dash-cam look: any non-empty subset of {downscale, blur, night, jpeg}. Returns the image and the applied ops."""
    h, w = img.shape[:2]
    ops = [op for op, p in (("downscale", .6), ("blur", .5), ("night", .4), ("jpeg", .7)) if rng.random() < p] or ["jpeg"]
    out = img.copy()
    if "downscale" in ops:
        f = rng.uniform(.25, .6)
        small = cv2.resize(out, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if "blur" in ops:
        if rng.random() < .5:
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.6, 2.0))
        else:  # motion blur: a rotated line kernel
            k = int(rng.choice([5, 7, 9]))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1.0
            rot = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), float(rng.uniform(0, 180)), 1.0)
            ker = cv2.warpAffine(ker, rot, (k, k))
            out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
    if "night" in ops:
        x = (out.astype(np.float32) / 255.0) ** rng.uniform(1.4, 2.2) * rng.uniform(.2, .5)
        x += rng.normal(0, rng.uniform(2, 8) / 255.0, x.shape)
        out = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if "jpeg" in ops:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 61))])
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else None
        out = dec if dec is not None else out
    return out, ops


def write_crop(z: zipfile.ZipFile, root: str, split: str, cls: str, name: str, jpg: bytes, counts: Counter, notes: Counter) -> None:
    if split == "train":
        rng = rng_for(f"{root}/{name}")
        if rng.random() < DEGRADE_FRACTION:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f"cannot decode crop {name}")
            img, ops = degrade(img, rng)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            jpg = buf.tobytes() if ok else jpg
            notes["train_degraded"] += 1
            for op in ops:
                notes[f"train_degraded_{op}"] += 1
    z.writestr(f"{root}/{split}/{cls}/{name}.jpg", jpg)
    counts[f"{split}/{cls}"] += 1


def add_car(z: zipfile.ZipFile, data: Path, counts: Counter, notes: Counter) -> dict:
    head = VTP["heads"]["car"]
    group_of = {t: g for g, ts in head["class_definition"].items() for t in ts}
    types = compcars_type_names(data / "misc" / "car_type.mat")
    unknown = sorted(set(types.values()) - set(group_of))
    if unknown:
        raise SystemExit(f"CompCars types {unknown} have no size group in vehicle_type_protocol_v1.json")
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
        buf = np.fromfile(str(img_path), np.uint8) if img_path.is_file() else np.empty(0, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None  # imread fails on non-ASCII paths; 0 B = lost part
        if img is None:
            notes["compcars_missing_image"] += 1
            continue
        jpg = crop_jpg(img, x1 - 1, y1 - 1, x2, y2)
        if jpg is None:
            notes["compcars_tiny_box"] += 1
            continue
        split = "val" if is_val_model(model) else "train"
        write_crop(z, ROOTS["car"], split, group_of[types[t]], f"cc_{make}_{model}_{rel.parts[2]}_{lab.stem}", jpg, counts, notes)
        notes[f"viewpoint_{VIEWPOINTS.get(view, 'other')}"] += 1
    return {"type_names": types, "size_groups": head["class_definition"], "val_split": "15 % of CompCars model_ids (unseen models)"}


def add_truck(z: zipfile.ZipFile, tar_path: Path, counts: Counter, notes: Counter) -> dict:
    prefix = "MIO-TCD-Localization/"
    with tarfile.open(tar_path, "r:") as tf:
        gt = tf.extractfile(prefix + "gt_train.csv")
        if gt is None:
            raise SystemExit("gt_train.csv missing in MIO-TCD tar")
        boxes = defaultdict(list)
        for row in csv.reader(io.TextIOWrapper(gt, encoding="utf-8")):
            if row[1] in MIOTCD_TRUCK:
                boxes[row[0]].append((MIOTCD_TRUCK[row[1]], *(float(v) for v in row[2:6])))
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
                write_crop(z, ROOTS["truck"], split, cls, f"mio_{iid}_{k}", jpg, counts, notes)
    return {"class_map": MIOTCD_TRUCK, "val_split": "MIO-TCD image id % 10 == 0"}


def build(head: str, out: Path, compcars: Path | None = None, miotcd_tar: Path | None = None) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    counts, notes = Counter(), Counter()
    part = out.with_name(out.name + ".partial")
    root = ROOTS[head]
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        if head == "car":
            if not compcars:
                raise SystemExit("--compcars is required for --head car")
            src = add_car(z, compcars, counts, notes)
            sources = {"compcars": {"path": str(compcars), "attributes_sha256": sha256(compcars / "misc" / "attributes.txt"),
                                    "url": "https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/"}}
        else:
            if not miotcd_tar:
                raise SystemExit("--miotcd-tar is required for --head truck")
            src = add_truck(z, miotcd_tar, counts, notes)
            sources = {"miotcd": {"tar": miotcd_tar.name, "sha256": sha256(miotcd_tar),
                                  "url": "https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar"}}
        classes = sorted({k.split("/", 1)[1] for k in counts})
        if classes != VTP["heads"][head]["classes"]:
            raise SystemExit(f"built classes {classes} != protocol {VTP['heads'][head]['classes']}")
        empty = [f"{sp}/{c}" for c in classes for sp in ("train", "val") if not counts[f"{sp}/{c}"]]
        if empty:
            raise SystemExit(f"empty class folders {empty}")
        z.writestr(f"{root}/PACK_MANIFEST.json", json.dumps({
            "schema": "vehicle-type-cls-pack-v2", "head": head, "created_utc": datetime.now(timezone.utc).isoformat(),
            "classes": classes, "counts": dict(sorted(counts.items())), "notes": dict(sorted(notes.items())), "source_detail": src,
            "train_degradation": {"fraction": DEGRADE_FRACTION, "ops": "downscale .25-.6 (p .6), gaussian/motion blur (p .5), "
                                  "night gamma 1.4-2.2 x gain .2-.5 + noise (p .4), JPEG q25-60 (p .7); seeded by crop name; val untouched"},
            "crop": {"margin": 0.08, "max_side_px": 320, "jpeg_quality": 95}, "sources": sources,
            "protocol_sha256": sha256(VTP_FILE), "builder_sha256": sha256(Path(__file__)),
            "license": "CompCars: non-commercial research only, no redistribution; MIO-TCD: CC BY-NC-SA 4.0"}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "head": head, "bytes": out.stat().st_size, "sha256": sha256(out), "classes": classes,
            "counts": dict(sorted(counts.items())), "notes": dict(sorted(notes.items()))}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, choices=sorted(ROOTS))
    ap.add_argument("--compcars", type=Path)
    ap.add_argument("--miotcd-tar", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.head, a.out, a.compcars, a.miotcd_tar), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
