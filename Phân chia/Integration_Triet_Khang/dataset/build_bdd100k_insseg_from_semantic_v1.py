"""Build bdd100k_insseg_yolo_v1.zip (YOLO-seg) from the OFFICIAL BDD100K files that are still downloadable:
  bdd100k_images_10k.zip  (10k/{train,val,test}/*.jpg, 7000/1000/2000)
  bdd100k_seg_maps.zip    (labels/{train,val}/<id>_train_id.png, semantic train-ids 0-18, 255 = ignore)
from http://128.32.162.150/bdd100k/ (the BDD100K download portal). The official instance-segmentation package
(bdd100k_ins_seg_labels_trainval.zip) is no longer hosted (its documented mirror dl.cv.ethz.ch is NXDOMAIN, 2026-10-03).

DERIVED LABELS, NOT OFFICIAL INSTANCES: each instance = one 8-connected component of one object class in the semantic
map. Touching objects of the same class merge into one mask; one object split by an occluder becomes two. Components
smaller than --min-area pixels are dropped. Recorded in PACK_MANIFEST.json and must be disclosed in any report.

Class mapping (semantic train-id -> pack id, same ids 0-7 as the detection pack):
  11 person->0 pedestrian, 12 rider->1, 13 car->2, 14 truck->3, 15 bus->4, 16 train->5, 17 motorcycle->6, 18 bicycle->7
Checked on 200 train maps: sky (10) mean row 0.16, road (0) 0.73 / 28 % of pixels, car (13) 0.56 / 10 % of pixels.

Usage: python build_bdd100k_insseg_from_semantic_v1.py --images-zip <..10k.zip> --seg-zip <..seg_maps.zip> --out <pack.zip>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = "bdd100k_insseg_yolo"
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
TRAIN_ID_TO_PACK = {11: 0, 12: 1, 13: 2, 14: 3, 15: 4, 16: 5, 17: 6, 18: 7}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def instances_from_semantic(sem: np.ndarray, min_area: int) -> list[tuple[int, np.ndarray]]:
    """[(pack_class_id, polygon Nx2 int pixels)] - one per connected component of each object class."""
    out = []
    for tid, cls in TRAIN_ID_TO_PACK.items():
        mask = (sem == tid).astype(np.uint8)
        if not mask.any():
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = (lab == k).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(contours, key=cv2.contourArea).reshape(-1, 2)
            if len(c) >= 3:
                out.append((cls, c))
    return out


def yolo_line(cls: int, poly: np.ndarray, w: int, h: int) -> str:
    return f"{cls} " + " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in poly)


def build(images_zip: Path, seg_zip: Path, out: Path, min_area: int = 64) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    iz, sz = zipfile.ZipFile(images_zip), zipfile.ZipFile(seg_zip)
    imgs = {n: n for n in iz.namelist() if n.endswith(".jpg")}
    stats = {"counts": {}, "instances": Counter(), "images_without_objects": Counter(), "dropped_small": 0}
    part = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for split in ("train", "val"):
            labs = sorted(n for n in sz.namelist() if n.startswith(f"labels/{split}/") and n.endswith(".png"))
            n_ok = 0
            for ln in labs:
                stem = Path(ln).name.replace("_train_id.png", "")
                src = f"10k/{split}/{stem}.jpg"
                if src not in imgs:
                    raise SystemExit(f"image missing for label {ln}")
                sem = cv2.imdecode(np.frombuffer(sz.read(ln), np.uint8), cv2.IMREAD_UNCHANGED)
                h, w = sem.shape[:2]
                inst = instances_from_semantic(sem, min_area)
                for cls, _ in inst:
                    stats["instances"][NAMES[cls]] += 1
                if not inst:
                    stats["images_without_objects"][split] += 1
                z.writestr(f"{ROOT}/images/{split}/{stem}.jpg", iz.read(src))
                z.writestr(f"{ROOT}/labels/{split}/{stem}.txt", "".join(yolo_line(c, p, w, h) + "\n" for c, p in inst))
                n_ok += 1
            stats["counts"][split] = n_ok
        z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script.\npath: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
        z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
            "schema": "bdd100k-insseg-yolo-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "label_source": "DERIVED: 8-connected components of object classes in the OFFICIAL BDD100K semantic segmentation maps "
                            "(bdd100k_seg_maps.zip); not the official instance-segmentation labels, which are no longer hosted",
            "known_limitation": "touching same-class objects merge into one mask; occluder-split objects become several masks",
            "min_component_area_px": min_area, "class_map_train_id_to_pack": {str(k): NAMES[v] for k, v in TRAIN_ID_TO_PACK.items()},
            "counts": stats["counts"], "instances": dict(stats["instances"]), "images_without_objects": dict(stats["images_without_objects"]),
            "sources": {"images_zip": {"name": images_zip.name, "sha256": sha256(images_zip)},
                        "seg_maps_zip": {"name": seg_zip.name, "sha256": sha256(seg_zip)},
                        "url": "http://128.32.162.150/bdd100k/ (BDD100K download portal, accessed 2026-10-03)"},
            "builder_sha256": sha256(Path(__file__)), "split_provenance": "official BDD100K 10K train/val; test excluded",
            "license": "BDD100K license: research use; do not redistribute publicly",
            "citation": "Yu et al., BDD100K, CVPR 2020, doi:10.1109/CVPR42600.2020.00263"}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "counts": stats["counts"],
            "instances": dict(stats["instances"]), "label_source": "derived from official semantic maps (connected components)"}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-zip", type=Path, required=True)
    ap.add_argument("--seg-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=64)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.images_zip, a.seg_zip, a.out, a.min_area), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
