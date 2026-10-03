"""Build cityscapes_insseg_yolo_v1.zip (YOLO-seg, same 8 classes / ids as the BDD100K packs) from the OFFICIAL Cityscapes files
  leftImg8bit_trainvaltest.zip  (leftImg8bit/{train,val,test}/<city>/<city>_<seq>_<frame>_leftImg8bit.png)
  gtFine_trainvaltest.zip       (gtFine/{train,val,test}/<city>/<city>_<seq>_<frame>_gtFine_instanceIds.png)
downloaded (after registration) from https://www.cityscapes-dataset.com/downloads/.

Labels are the OFFICIAL fine instance annotations (not derived). Encoding, per cityscapesScripts
preparation/json2instanceImg.py: a pixel value >= 1000 is labelId * 1000 + instance index; a value < 1000 is a plain labelId
(stuff, or a "group" of objects the annotators could not separate). Groups have no instances and are skipped (counted).

Class mapping (cityscapesScripts helpers/labels.py labelId -> pack id):
  24 person->0 pedestrian, 25 rider->1, 26 car->2, 27 truck->3, 28 bus->4, 31 train->5, 32 motorcycle->6, 33 bicycle->7
  29 caravan, 30 trailer: trainId 255 (ignored in the official benchmark) -> skipped.
Splits: official train (2975) -> train, official val (500) -> val; test has no public labels and is excluded.
Images are copied byte-for-byte (PNG, no re-encoding).

Usage: python build_cityscapes_insseg_yolo_v1.py --images-zip <leftImg8bit_trainvaltest.zip> --gt-zip <gtFine_trainvaltest.zip> --out <pack.zip>
"""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from build_bdd100k_insseg_from_semantic_v1 import NAMES, sha256, yolo_line

ROOT = "cityscapes_insseg_yolo"
LABEL_ID_TO_PACK = {24: 0, 25: 1, 26: 2, 27: 3, 28: 4, 31: 5, 32: 6, 33: 7}
SKIPPED_LABEL_IDS = {29: "caravan", 30: "trailer"}


def largest_polygon(mask: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Largest external contour of a binary mask and the number of separate parts (occluder-split instances have > 1)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    c = max(contours, key=cv2.contourArea).reshape(-1, 2)
    return (c if len(c) >= 3 else None), len(contours)


def instances_from_ids(ids: np.ndarray, min_area: int, stats: Counter) -> list[tuple[int, np.ndarray]]:
    out = []
    for v in np.unique(ids):
        v = int(v)
        label_id = v // 1000 if v >= 1000 else v
        if label_id in SKIPPED_LABEL_IDS:
            stats[f"skipped_{SKIPPED_LABEL_IDS[label_id]}"] += 1
            continue
        if label_id not in LABEL_ID_TO_PACK:
            continue
        if v < 1000:
            stats["skipped_group_regions"] += 1
            continue
        m = ids == v
        if int(m.sum()) < min_area:
            stats["dropped_small"] += 1
            continue
        poly, parts = largest_polygon(m)
        if poly is None:
            stats["dropped_degenerate"] += 1
            continue
        if parts > 1:
            stats["multi_part_instances_largest_part_kept"] += 1
        out.append((LABEL_ID_TO_PACK[label_id], poly))
    return out


def build(images_zip: Path, gt_zip: Path, out: Path, min_area: int = 64) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    iz, gz = zipfile.ZipFile(images_zip), zipfile.ZipFile(gt_zip)
    imgs = set(iz.namelist())
    counts, inst, notes = {}, Counter(), Counter()
    part = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for split in ("train", "val"):
            labs = sorted(n for n in gz.namelist() if n.startswith(f"gtFine/{split}/") and n.endswith("_gtFine_instanceIds.png"))
            for ln in labs:
                stem = Path(ln).name.replace("_gtFine_instanceIds.png", "")
                city = Path(ln).parent.name
                src = f"leftImg8bit/{split}/{city}/{stem}_leftImg8bit.png"
                if src not in imgs:
                    raise SystemExit(f"image missing for label {ln}")
                ids = cv2.imdecode(np.frombuffer(gz.read(ln), np.uint8), cv2.IMREAD_UNCHANGED)
                if ids is None or ids.ndim != 2:
                    raise SystemExit(f"unreadable instanceIds png {ln}")
                h, w = ids.shape
                found = instances_from_ids(ids.astype(np.int64), min_area, notes)
                for c, _ in found:
                    inst[NAMES[c]] += 1
                if not found:
                    notes[f"images_without_objects_{split}"] += 1
                z.writestr(f"{ROOT}/images/{split}/{stem}.png", iz.read(src))
                z.writestr(f"{ROOT}/labels/{split}/{stem}.txt", "".join(yolo_line(c, p, w, h) + "\n" for c, p in found))
            counts[split] = len(labs)
        z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script.\npath: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
        z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
            "schema": "cityscapes-insseg-yolo-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "label_source": "OFFICIAL Cityscapes gtFine instance annotations (gtFine_trainvaltest.zip, *_gtFine_instanceIds.png)",
            "known_limitation": "instances split by an occluder keep only their largest part (YOLO-seg = one polygon per instance); "
                                "group regions (no instance id) and caravan/trailer are skipped; no 'rider-free' bicycle distinction",
            "min_instance_area_px": min_area, "class_map_label_id_to_pack": {str(k): NAMES[v] for k, v in LABEL_ID_TO_PACK.items()},
            "skipped_label_ids": {str(k): v for k, v in SKIPPED_LABEL_IDS.items()},
            "counts": counts, "instances": dict(inst), "notes": dict(notes),
            "sources": {"images_zip": {"name": images_zip.name, "sha256": sha256(images_zip)},
                        "gt_zip": {"name": gt_zip.name, "sha256": sha256(gt_zip)},
                        "url": "https://www.cityscapes-dataset.com/downloads/"},
            "builder_sha256": sha256(Path(__file__)), "split_provenance": "official Cityscapes train/val; test excluded (no public labels)",
            "license": "Cityscapes license: non-commercial research/teaching only; do not redistribute",
            "citation": "Cordts et al., The Cityscapes Dataset for Semantic Urban Scene Understanding, CVPR 2016"}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "counts": counts, "instances": dict(inst),
            "notes": dict(notes), "label_source": "official Cityscapes gtFine instances"}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-zip", type=Path, required=True)
    ap.add_argument("--gt-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=64)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.images_zip, a.gt_zip, a.out, a.min_area), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
