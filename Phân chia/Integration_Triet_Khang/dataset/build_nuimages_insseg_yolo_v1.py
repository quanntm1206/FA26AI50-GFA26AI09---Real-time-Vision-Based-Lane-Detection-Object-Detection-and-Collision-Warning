"""Build nuimages_insseg_yolo_v1.zip (YOLO-seg, same 8 class ids as the BDD100K packs) from the OFFICIAL nuImages release
(https://www.nuscenes.org/nuimages#download, login required): extract the metadata + samples archives into one dataroot:
  <dataroot>/v1.0-train/{category,object_ann,sample_data}.json, <dataroot>/v1.0-val/..., <dataroot>/samples/CAM_*/*.jpg

Labels are the OFFICIAL nuImages instance masks (object_ann.mask, COCO RLE with base64 'counts', see nuscenes-devkit
nuimages/utils/utils.py mask_decode). The RLE string codec below re-implements cocoapi common/maskApi.c rleFrString, so
pycocotools is not needed. Only key frames are annotated (schema_nuimages.md) -> only key-frame images are packed.

Class mapping (nuScenes taxonomy name -> pack id); everything else is skipped and counted in PACK_MANIFEST.json:
  human.pedestrian.{adult,child,construction_worker,police_officer} -> 0 pedestrian
  vehicle.car -> 2 car (nuScenes: "Car or Van or SUV")     vehicle.truck -> 3 truck (includes pick-ups)
  vehicle.bus.{bendy,rigid} -> 4 bus                       vehicle.motorcycle -> 6, vehicle.bicycle -> 7
  No 'rider' (1) or 'train' (5) class in nuScenes: riders are part of the bicycle/motorcycle annotation.
  Skipped: vehicle.construction, vehicle.trailer, vehicle.emergency.*, human.pedestrian.{stroller,wheelchair,personal_mobility},
  animal, movable_object.*, static_object.*, any object_ann whose mask is null.
Splits: v1.0-train -> train, v1.0-val -> val; v1.0-test has no public labels and is excluded.

Usage: python build_nuimages_insseg_yolo_v1.py --dataroot <nuimages dir> --out <pack.zip>
"""
from __future__ import annotations

import argparse
import base64
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from build_bdd100k_insseg_from_semantic_v1 import NAMES, sha256, yolo_line
from build_cityscapes_insseg_yolo_v1 import instance_polygon

ROOT = "nuimages_insseg_yolo"
CATEGORY_TO_PACK = {
    "human.pedestrian.adult": 0, "human.pedestrian.child": 0, "human.pedestrian.construction_worker": 0,
    "human.pedestrian.police_officer": 0,
    "vehicle.car": 2, "vehicle.truck": 3, "vehicle.bus.bendy": 4, "vehicle.bus.rigid": 4,
    "vehicle.motorcycle": 6, "vehicle.bicycle": 7,
}
SPLITS = {"train": "v1.0-train", "val": "v1.0-val"}


def rle_counts_from_string(s: bytes) -> list[int]:
    """cocoapi maskApi.c rleFrString: LEB128-like, 6 bits per char (ascii 48..111), counts after the 3rd are deltas."""
    cnts: list[int] = []
    p = 0
    while p < len(s):
        x = k = 0
        more = True
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def rle_counts_to_string(cnts: list[int]) -> bytes:
    """cocoapi maskApi.c rleToString (used by the tests to round-trip)."""
    out = bytearray()
    for i, x in enumerate(cnts):
        if i > 2:
            x -= cnts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(c + 48)
    return bytes(out)


def mask_decode(mask: dict) -> np.ndarray:
    """nuImages object_ann.mask -> HxW uint8. Runs alternate 0/1 starting with 0, in column-major (Fortran) order."""
    h, w = mask["size"]
    cnts = rle_counts_from_string(base64.b64decode(mask["counts"]))
    if sum(cnts) != h * w:
        raise ValueError(f"RLE covers {sum(cnts)} pixels, expected {h * w}")
    flat = np.repeat(np.arange(len(cnts)) % 2, cnts).astype(np.uint8)
    return flat.reshape(w, h).T


def _load(dataroot: Path, version: str, table: str) -> list[dict]:
    return json.loads((dataroot / version / f"{table}.json").read_text(encoding="utf-8"))


def build(dataroot: Path, out: Path, min_area: int = 64) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    counts, inst, notes = {}, Counter(), Counter()
    meta_sha = {}
    part = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for split, version in SPLITS.items():
            for t in ("category", "object_ann", "sample_data"):
                meta_sha[f"{version}/{t}.json"] = sha256(dataroot / version / f"{t}.json")
            cat = {c["token"]: c["name"] for c in _load(dataroot, version, "category")}
            anns: dict[str, list[dict]] = {}
            for a in _load(dataroot, version, "object_ann"):
                anns.setdefault(a["sample_data_token"], []).append(a)
            keyframes = sorted((sd for sd in _load(dataroot, version, "sample_data") if sd["is_key_frame"]), key=lambda sd: sd["filename"])
            for sd in keyframes:
                src = dataroot / sd["filename"]
                if not src.is_file():
                    raise SystemExit(f"image missing: {src}")
                w, h = sd["width"], sd["height"]
                lines = []
                for a in anns.get(sd["token"], []):
                    name = cat[a["category_token"]]
                    if name not in CATEGORY_TO_PACK:
                        notes[f"skipped_{name}"] += 1
                        continue
                    if a["mask"] is None:
                        notes["skipped_null_mask"] += 1
                        continue
                    m = mask_decode(a["mask"])
                    if m.shape != (h, w):
                        raise SystemExit(f"mask size {m.shape} != image {(h, w)} for object_ann {a['token']}")
                    if int(m.sum()) < min_area:
                        notes["dropped_small"] += 1
                        continue
                    poly, parts = instance_polygon(m)
                    if poly is None:
                        notes["dropped_degenerate"] += 1
                        continue
                    if parts > 1:
                        notes["multi_part_instances_merged"] += 1
                    cls = CATEGORY_TO_PACK[name]
                    inst[NAMES[cls]] += 1
                    lines.append(yolo_line(cls, poly, w, h))
                if not lines:
                    notes[f"images_without_objects_{split}"] += 1
                stem = Path(sd["filename"]).stem
                z.write(src, f"{ROOT}/images/{split}/{stem}{src.suffix}")
                z.writestr(f"{ROOT}/labels/{split}/{stem}.txt", "".join(line + "\n" for line in lines))
            counts[split] = len(keyframes)
        z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script.\npath: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
        z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
            "schema": "nuimages-insseg-yolo-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "label_source": "OFFICIAL nuImages instance masks (object_ann.mask, key frames only)",
            "known_limitation": "no rider/train classes (riders are inside bicycle/motorcycle masks); occluder-split instances are "
                                "joined into one polygon with zero-width bridges; car includes vans/SUVs and truck includes pick-ups (nuScenes taxonomy)",
            "min_instance_area_px": min_area, "class_map": {k: NAMES[v] for k, v in CATEGORY_TO_PACK.items()},
            "counts": counts, "instances": dict(inst), "notes": dict(notes),
            "sources": {"metadata_sha256": meta_sha, "url": "https://www.nuscenes.org/nuimages#download"},
            "builder_sha256": sha256(Path(__file__)), "split_provenance": "official nuImages v1.0-train / v1.0-val; test excluded",
            "license": "nuScenes/nuImages terms of use: non-commercial; do not redistribute",
            "citation": "Caesar et al., nuScenes: A multimodal dataset for autonomous driving, CVPR 2020"}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "counts": counts, "instances": dict(inst),
            "notes": dict(notes), "label_source": "official nuImages instance masks"}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataroot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=64)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.dataroot, a.out, a.min_area), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
