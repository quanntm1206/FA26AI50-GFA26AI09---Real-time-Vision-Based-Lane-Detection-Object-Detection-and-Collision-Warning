"""Pack BDD100K instance segmentation (official 10K split: train 7,000 / val 1,000; test has no public labels) into ONE
Ultralytics-segment zip for training yolo11s-seg / yolov8s-seg.

Expected source (placed by the user after registering on the BDD100K site; see BDD100K_INSSEG.md):
  <src>/images/10k/{train,val}/*.jpg
  <src>/labels/ins_seg/polygons/ins_seg_{train,val}.json   (Scalabel JSON with poly2d)   -- preferred, stdlib only
  or <src>/labels/ins_seg/rles/ins_seg_{train,val}.json    (Scalabel JSON with rle)      -- needs pycocotools + opencv
Layout inside the zip:
  bdd100k_insseg_yolo/images/{train,val}/*.jpg
  bdd100k_insseg_yolo/labels/{train,val}/*.txt   (YOLO-seg: cls x1 y1 x2 y2 ... normalised, one polygon per line)
  bdd100k_insseg_yolo/data_template.yaml + PACK_MANIFEST.json
Class ids 0-7 = pedestrian, rider, car, truck, bus, train, motorcycle, bicycle (identical to the detection ids 0-7).
Labels of other categories, and labels flagged crowd/ignore, are skipped and counted. Never overwrites the output.
Usage: python build_bdd100k_insseg_yolo_pack_v1.py [--src DIR] [--out ZIP] [--check-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SRC = Path(r"E:\Đồ án\data\canonical\BDD100K_insseg")
DEFAULT_OUT = Path(r"E:\Đồ án\data\packages\bdd100k_insseg_yolo_v1.zip")
ROOT = "bdd100k_insseg_yolo"
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
EXPECTED = {"train": 7000, "val": 1000}


def _labels_file(src: Path, split: str) -> tuple[Path, str]:
    for kind in ("polygons", "rles"):
        p = src / "labels" / "ins_seg" / kind / f"ins_seg_{split}.json"
        if p.is_file():
            return p, kind
    raise SystemExit(f"no ins_seg_{split}.json under {src / 'labels' / 'ins_seg'}/(polygons|rles)")


def _frames(doc) -> list[dict]:
    frames = doc["frames"] if isinstance(doc, dict) and "frames" in doc else doc
    if not isinstance(frames, list) or not frames or "name" not in frames[0]:
        raise SystemExit("unexpected Scalabel structure: expected a list of frames with 'name' and 'labels'")
    return frames


def _polys_from_label(lab: dict, kind: str, w: int, h: int) -> list[list[tuple[float, float]]]:
    if kind == "polygons":
        polys = []
        for p in lab.get("poly2d") or []:
            verts = p.get("vertices")
            if not verts or len(verts) < 3:
                continue
            if "C" in str(p.get("types", "")):  # bezier control points are not polygon vertices
                raise SystemExit("poly2d with bezier 'C' types found; use the RLE labels instead")
            polys.append([(float(x), float(y)) for x, y in verts])
        return polys
    import cv2
    import numpy as np
    from pycocotools import mask as mask_utils
    rle = lab.get("rle")
    if not rle:
        return []
    m = mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode() if isinstance(rle["counts"], str) else rle["counts"]})
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [[(float(x), float(y)) for x, y in c.reshape(-1, 2)] for c in contours if len(c) >= 3]


def build(src: Path, out: Path, check_only: bool) -> dict:
    from PIL import Image  # pillow is in env/requirements-integration.txt
    if out.exists() and not check_only:
        raise SystemExit(f"refusing to overwrite {out}")
    stats = {"counts": {}, "instances": Counter(), "skipped": Counter(), "label_kind": {}, "label_sha256": {}}
    plan = {}
    for split in ("train", "val"):
        lf, kind = _labels_file(src, split)
        stats["label_kind"][split] = kind
        stats["label_sha256"][split] = hashlib.sha256(lf.read_bytes()).hexdigest()
        frames = _frames(json.loads(lf.read_text(encoding="utf-8")))
        rows = []
        for fr in frames:
            img = src / "images" / "10k" / split / fr["name"]
            if not img.is_file():
                raise SystemExit(f"missing image {img}")
            with Image.open(img) as im:
                w, h = im.size
            lines = []
            for lab in fr.get("labels") or []:
                cat, attr = lab.get("category"), lab.get("attributes") or {}
                if cat not in NAMES:
                    stats["skipped"][f"category:{cat}"] += 1
                    continue
                if attr.get("crowd") or attr.get("ignore"):
                    stats["skipped"]["crowd_or_ignore"] += 1
                    continue
                for poly in _polys_from_label(lab, kind, w, h):
                    coords = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in poly)
                    lines.append(f"{NAMES.index(cat)} {coords}")
                    stats["instances"][cat] += 1
            rows.append((img, "\n".join(lines) + ("\n" if lines else "")))
        stats["counts"][split] = len(rows)
        plan[split] = rows
    for split, n in EXPECTED.items():
        if stats["counts"][split] != n:
            print(f"WARNING: {split} has {stats['counts'][split]} images, official split is {n} - record this in the pack manifest")
    if check_only:
        return {"check_only": True, **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()}}
    part = out.with_suffix(".partial")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for split, rows in plan.items():
            for img, text in rows:
                z.write(img, f"{ROOT}/images/{split}/{img.name}")
                z.writestr(f"{ROOT}/labels/{split}/{img.stem}.txt", text)
        z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script.\npath: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
        z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
            "schema": "bdd100k-insseg-yolo-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(), "source": str(src),
            "split_provenance": "official BDD100K 10K ins_seg train/val; test excluded (no public labels)",
            "counts": stats["counts"], "expected_counts": EXPECTED, "classes": NAMES, "instances": dict(stats["instances"]),
            "skipped": dict(stats["skipped"]), "label_kind": stats["label_kind"], "label_sha256": stats["label_sha256"],
            "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "license": "BDD100K license: research use; do not redistribute publicly",
            "citation": "Yu et al., BDD100K, CVPR 2020, doi:10.1109/CVPR42600.2020.00263"}, indent=2, ensure_ascii=False))
    part.rename(out)
    h = hashlib.sha256()
    with out.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": h.hexdigest(), "counts": stats["counts"]}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check-only", action="store_true", help="validate source and print counts, write nothing")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.src, a.out, a.check_only), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
