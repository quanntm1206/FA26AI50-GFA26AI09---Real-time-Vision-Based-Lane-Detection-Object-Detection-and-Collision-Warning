"""Build bdd100k_det_yolo_v2.zip - fixes v1, which has NO pedestrian / motorcycle / bicycle boxes.

Root cause of v1: the canonical YOLO labels (canonical/BDD100K/yolo/*/labels) were converted from the official
bdd100k_labels_images_{train,val}.json (2018 format) looking for the category names "pedestrian", "motorcycle",
"bicycle", but that format calls them "person", "motor", "bike" -> those boxes were silently dropped
(val alone: 13,262 person + 452 motor + 1,007 bike).

v2 converts the OFFICIAL JSON directly with an explicit name map and FAILS on any unknown box category.
Same image set as v1 (the canonical label stems: train 69,863 with annotation records, val 10,000; test excluded),
same class order/ids, same line format "<id> cx cy w h" (6 decimals, normalised by the image size).
--verify-against-v1 checks that, for every image, the lines of the 7 classes v1 did contain are identical to v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(r"E:\Đồ án\data\canonical\BDD100K")
ROOT = "bdd100k_det_yolo"
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
JSON_TO_ID = {"person": 0, "rider": 1, "car": 2, "truck": 3, "bus": 4, "train": 5, "motor": 6, "bike": 7,
              "traffic light": 8, "traffic sign": 9}
W, H = 1280, 720  # all BDD100K 100K images


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def yolo_lines(frame: dict, stats: Counter) -> list[str]:
    out = []
    for lab in frame.get("labels") or []:
        if "box2d" not in lab:
            continue  # lanes / drivable area polygons
        cat = lab["category"]
        if cat not in JSON_TO_ID:
            raise SystemExit(f"unknown box category {cat!r} in {frame['name']}")
        b = lab["box2d"]
        x1, y1, x2, y2 = max(0.0, b["x1"]), max(0.0, b["y1"]), min(float(W), b["x2"]), min(float(H), b["y2"])
        if x2 <= x1 or y2 <= y1:
            stats["dropped_degenerate"] += 1
            continue
        out.append(f"{JSON_TO_ID[cat]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        stats[NAMES[JSON_TO_ID[cat]]] += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(r"E:\Đồ án\data\packages\bdd100k_det_yolo_v2.zip"))
    ap.add_argument("--verify-against-v1", action="store_true", help="only compare v2 lines with canonical v1 labels, no zip")
    a = ap.parse_args(argv)
    if not a.verify_against_v1 and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    counts, inst, mism = {}, Counter(), Counter()
    part = a.out.with_name(a.out.name + ".partial")
    z = None if a.verify_against_v1 else zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
    for split in ("train", "val"):
        frames = {Path(f["name"]).stem: f for f in json.loads((SRC / "annotations" / f"bdd100k_labels_images_{split}.json").read_text(encoding="utf-8"))}
        stems = sorted(p.stem for p in (SRC / "yolo" / split / "labels").glob("*.txt"))
        for stem in stems:
            if stem not in frames:
                raise SystemExit(f"{split}/{stem}: no official annotation record")
            lines = yolo_lines(frames[stem], inst)
            if a.verify_against_v1:
                v1 = (SRC / "yolo" / split / "labels" / f"{stem}.txt").read_text(encoding="utf-8").split()
                v1 = Counter(" ".join(v1[i:i + 5]) for i in range(0, len(v1), 5))
                mine = Counter(l for l in lines if int(l.split()[0]) not in (0, 6, 7))
                if mine != v1:
                    mism[split] += 1
                continue
            assert z is not None
            img = SRC / "images" / "100k" / split / f"{stem}.jpg"
            z.write(img, f"{ROOT}/images/{split}/{img.name}")
            z.writestr(f"{ROOT}/labels/{split}/{stem}.txt", "".join(l + "\n" for l in lines))
        counts[split] = len(stems)
    if a.verify_against_v1 or z is None:
        print(json.dumps({"images": counts, "images_where_7_old_classes_differ_from_v1": dict(mism), "instances_v2": dict(inst)}, indent=1))
        return 0 if not mism else 1
    z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script: path is set to the extracted folder.\npath: __DATASET_ROOT__\n"
               "train: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
        "schema": "bdd100k-det-yolo-pack-v2", "created_utc": datetime.now(timezone.utc).isoformat(),
        "fixes": "v1 had no pedestrian/motorcycle/bicycle boxes (official 2018 JSON names person/motor/bike were not mapped)",
        "source": str(SRC / "annotations"), "label_source": "official bdd100k_labels_images_{train,val}.json box2d",
        "category_map": JSON_TO_ID, "split_provenance": "official BDD100K train/val (same image set as v1); test excluded",
        "counts": counts, "classes": NAMES, "instances": dict(inst), "builder_sha256": sha256(Path(__file__))}, indent=2, ensure_ascii=False))
    z.close()
    part.replace(a.out)
    info = {"zip": str(a.out), "bytes": a.out.stat().st_size, "sha256": sha256(a.out), "counts": counts, "instances": dict(inst)}
    a.out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
