"""Build miotcd_det_yolo_v1.zip (YOLO detection, the 11 NATIVE MIO-TCD classes) from the official
MIO-TCD-Localization.tar (https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar, 3,739,303,424 B).

Source layout (README.txt in the tar): train/<id>.jpg (110,000), test/<id>.jpg (27,743, NO public labels -> excluded),
gt_train.csv rows "<id>,<label>,<x1>,<y1>,<x2>,<y2>" in pixels (x1<x2, y1<y2).
Purpose: vehicle SUB-TYPE experiment (pickup_truck / work_van / single_unit_truck / articulated_truck vs car), which BDD100K
does not label. Domain differs from the ADAS camera: fixed traffic-surveillance cameras, mostly elevated views - report it.

Split: MIO-TCD has no labelled val set; we hold out every image whose numeric id % 10 == 0 as val (deterministic, ~10 %).
Degenerate boxes (zero width or height after clipping) are dropped and counted. Images are copied byte-for-byte.
`motorized_vehicle` = vehicles the annotators could not sub-type (README) - kept as its own class, never merged into car.
Suggested mapping to the BDD classes for cross-dataset evaluation (not applied to the labels): see BDD_EQUIVALENT.
License: CC BY-NC-SA 4.0 (README.txt).

Usage: python build_miotcd_det_yolo_v1.py --tar <MIO-TCD-Localization.tar> --out <pack.zip>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from build_bdd100k_insseg_from_semantic_v1 import sha256

ROOT = "miotcd_det_yolo"
PREFIX = "MIO-TCD-Localization/"
NAMES = ["articulated_truck", "bicycle", "bus", "car", "motorcycle", "motorized_vehicle", "non-motorized_vehicle",
         "pedestrian", "pickup_truck", "single_unit_truck", "work_van"]
BDD_EQUIVALENT = {"articulated_truck": "truck", "bicycle": "bicycle", "bus": "bus", "car": "car", "motorcycle": "motorcycle",
                  "motorized_vehicle": None, "non-motorized_vehicle": None, "pedestrian": "pedestrian",
                  "pickup_truck": "truck", "single_unit_truck": "truck", "work_van": "car"}


def split_of(image_id: str) -> str:
    return "val" if int(image_id) % 10 == 0 else "train"


def yolo_box(cls: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str | None:
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def build(tar_path: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    boxes: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    counts, inst, notes = Counter(), Counter(), Counter()
    part = out.with_name(out.name + ".partial")
    with tarfile.open(tar_path, "r:") as tf:
        gt = tf.extractfile(PREFIX + "gt_train.csv")
        if gt is None:
            raise SystemExit("gt_train.csv missing in tar")
        for row in csv.reader(io.TextIOWrapper(gt, encoding="utf-8")):
            if row[1] not in NAMES:
                raise SystemExit(f"unknown class {row[1]!r}")
            x1, y1, x2, y2 = (float(v) for v in row[2:6])
            boxes[row[0]].append((NAMES.index(row[1]), x1, y1, x2, y2))
        seen = set()
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for m in tf:  # sequential pass over the uncompressed tar
                if not (m.isfile() and m.name.startswith(PREFIX + "train/") and m.name.endswith(".jpg")):
                    continue
                image_id = Path(m.name).stem
                fh = tf.extractfile(m)
                if fh is None:
                    raise SystemExit(f"unreadable tar member {m.name}")
                data = fh.read()
                w, h = Image.open(io.BytesIO(data)).size
                lines = []
                for cls, x1, y1, x2, y2 in boxes.get(image_id, []):
                    line = yolo_box(cls, x1, y1, x2, y2, w, h)
                    if line is None:
                        notes["dropped_degenerate_boxes"] += 1
                        continue
                    lines.append(line)
                    inst[NAMES[cls]] += 1
                if not lines:
                    notes["images_without_objects"] += 1
                split = split_of(image_id)
                z.writestr(f"{ROOT}/images/{split}/{image_id}.jpg", data)
                z.writestr(f"{ROOT}/labels/{split}/{image_id}.txt", "".join(l + "\n" for l in lines))
                counts[split] += 1
                seen.add(image_id)
            missing = sorted(set(boxes) - seen)
            if missing:
                raise SystemExit(f"{len(missing)} labelled ids have no train image, e.g. {missing[:3]}")
            z.writestr(f"{ROOT}/data_template.yaml", "# Filled by setup script.\npath: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                       + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
            z.writestr(f"{ROOT}/PACK_MANIFEST.json", json.dumps({
                "schema": "miotcd-det-yolo-pack-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "label_source": "OFFICIAL MIO-TCD localization boxes (gt_train.csv)",
                "split": "val = official train images with int(id) % 10 == 0; official test has no public labels and is excluded",
                "domain_note": "fixed traffic-surveillance cameras (elevated views), not a vehicle-mounted camera",
                "classes": NAMES, "bdd_equivalent": BDD_EQUIVALENT,
                "counts": dict(counts), "instances": dict(inst), "notes": dict(notes),
                "sources": {"tar": {"name": tar_path.name, "bytes": tar_path.stat().st_size, "sha256": sha256(tar_path)},
                            "url": "https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar"},
                "builder_sha256": sha256(Path(__file__)), "license": "CC BY-NC-SA 4.0 (README.txt in the tar)",
                "citation": "Luo et al., MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization, IEEE TIP 2018, "
                            "doi:10.1109/TIP.2018.2848705"}, indent=2, ensure_ascii=False))
    part.replace(out)
    info = {"zip": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "counts": dict(counts),
            "instances": dict(inst), "notes": dict(notes)}
    out.with_suffix(".zip.sha256.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.tar, a.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
