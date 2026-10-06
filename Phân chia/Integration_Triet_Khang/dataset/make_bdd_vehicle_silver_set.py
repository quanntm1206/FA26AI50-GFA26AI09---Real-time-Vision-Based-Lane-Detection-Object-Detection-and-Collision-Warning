"""Sample BDD100K val car/truck crops for the vehicle-type SILVER evaluation set (labels assigned by an AI annotator, see
dataset/VEHICLE_TYPE.md) and render numbered contact sheets for labelling.

Stratified, seeded (17): per detector class, half day / quarter night / quarter dawn-dusk (BDD `timeofday`), box height
48-80 / 80-150 / >=150 px in equal shares; only boxes that are NOT occluded and NOT truncated (BDD attributes).
Crop recipe = the classifier packs (8 % margin, longer side <= 320 px). Writes:
  <out>/crops/<id>.jpg, <out>/sheets/<cls>_<nn>.jpg (20 numbered crops each), <out>/index.json (id -> image, box, strata)

Usage: python make_bdd_vehicle_silver_set.py --bdd <canonical/BDD100K> --out <dir> [--n-car 320 --n-truck 120]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def height_bin(h: float) -> str:
    return "48-80" if h < 80 else "80-150" if h < 150 else ">=150"


def crop(img: np.ndarray, b: dict) -> np.ndarray:
    x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
    mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.08
    h, w = img.shape[:2]
    c = img[int(max(0, y1 - my)):int(min(h, y2 + my)), int(max(0, x1 - mx)):int(min(w, x2 + mx))]
    s = 320 / max(c.shape[:2])
    return cv2.resize(c, (round(c.shape[1] * s), round(c.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else c


def sample(cands: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Quota per (time-of-day, height bin): time shares .5/.25/.25, height bins equal; leftovers filled at random."""
    groups = defaultdict(list)
    for c in cands:
        groups[(c["tod"], c["hbin"])].append(c)
    for g in groups.values():
        rng.shuffle(g)
    out = []
    for tod, share in (("daytime", .5), ("night", .25), ("dawn/dusk", .25)):
        for hb in ("48-80", "80-150", ">=150"):
            out += groups[(tod, hb)][:round(n * share / 3)]
    rest = [c for c in cands if c not in out]
    rng.shuffle(rest)
    return (out + rest)[:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bdd", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-car", type=int, default=320)
    ap.add_argument("--n-truck", type=int, default=120)
    a = ap.parse_args(argv)
    if (a.out / "index.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    rng = random.Random(17)
    frames = json.loads((a.bdd / "annotations" / "bdd100k_labels_images_val.json").read_text(encoding="utf-8"))
    cands = defaultdict(list)
    for fr in frames:
        tod = fr.get("attributes", {}).get("timeofday", "undefined")
        for k, lab in enumerate(fr.get("labels") or []):
            if lab.get("category") in ("car", "truck") and "box2d" in lab:
                at, b = lab.get("attributes", {}), lab["box2d"]
                h = b["y2"] - b["y1"]
                if not at.get("occluded") and not at.get("truncated") and h >= 48:
                    cands[lab["category"]].append({"image": fr["name"], "label_index": k, "box": b, "tod": tod, "hbin": height_bin(h)})
    (a.out / "crops").mkdir(parents=True)
    (a.out / "sheets").mkdir()
    index = {}
    for cls, n in (("car", a.n_car), ("truck", a.n_truck)):
        chosen = sample(cands[cls], n, rng)
        tiles = []
        for i, c in enumerate(chosen):
            cid = f"{cls}_{i:03d}"
            img = cv2.imdecode(np.fromfile(str(a.bdd / "images" / "100k" / "val" / c["image"]), np.uint8), cv2.IMREAD_COLOR)
            cr = crop(img, c["box"])
            ok, buf = cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (a.out / "crops" / f"{cid}.jpg").write_bytes(buf.tobytes())
            index[cid] = {"detector_class": cls, **c}
            t = cv2.resize(cr, (240, 180))
            cv2.rectangle(t, (0, 0), (52, 20), (0, 0, 0), -1)
            cv2.putText(t, f"{i:03d}", (3, 15), 0, 0.55, (0, 255, 255), 1)
            tiles.append(t)
        for s in range(0, len(tiles), 20):
            part = tiles[s:s + 20] + [np.zeros((180, 240, 3), np.uint8)] * (20 - len(tiles[s:s + 20]))
            sheet = np.vstack([np.hstack(part[r * 5:(r + 1) * 5]) for r in range(4)])
            ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (a.out / "sheets" / f"{cls}_{s // 20:02d}.jpg").write_bytes(buf.tobytes())
    (a.out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(json.dumps({k: sum(1 for v in index.values() if v["detector_class"] == k) for k in ("car", "truck")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
