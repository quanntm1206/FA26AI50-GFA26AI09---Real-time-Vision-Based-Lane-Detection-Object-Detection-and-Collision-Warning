"""Near-duplicate check between the locked BDD lane test split and calibration+train (same method as culane_near_dup).

Split = order of entries in bdd100k_labels_images_train.json (1-based): calibration 1-1500, train 1501-60000,
test 60001-69863. Stage 1: 64-bit dHash, flag test images with Hamming <= 3 to any calibration/train image.
Stage 2: 256-bit dHash (17x16) on flagged pairs, report distances. Writes bdd_near_dup.json. Read-only on data.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "E:/FA26AI71_Quan/artifacts/lane/intrusion_next/dv_bdd_marking_20261003")
from bdd_stream import iter_images  # noqa: E402

LAB = "E:/Đồ án/data/canonical/BDD100K/annotations/bdd100k_labels_images_train.json"
IMG = Path("E:/Đồ án/data/canonical/BDD100K/images/100k/train")
OUT = Path(__file__).with_suffix(".json")


def dhash(p, w, h):
    im = Image.open(p)
    im.draft("L", (w * 8, h * 8))
    a = np.asarray(im.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


names = [im["name"] for im in iter_images(LAB)]
assert len(names) == 69863, len(names)
h64 = np.zeros((len(names), 8), np.uint8)
for i, n in enumerate(names):
    h64[i] = dhash(IMG / n, 9, 8)
    if i % 5000 == 0:
        print("hash", i, flush=True)
ref, test = h64[:60000].view(np.uint64).ravel(), h64[60000:].view(np.uint64).ravel()
flag = []
for j, t in enumerate(test):
    d = np.bitwise_count(ref ^ t)
    k = int(d.argmin())
    if d[k] <= 3:
        flag.append((60000 + j, k, int(d[k])))
print("stage1 flagged", len(flag), flush=True)
pairs = []
for ti, ri, d1 in flag:
    a, b = dhash(IMG / names[ti], 17, 16), dhash(IMG / names[ri], 17, 16)
    pairs.append({"test": names[ti], "test_index": ti + 1, "ref": names[ri], "ref_index": ri + 1,
                  "split_ref": "calibration" if ri < 1500 else "train", "d64": d1,
                  "d256": int(np.unpackbits(a ^ b).sum())})
d256 = [p["d256"] for p in pairs]
res = {"n_test": len(test), "n_ref": len(ref), "stage1_threshold": 3, "stage1_flagged": len(flag),
       "stage2_le_5": sum(d <= 5 for d in d256), "stage2_le_20": sum(d <= 20 for d in d256),
       "stage2_min": min(d256) if d256 else None, "pairs": sorted(pairs, key=lambda p: p["d256"])}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
print({k: v for k, v in res.items() if k != "pairs"})
