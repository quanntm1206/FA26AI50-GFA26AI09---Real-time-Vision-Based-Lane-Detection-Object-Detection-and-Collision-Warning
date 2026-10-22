"""Review 2 (object) R4: near-duplicate check with a 64-bit dHash (9x8 grey, horizontal gradient).
(1) BDD100K det v2: every val image vs every train image; (2) A73/dashcam: human eval frames (597) vs silver training
frames (6064). Near-duplicate = Hamming distance <= 4 (identical-looking), reported also <= 8. Brute force on packed
uint64 with numpy popcount. Output: near_duplicates.json (counts + example pairs by file name only)."""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def dhash(p):
    im = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hashes(paths):
    out = []
    for i, p in enumerate(paths):
        try:
            out.append(dhash(p))
        except Exception:
            out.append(None)
        if i % 5000 == 0:
            print(" hashed", i, "/", len(paths), flush=True)
    return out


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def cross(qh, qn, th, tn, label):
    T = np.array([h for h in th if h is not None], dtype=np.uint64); tnames = [n for n, h in zip(tn, th) if h is not None]
    res = {"queries": len(qh), "targets": len(T), "le4": 0, "le8": 0, "examples": []}
    for h, n in zip(qh, qn):
        if h is None:
            continue
        d = popcount64(np.bitwise_xor(T, np.uint64(h)))
        m = int(d.min())
        res["le4"] += int(m <= 4); res["le8"] += int(m <= 8)
        if m <= 4 and len(res["examples"]) < 15:
            res["examples"].append([n, tnames[int(d.argmin())], m])
    print(label, {k: v for k, v in res.items() if k != "examples"}, flush=True)
    return res


def main():
    out = {"note": __doc__}
    bdd = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if bdd:
        tr = sorted((bdd / "images" / "train").glob("*.jpg")); va = sorted((bdd / "images" / "val").glob("*.jpg"))
        out["bdd_val_vs_train"] = cross(hashes(va), [p.name for p in va], hashes(tr), [p.name for p in tr], "BDD val->train")
    A = Path(r"/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
    if A.exists():
        ev = list(json.load(open(A / "d4/human_pack_v1/frames.json"))["frames"])
        sv = [r["frame_file"] for r in json.load(open("/mnt/d/FA26AI71_d4/silver_v3/frames.json"))]
        out["a73_eval_vs_silver"] = cross(hashes([A / f for f in ev]), ev, hashes([A / f for f in sv]), sv, "A73 eval->silver")
    (HERE / "near_duplicates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
