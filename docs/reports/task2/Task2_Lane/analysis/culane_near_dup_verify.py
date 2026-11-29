"""Second stage of the CULane near-duplicate check: re-test every val/test image flagged by the coarse 64-bit dHash
(Hamming <= 3 to some train image) with a 256-bit dHash (17x16) against its nearest train candidates, and report the
distance distribution. Usage: python culane_near_dup_verify.py <CULane root> <out.json> [pairs_dir]"""
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(sys.argv[1])
LISTS = {"train": "list/train_gt.txt", "val": "list/val_gt.txt", "test": "list/test.txt"}


def files(name):
    return [ln.split()[0].lstrip("/") for ln in (ROOT / LISTS[name]).read_text().splitlines() if ln.strip()]


def h64(rel):
    img = cv2.imread(str(ROOT / rel), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    s = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return rel, int("".join("1" if b else "0" for b in (s[:, 1:] > s[:, :-1]).flatten()), 2)


def h256(rel):
    img = cv2.imread(str(ROOT / rel), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    s = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    return rel, int("".join("1" if b else "0" for b in (s[:, 1:] > s[:, :-1]).flatten()), 2)


def main():
    split = {k: files(k) for k in LISTS}
    with Pool(6) as pool:
        H = {k: dict(pool.imap_unordered(h64, v, chunksize=256)) for k, v in split.items()}
    bands = [defaultdict(list) for _ in range(4)]
    for r, h in H["train"].items():
        for b in range(4):
            bands[b][(h >> (16 * b)) & 0xFFFF].append(r)
    flagged = {}
    for k in ("val", "test"):
        for r, h in H[k].items():
            cands = set()
            for b in range(4):
                cands.update(bands[b].get((h >> (16 * b)) & 0xFFFF, []))
            near = [c for c in cands if bin(h ^ H["train"][c]).count("1") <= 3]
            if near:
                flagged[(k, r)] = near
    need = sorted({r for (_, r) in flagged} | {c for v in flagged.values() for c in v})
    with Pool(6) as pool:
        F = dict(pool.imap_unordered(h256, need, chunksize=64))
    res = {"stage1": "64-bit dHash Hamming <= 3", "stage2": "256-bit dHash (17x16, reduced/4); min distance to stage-1 train candidates",
           "splits": {}}
    pairs = []
    for k in ("val", "test"):
        dist = Counter()
        n = 0
        for (kk, r), near in flagged.items():
            if kk != k:
                continue
            n += 1
            d, c = min((bin(F[r] ^ F[c]).count("1"), c) for c in near)
            dist[d] += 1
            pairs.append({"split": k, "file": r, "train": c, "d256": d})
        res["splits"][k] = {"n_images": len(split[k]), "stage1_flagged": n,
                            "d256_le_5": sum(v for d, v in dist.items() if d <= 5),
                            "d256_le_10": sum(v for d, v in dist.items() if d <= 10),
                            "d256_le_20": sum(v for d, v in dist.items() if d <= 20),
                            "d256_hist": dict(sorted(dist.items()))}
    pairs.sort(key=lambda p: p["d256"])
    res["closest_pairs"] = pairs[:30]
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("stage1_flagged", "d256_le_5", "d256_le_10", "d256_le_20")}
                      for k, v in res["splits"].items()}, indent=1))
    if len(sys.argv) > 3:  # side-by-side thumbnails of the 6 closest pairs (for the reviewer, not for the report)
        out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(pairs[:6]):
            a = cv2.imread(str(ROOT / p["file"]), cv2.IMREAD_REDUCED_COLOR_4)
            b = cv2.imread(str(ROOT / p["train"]), cv2.IMREAD_REDUCED_COLOR_4)
            cv2.imwrite(str(out / f"pair{i}_d{p['d256']}.jpg"), cv2.hconcat([a, b]))


if __name__ == "__main__":
    main()
