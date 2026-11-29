"""Near-duplicate check between CULane train / val / test (checklist 1.2, leakage question).

dHash (64-bit, 9x8 grayscale) of every image in the official lists; a test/val image is a near-duplicate of
train when the Hamming distance to some train image is <= THR. Exact search with a 4-band pigeonhole index
(distance <= 3 => at least one of the 4 16-bit bands is identical). Also checks overlap of the video folder
(driver_xx/*.MP4) between splits, which is how CULane is split.

Usage: python culane_near_dup.py <CULane root> <out.json>
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2

THR = 3
ROOT = Path(sys.argv[1])
LISTS = {"train": "list/train_gt.txt", "val": "list/val_gt.txt", "test": "list/test.txt"}


def read_list(name):
    out = []
    for line in (ROOT / LISTS[name]).read_text().splitlines():
        p = line.split()[0].lstrip("/")
        out.append(p)
    return out


def dhash(rel):
    img = cv2.imread(str(ROOT / rel), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return rel, None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return rel, int("".join("1" if b else "0" for b in bits), 2)


def video_of(rel):
    return "/".join(rel.split("/")[:2])


def main():
    splits = {k: read_list(k) for k in LISTS}
    hashes = {}
    with Pool(6) as pool:
        for k, files in splits.items():
            hashes[k] = dict(pool.imap_unordered(dhash, files, chunksize=256))
            print(k, len(files), "missing", sum(v is None for v in hashes[k].values()), flush=True)
    bands = [defaultdict(list) for _ in range(4)]
    train_items = [(r, h) for r, h in hashes["train"].items() if h is not None]
    for r, h in train_items:
        for b in range(4):
            bands[b][(h >> (16 * b)) & 0xFFFF].append(h)
    res = {"threshold_hamming": THR, "hash": "dHash 64-bit (9x8, IMREAD_REDUCED_GRAYSCALE_8)", "splits": {}}
    for k in ("val", "test"):
        n_dup, examples = 0, []
        for r, h in hashes[k].items():
            if h is None:
                continue
            cands = set()
            for b in range(4):
                cands.update(bands[b].get((h >> (16 * b)) & 0xFFFF, []))
            best = min((bin(h ^ c).count("1") for c in cands), default=64)
            if best <= THR:
                n_dup += 1
                if len(examples) < 10:
                    examples.append({"file": r, "hamming": best})
        vids_overlap = sorted(set(map(video_of, splits[k])) & set(map(video_of, splits["train"])))
        res["splits"][k] = {"n_images": len(splits[k]), "near_dup_of_train": n_dup,
                            "near_dup_rate": n_dup / max(1, len(splits[k])), "examples": examples,
                            "video_folders": len(set(map(video_of, splits[k]))),
                            "video_folders_shared_with_train": len(vids_overlap),
                            "shared_examples": vids_overlap[:10]}
    res["train_images"] = len(splits["train"])
    res["train_video_folders"] = len(set(map(video_of, splits["train"])))
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("n_images", "near_dup_of_train", "video_folders_shared_with_train")}
                      for k, v in res["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()

