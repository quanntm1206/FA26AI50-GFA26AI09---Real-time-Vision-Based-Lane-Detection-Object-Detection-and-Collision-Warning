"""Leak-free split by recording day. Frames that share one P2 calibration line belong to one day -> a day never straddles splits."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

SPLITS = ["train", "val", "test"]


def day_groups(frame_to_p2: dict) -> dict:
    """frame -> day name 'D1','D2',... (D1 = biggest group; ties broken by the P2 string, so it is deterministic)."""
    counts = {}
    for p2 in frame_to_p2.values():
        counts[p2] = counts.get(p2, 0) + 1
    order = sorted(counts, key=lambda p: (-counts[p], p))
    name = {p: f"D{i + 1}" for i, p in enumerate(order)}
    return {fr: name[p2] for fr, p2 in frame_to_p2.items()}


def assign_days(day_sizes: dict, targets=(0.70, 0.15, 0.15)) -> dict:
    """Try every assignment of days to (train,val,test); keep the one whose frame shares are closest to targets.
    Cost = sum |share - target|. Every split must get at least one day. Tie-break: lexicographic assignment."""
    days = sorted(day_sizes)
    total = sum(day_sizes.values())
    best = None
    for combo in itertools.product(range(3), repeat=len(days)):
        if len(set(combo)) < 3:
            continue
        n = [0, 0, 0]
        for d, s in zip(days, combo):
            n[s] += day_sizes[d]
        cost = sum(abs(n[i] / total - targets[i]) for i in range(3))
        key = (round(cost, 12), combo)
        if best is None or key < best:
            best = key
    return {d: SPLITS[s] for d, s in zip(days, best[1])}


def make_split(frame_to_p2: dict, train_frac: float, holdout_frac: float, seed: int, comp_of: dict = None) -> dict:
    """frame -> {'split','holdout','day'}. Holdout = about holdout_frac of the TRAIN frames (for early stopping).
    comp_of (frame -> near-duplicate cluster id): whole clusters go to holdout, so look-alike neighbour frames never
    sit on both sides. Without comp_of every frame is its own cluster (plain random frames)."""
    day_of = day_groups(frame_to_p2)
    sizes = {}
    for d in day_of.values():
        sizes[d] = sizes.get(d, 0) + 1
    rest = (1.0 - train_frac) / 2
    day_split = assign_days(sizes, (train_frac, rest, rest))
    out = {fr: dict(split=day_split[d], holdout=False, day=d) for fr, d in day_of.items()}
    train_frames = sorted(fr for fr, v in out.items() if v["split"] == "train")
    comp_of = comp_of or {fr: fr for fr in train_frames}
    clusters = {}
    for fr in train_frames:
        clusters.setdefault(comp_of[fr], []).append(fr)
    ids = sorted(clusters, key=str)
    target = round(holdout_frac * len(train_frames))
    n_hold = 0
    for k in np.random.RandomState(seed).permutation(len(ids)):      # seeded random order of clusters
        members = clusters[ids[k]]
        if n_hold + len(members) <= target:                          # never overshoot the target
            for fr in members:
                out[fr]["holdout"] = True
            n_hold += len(members)
    return out


def dup_components(hashes: np.ndarray, max_dist: int) -> np.ndarray:
    """Connected components of the graph 'Hamming distance <= max_dist' (union-find). Returns a cluster id per hash row."""
    parent = list(range(len(hashes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in hamming_pairs(hashes, max_dist):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(hashes))])


def load_split(path) -> dict:
    return json.loads(Path(path).read_text())["frames"]


# ---------- near-duplicate check (8x8 dHash) ----------
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(img_path) -> np.ndarray:
    """64-bit difference hash as 8 bytes: gray -> resize 9x8 -> bit = left pixel > right pixel."""
    g = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, :-1] > small[:, 1:]).flatten()
    return np.packbits(bits)


def hamming_pairs(hashes: np.ndarray, max_dist: int, chunk: int = 256) -> list:
    """All pairs (i<j, distance) with Hamming distance <= max_dist. hashes: (N,8) uint8. Chunked to bound memory."""
    pairs = []
    for s in range(0, len(hashes), chunk):
        x = hashes[s : s + chunk, None, :] ^ hashes[None, :, :]  # (c, N, 8)
        d = _POPCOUNT[x].sum(axis=2)  # (c, N)
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii, jj):
            if i + s < j:
                pairs.append((int(i + s), int(j), int(d[i, j])))
    return pairs
