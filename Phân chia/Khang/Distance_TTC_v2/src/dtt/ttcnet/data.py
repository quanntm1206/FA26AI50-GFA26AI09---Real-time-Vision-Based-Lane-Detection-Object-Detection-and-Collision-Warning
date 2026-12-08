"""OX-M data: crop windows, synthetic zoom pairs (stage 1) and real KITTI Tracking pairs (stage 2).

Window convention (train = inference): size from the box of the LATER frame times (1 + pad), centre from each frame's own
box; both crops are resized to S x S. Target log tau = log(Z_later / Z_earlier) (negative = approaching)."""

import math

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..reference import z_nearest


def window(box, pad):
    x1, y1, x2, y2 = box
    return (
        0.5 * (x1 + x2),
        0.5 * (y1 + y2),
        (x2 - x1) * (1 + pad),
        (y2 - y1) * (1 + pad),
    )


def crop(img, cx, cy, w, h, S):
    """Bilinear crop of the window (centre cx, cy, size w x h) resized to S x S; border replicated."""
    sx, sy = w / S, h / S
    M = np.array(
        [[sx, 0, cx - w / 2 + 0.5 * sx - 0.5], [0, sy, cy - h / 2 + 0.5 * sy - 0.5]],
        np.float32,
    )
    return cv2.warpAffine(
        img,
        M,
        (S, S),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def pair_crops(img_e, img_l, box_e, box_l, pad, S):
    """Crops (earlier, later) for inference: window size from the later box, centres from each box."""
    _, _, w, h = window(box_l, pad)
    ce, cl = window(box_e, pad), window(box_l, pad)
    return crop(img_e, ce[0], ce[1], w, h, S), crop(img_l, cl[0], cl[1], w, h, S)


def to_tensor(rgb):
    return (
        torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    )


def read_rgb(path):
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _photometric(x, rng):
    x = x.astype(np.float32)
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (3, 3), rng.uniform(0.3, 1.0))
    x = x + rng.normal(0, 2.0, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


class SyntheticPairs(Dataset):
    """Stage 1: one real image, a zoom about the object = known motion in depth.
    items: list of (image_path, (x1, y1, x2, y2))."""

    def __init__(self, items, ncfg, seed=0, epoch_size=None):
        self.items, self.c = items, ncfg
        self.seed, self.n = seed, epoch_size or len(items)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        c = self.c
        rng = np.random.default_rng((self.seed, idx, torch.initial_seed() % 2**31))
        path, box = self.items[int(rng.integers(len(self.items)))]
        img = read_rgb(path)
        lt = rng.uniform(*c["logtau_range"])
        s = math.exp(-lt)  # later / earlier image size of the object
        cx, cy, w0, h0 = window(box, c["crop_pad"])
        wl, hl = (
            w0 * s * math.exp(rng.normal(0, c["size_jitter"])),
            h0 * s * math.exp(rng.normal(0, c["size_jitter"])),
        )
        j = c["center_jitter"]
        a = crop(
            img,
            cx + rng.normal(0, j) * wl,
            cy + rng.normal(0, j) * hl,
            wl,
            hl,
            c["crop"],
        )
        b = crop(
            img,
            cx + rng.normal(0, j) * wl / s,
            cy + rng.normal(0, j) * hl / s,
            wl / s,
            hl / s,
            c["crop"],
        )
        if rng.random() < 0.5:
            a, b = cv2.flip(a, 1), cv2.flip(b, 1)
        a, b = _photometric(a, rng), _photometric(b, rng)
        if rng.random() < 0.5:  # antisymmetry: swapping the frames negates log tau
            a, b, lt = b, a, -lt
        return to_tensor(a), to_tensor(b), torch.tensor(lt, dtype=torch.float32)


class RealPairs(Dataset):
    """Stage 2 / evaluation: rows with img_e, img_l, box_e (4), box_l (4), logtau (NaN allowed at inference)."""

    def __init__(self, rows: pd.DataFrame, ncfg, train=False, seed=0):
        self.r, self.c, self.train, self.seed = (
            rows.reset_index(drop=True),
            ncfg,
            train,
            seed,
        )

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r, c = self.r.iloc[i], self.c
        be = np.array([r.ex1, r.ey1, r.ex2, r.ey2], float)
        bl = np.array([r.lx1, r.ly1, r.lx2, r.ly2], float)
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31))
        if self.train:  # detector-like box noise
            for bx in (be, bl):
                wh = np.array([bx[2] - bx[0], bx[3] - bx[1]] * 2)
                bx += rng.normal(0, c["size_jitter"] / 2, 4) * wh
        a, b = pair_crops(
            read_rgb(r.img_e), read_rgb(r.img_l), be, bl, c["crop_pad"], c["crop"]
        )
        lt = float(r.logtau) if np.isfinite(r.logtau) else 0.0
        if self.train:
            if rng.random() < 0.5:
                a, b = cv2.flip(a, 1), cv2.flip(b, 1)
            a, b = _photometric(a, rng), _photometric(b, rng)
            if rng.random() < 0.5:
                a, b, lt = b, a, -lt
        return to_tensor(a), to_tensor(b), torch.tensor(lt, dtype=torch.float32)


def smooth_z(frames, z, half):
    """Local quadratic fit of z over +-half frames (needs >= 5 points), evaluated at each frame; NaN otherwise."""
    frames, z = np.asarray(frames, float), np.asarray(z, float)
    out = np.full(len(z), np.nan)
    for i, f in enumerate(frames):
        m = np.abs(frames - f) <= half
        if m.sum() >= 5:
            p = np.polyfit(frames[m] - f, z[m], 2)
            out[i] = p[-1]
    return out


def tracking_pairs(lab: pd.DataFrame, img_path, gaps, half, min_box_px, classes):
    """GT pairs of one sequence. lab: dtt.tracking_io.read_labels rows. img_path(frame) -> path.
    Returns DataFrame(seq-agnostic): frame (later), track_id, k, img_e, img_l, ex1.., lx1.., logtau, z_near, cls."""
    lab = lab[lab["type"].isin(classes)].copy()
    lab["z_near"] = z_nearest(lab.Z, lab.l, lab.w, lab.ry)
    rows = []
    for tid, g in lab.sort_values("frame").groupby("track_id"):
        g = g.reset_index(drop=True)
        zs = smooth_z(g.frame, g.z_near, half)
        ok = (
            ((g.y2 - g.y1) >= min_box_px)
            & (g.occluded <= 1)
            & (g.truncated <= 0.3)
            & (g.z_near >= 1)
            & np.isfinite(zs)
        )
        idx = {int(f): i for i, f in enumerate(g.frame)}
        for i, f in enumerate(g.frame):
            if not ok[i]:
                continue
            for k in gaps:
                j = idx.get(int(f) - k)
                if j is None or not ok[j]:
                    continue
                e, l_ = g.iloc[j], g.iloc[i]
                rows.append(
                    dict(
                        frame=int(f),
                        track_id=int(tid),
                        k=k,
                        cls=l_["type"],
                        z_near=float(zs[i]),
                        img_e=str(img_path(int(f) - k)),
                        img_l=str(img_path(int(f))),
                        ex1=e.x1,
                        ey1=e.y1,
                        ex2=e.x2,
                        ey2=e.y2,
                        lx1=l_.x1,
                        ly1=l_.y1,
                        lx2=l_.x2,
                        ly2=l_.y2,
                        logtau=math.log(zs[i] / zs[j]),
                    )
                )
    return pd.DataFrame(rows)
