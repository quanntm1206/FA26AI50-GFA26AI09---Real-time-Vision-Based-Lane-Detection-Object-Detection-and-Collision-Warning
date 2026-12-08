"""OX-S training / dev pairs.

  * synthetic zoom pairs (stage 1): one KITTI Object image, virtual zoom about the object (oxs.synthetic_crops);
  * real pairs: KITTI Tracking (dtt.ttcnet.data.tracking_pairs rows) and nuScenes keyframe pairs of the SAME instance in
    consecutive keyframes (~0.5 s), GT log tau = log(z_near_smooth_later / z_near_smooth_earlier) from the v12 GT run.
Rows of real pairs share the columns: img_e, img_l, ex1..ey2, lx1..ly2, logtau, k, src."""

import math

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import oxs


def read_rgb(path):
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def nusc_pairs(
    objects: pd.DataFrame,
    tracks: pd.DataFrame,
    root,
    split,
    min_box_px=20,
    max_dt=0.6,
    min_vis=3,
    max_trunc=0.3,
):
    """Consecutive-keyframe pairs of one split of the v12 nuScenes GT run (objects.csv + tracks.csv)."""
    o = objects[objects.split == split].merge(
        tracks[["ann_token", "z_near_smooth"]], on="ann_token", how="left"
    )
    o = o[o.kitti_cls.notna()]
    ok = (
        ((o.y2 - o.y1) >= min_box_px)
        & (o.visibility >= min_vis)
        & (o.trunc <= max_trunc)
        & (o.z_near >= 1)
        & o.z_near_smooth.gt(0)
    )
    o = o.assign(ok=ok.to_numpy()).sort_values(["instance_token", "timestamp"])
    rows = []
    for _, g in o.groupby("instance_token"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            e, l = g.iloc[i - 1], g.iloc[i]
            if (
                not (e.ok and l.ok)
                or (l.timestamp - e.timestamp) / 1e6 > max_dt
                or e.scene != l.scene
            ):
                continue
            rows.append(
                dict(
                    scene=l.scene,
                    cls=l.kitti_cls,
                    k=1,
                    dt=(l.timestamp - e.timestamp) / 1e6,
                    img_e=str(root / e.image),
                    img_l=str(root / l.image),
                    ex1=e.x1,
                    ey1=e.y1,
                    ex2=e.x2,
                    ey2=e.y2,
                    lx1=l.x1,
                    ly1=l.y1,
                    lx2=l.x2,
                    ly2=l.y2,
                    logtau=math.log(l.z_near_smooth / e.z_near_smooth),
                    src="nusc",
                )
            )
    return pd.DataFrame(rows)


def noisy_boxes(rows: pd.DataFrame, jitter, seed):
    """Fixed detector-like noise on GT boxes (dev scoring; same noise for every checkpoint and for box-ratio)."""
    r = rows.copy()
    rng = np.random.default_rng(seed)
    for p in ("e", "l"):
        w, h = r[f"{p}x2"] - r[f"{p}x1"], r[f"{p}y2"] - r[f"{p}y1"]
        for c, s in (("x1", w), ("y1", h), ("x2", w), ("y2", h)):
            r[f"{p}{c}"] = r[f"{p}{c}"] + rng.normal(0, jitter / 2, len(r)) * s
    return r


def box_ratio_logtau(rows: pd.DataFrame) -> np.ndarray:
    """Z_l / Z_e = h_e / h_l (the T0 cue of the same pair)."""
    return np.log((rows.ey2 - rows.ey1).to_numpy()) - np.log(
        (rows.ly2 - rows.ly1).to_numpy()
    )


class RealPairsS(Dataset):
    def __init__(self, rows: pd.DataFrame, ncfg, train=False, seed=0, p=oxs.DEFAULT):
        self.r, self.c, self.train, self.seed, self.p = (
            rows.reset_index(drop=True),
            ncfg,
            train,
            seed,
            p,
        )

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r, c = self.r.iloc[i], self.c
        be = np.array([r.ex1, r.ey1, r.ex2, r.ey2], float)
        bl = np.array([r.lx1, r.ly1, r.lx2, r.ly2], float)
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31))
        if self.train:
            for bx in (be, bl):
                wh = np.array([bx[2] - bx[0], bx[3] - bx[1]] * 2)
                bx += rng.normal(0, c["size_jitter"] / 2, 4) * wh
        a, b = oxs.pair_crops(
            read_rgb(r.img_e), read_rgb(r.img_l), be, bl, c["crop_pad"], self.p
        )
        if self.train:
            a, b = oxs.augment(a, b, rng)
        lt = float(r.logtau) if np.isfinite(r.logtau) else 0.0
        return oxs.to_tensor(a), oxs.to_tensor(b), torch.tensor(lt, dtype=torch.float32)


class SyntheticPairsS(Dataset):
    """items: list of (image_path, (x1, y1, x2, y2)); log tau ~ U(logtau_range)."""

    def __init__(self, items, ncfg, seed=0, epoch_size=None, p=oxs.DEFAULT):
        self.items, self.c, self.seed, self.n, self.p = (
            items,
            ncfg,
            seed,
            epoch_size or len(items),
            p,
        )

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        c = self.c
        rng = np.random.default_rng((self.seed, idx, torch.initial_seed() % 2**31))
        path, box = self.items[int(rng.integers(len(self.items)))]
        lt = rng.uniform(*c["logtau_range"])
        a, b = oxs.synthetic_crops(
            read_rgb(path),
            np.asarray(box, float),
            lt,
            c["crop_pad"],
            rng,
            c["center_jitter"],
            c["size_jitter"],
            self.p,
        )
        a, b = oxs.augment(a, b, rng)
        return oxs.to_tensor(a), oxs.to_tensor(b), torch.tensor(lt, dtype=torch.float32)
