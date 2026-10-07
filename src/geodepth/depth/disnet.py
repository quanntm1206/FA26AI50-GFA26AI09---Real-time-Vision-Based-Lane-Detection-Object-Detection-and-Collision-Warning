"""DisNet baseline (Haseeb et al., PPNIV@IROS 2018): MLP on inverse normalised box size + class dimensions."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .base import learnable_rows, register
from .size_prior import fit_priors

DEFAULT_DIMS = (1.5, 1.6, 4.0)


def disnet_features(row, class_dims: dict) -> np.ndarray:
    bh, bw = max(row["box_h"], 1.0), max(row["box_w"], 1.0)
    h, w, l = class_dims.get(row["broad_class"], DEFAULT_DIMS)
    diag_img, diag_box = math.hypot(row["img_w"], row["img_h"]), math.hypot(bw, bh)
    return np.array([row["img_h"] / bh, row["img_w"] / bw, diag_img / diag_box, h, w, l], float)


def mlp(n_in: int, hidden, n_out: int = 1, act=nn.SELU) -> nn.Sequential:
    layers, d = [], n_in
    for hdim in hidden:
        layers += [nn.Linear(d, hdim), act()]
        d = hdim
    return nn.Sequential(*layers, nn.Linear(d, n_out))


def standardise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = x.std(0)
    return x.mean(0), np.where(sd < 1e-6, 1.0, sd)


@register("disnet")
class DisNet:
    def __init__(self, hidden=(100, 100, 100), epochs: int = 300, lr: float = 1e-3, seed: int = 17, batch: int = 256,
                 patience: int = 30, rel_sigma: float = 0.1, train_field: str = "split_day") -> None:
        self.hidden, self.epochs, self.lr, self.seed = tuple(hidden), epochs, lr, seed
        self.batch, self.patience, self.rel_sigma, self.train_field = batch, patience, rel_sigma, train_field

    def _x(self, rows):
        return np.stack([disnet_features(r, self.dims) for r in rows])

    def fit(self, rows):
        torch.manual_seed(self.seed)
        tr = learnable_rows(rows, self.train_field, "train")
        ho = learnable_rows(rows, self.train_field, "holdout") or tr
        pri = fit_priors(tr, lambda r: r["broad_class"], min_count=1)
        self.dims = {k: (v["height_m"], v["width_m"], v["length_m"]) for k, v in pri.items()}
        x, xh = self._x(tr), self._x(ho)
        self.mu, self.sd = standardise(x)
        T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        xt, xv = T((x - self.mu) / self.sd), T((xh - self.mu) / self.sd)
        yt = T(np.log([r["gt_nearest_m"] for r in tr]))[:, None]
        yv = T(np.log([r["gt_nearest_m"] for r in ho]))[:, None]
        self.net = mlp(x.shape[1], self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, wait = math.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(xt), generator=g).split(self.batch):
                opt.zero_grad()
                nn.functional.mse_loss(self.net(xt[idx]), yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(self.net(xv), yv).item()
            if v < best - 1e-6:
                best, best_state, wait = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)

    def predict(self, rows):
        x = self._x(rows)
        with torch.no_grad():
            z = np.exp(self.net(torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)).numpy().ravel())
        return z, z * self.rel_sigma

    def state(self):
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "dims": self.dims, "seed": self.seed}
