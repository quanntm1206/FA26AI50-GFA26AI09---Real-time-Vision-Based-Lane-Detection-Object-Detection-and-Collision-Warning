"""Method B: geometry-anchored residual. A small MLP predicts r = log(Z_gt / Z_A) from observable box features
and the vehicle-type probabilities; Z_B = Z_A * exp(r_hat). Laplace NLL gives a per-object sigma.

Only quantities available at inference are used (no GT truncation/occlusion), so the model deploys unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .base import build_method, learnable_rows, register
from .disnet import standardise

CAR_LABELS = ["low", "minibus_van", "pickup", "tall"]
EDGE_PX = 2.0
N_FEATURES = 13


def residual_features(row, z_a: float, labels=CAR_LABELS, mode: str = "pixel", use_type_probs: bool = True) -> np.ndarray:
    """Observable features only. mode="pixel": raw pixel geometry (v1). mode="camera": viewing angles normalised by
    the intrinsics (h/fy, (y2-cy)/fy, ...), invariant to focal length and principal point across recording setups."""
    x1, y1, x2, y2 = row["bbox_xyxy"]
    w_img, h_img = row["img_w"], row["img_h"]
    edge = float(x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= w_img - EDGE_PX or y2 >= h_img - EDGE_PX)
    probs = row.get("type_probs") if row.get("head") == "car" and use_type_probs else None
    p = [float(probs.get(k, 0.0)) for k in labels] if probs else [0.0] * len(labels)
    aspect = row["box_w"] / max(row["box_h"], 1.0)
    if mode == "camera":
        fx, fy, cx, cy = row["fx"], row["fy"], row["cx"], row["cy"]
        ah, aw = row["box_h"] / fy, row["box_w"] / fx
        geo = [ah, aw, math.hypot(ah, aw), (y2 - cy) / fy, (y1 - cy) / fy, ((x1 + x2) / 2 - cx) / fx, aspect, edge]
    elif mode == "shape":
        ah, aw = row["box_h"] / row["fy"], row["box_w"] / row["fx"]
        geo = [math.log(ah), math.log(aw), math.log(math.hypot(ah, aw)), aspect, edge]
    elif mode == "pixel":
        geo = [row["box_h"], row["box_w"], aspect, y2 / h_img, ((x1 + x2) / 2) / w_img, edge, y1 / h_img]
    else:
        raise ValueError(f"unknown feature mode {mode!r}")
    return np.array([*geo, math.log(z_a), *p, 1.0 if probs else 0.0], float)


class LaplaceHead(nn.Module):
    def __init__(self, n_in: int, hidden) -> None:
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor([0.0, math.log(0.1)]))

    def forward(self, x):
        o = self.out(self.body(x))
        return o[:, 0], o[:, 1].clamp(min=math.log(0.005))


def laplace_nll(mu, log_b, target):
    return (torch.abs(target - mu) / torch.exp(log_b) + log_b).mean()


@register("b_residual")
class ResidualCorrector:
    def __init__(self, base: dict | None = None, hidden=(32, 32), epochs: int = 400, lr: float = 3e-3,
                 weight_decay: float = 1e-4, seed: int = 17, patience: int = 40, batch: int = 256,
                 train_field: str = "split_day", features: str = "pixel", use_type_probs: bool = True) -> None:
        self.features, self.use_type_probs = features, use_type_probs
        base = dict(base or {"method": "a_type_prior"})
        base.setdefault("train_field", train_field)
        self.base = build_method(base)
        self.hidden, self.epochs, self.lr, self.wd, self.seed = tuple(hidden), epochs, lr, weight_decay, seed
        self.patience, self.batch, self.train_field = patience, batch, train_field

    def _prep(self, rows):
        za, _ = self.base.predict(rows)
        ok = np.isfinite(za)
        x = (np.stack([residual_features(r, z, mode=self.features, use_type_probs=self.use_type_probs) for r, z, k in zip(rows, za, ok) if k])
             if ok.any() else np.zeros((0, N_FEATURES + {"camera": 1, "shape": -2}.get(self.features, 0))))
        return za, ok, x

    def _xy(self, rows):
        za, ok, x = self._prep(rows)
        gt = np.array([r["gt_nearest_m"] for r in rows])
        return x, np.log(gt[ok] / za[ok])

    def fit(self, rows):
        torch.manual_seed(self.seed)
        self.base.fit(rows)
        tr = learnable_rows(rows, self.train_field, "train")
        ho = learnable_rows(rows, self.train_field, "holdout") or tr
        x, y = self._xy(tr)
        xh, yh = self._xy(ho)
        self.mu, self.sd = standardise(x)
        T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        xt, yt, xv, yv = T((x - self.mu) / self.sd), T(y), T((xh - self.mu) / self.sd), T(yh)
        self.net = LaplaceHead(x.shape[1], self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, wait = math.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(xt), generator=g).split(self.batch):
                opt.zero_grad()
                laplace_nll(*self.net(xt[idx]), yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = laplace_nll(*self.net(xv), yv).item()
            if v < best - 1e-6:
                best, best_state, wait = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_holdout_nll = best

    def predict(self, rows):
        za, ok, x = self._prep(rows)
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        if ok.any():
            with torch.no_grad():
                m, lb = self.net(torch.tensor((x - self.mu) / self.sd, dtype=torch.float32))
            z[ok] = za[ok] * np.exp(m.numpy())
            s[ok] = z[ok] * math.sqrt(2) * np.exp(lb.numpy())
        return z, s

    def export(self) -> dict:
        """Everything needed to rebuild the corrector at inference (torch state as lists)."""
        return {"features": self.features, "use_type_probs": self.use_type_probs, "hidden": list(self.hidden), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "state_dict": {k: v.tolist() for k, v in self.net.state_dict().items()}, "base": self.base.state()}

    def state(self):
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "seed": self.seed, "features": self.features,
                "best_holdout_nll": self.best_holdout_nll, "base": self.base.state()}
