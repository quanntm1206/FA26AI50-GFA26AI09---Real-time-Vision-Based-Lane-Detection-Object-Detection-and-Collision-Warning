"""Similar-triangle range: Z = fy * H / h_px, with H from a class prior (G1) or a vehicle-type prior (A).

Type priors are *prediction-conditioned*: H statistics of the KITTI train objects that the classifier *predicts*
as each type. Classifier confusions (domain shift BDD -> KITTI) are therefore absorbed into the prior.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .base import register


def fit_priors(rows, key_fn, *, min_count: int = 20) -> dict[str, dict]:
    groups: dict[str, list[list[float]]] = defaultdict(list)
    for r in rows:
        k = key_fn(r)
        if k is not None:
            groups[k].append(r["hwl"])
    out = {}
    for k, dims in groups.items():
        if len(dims) < min_count:
            continue
        a = np.asarray(dims, float)
        out[k] = {"height_m": float(a[:, 0].mean()), "width_m": float(a[:, 1].mean()), "length_m": float(a[:, 2].mean()),
                  "sigma_m": float(a[:, 0].std(ddof=1)) if len(a) > 1 else 0.1, "n": int(len(a))}
    return out


def expected_height(probs: dict[str, float], priors: dict[str, dict], head: str) -> tuple[float, float]:
    """Mixture mean and std of the height given classifier probabilities (labels without a prior are dropped)."""
    items = [(p, priors[f"{head}:{lab}"]) for lab, p in probs.items() if f"{head}:{lab}" in priors and p > 0]
    w = sum(p for p, _ in items)
    if w <= 0:
        raise KeyError("no prior for any probable label")
    mu = sum(p * q["height_m"] for p, q in items) / w
    second = sum(p * (q["sigma_m"] ** 2 + q["height_m"] ** 2) for p, q in items) / w
    return mu, math.sqrt(max(second - mu * mu, 1e-12))


def z_sigma(fy: float, h_m: float, sd_m: float, box_h: float, bbox_sigma_px: float) -> tuple[float, float]:
    z = fy * h_m / box_h
    return z, z * math.sqrt((sd_m / h_m) ** 2 + (bbox_sigma_px / box_h) ** 2)


@register("g1_class_prior")
class ClassSizePrior:
    def __init__(self, bbox_sigma_px: float = 2.0, min_count: int = 20, train_field: str = "split_day") -> None:
        self.bbox_sigma_px, self.min_count, self.train_field = bbox_sigma_px, min_count, train_field
        self.priors: dict[str, dict] = {}

    def _train(self, rows):
        return [r for r in rows if r.get(self.train_field) == "train"]

    def fit(self, rows):
        self.priors = fit_priors(self._train(rows), lambda r: r["broad_class"], min_count=self.min_count)

    def predict(self, rows):
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            p = self.priors.get(r["broad_class"])
            if p and r["box_h"] > 0:
                z[i], s[i] = z_sigma(r["fy"], p["height_m"], p["sigma_m"], r["box_h"], self.bbox_sigma_px)
        return z, s

    def state(self):
        return {"priors": self.priors}


@register("a_type_prior")
class TypeAwareSizePrior(ClassSizePrior):
    def __init__(self, soft: bool = True, min_box_height_px: float = 48, bbox_sigma_px: float = 2.0,
                 min_count: int = 20, train_field: str = "split_day") -> None:
        super().__init__(bbox_sigma_px, min_count, train_field)
        self.soft, self.min_box_height_px = soft, min_box_height_px
        self.type_priors: dict[str, dict] = {}
        self.last_prior_keys: list[str] = []

    @staticmethod
    def _argmax_key(r):
        if not r.get("type_probs") or not r.get("head"):
            return None
        lab = max(r["type_probs"], key=r["type_probs"].get)
        return f"{r['head']}:{lab}"

    def fit(self, rows):
        super().fit(rows)
        self.type_priors = fit_priors(self._train(rows), self._argmax_key, min_count=self.min_count)

    def _height(self, r):
        probs, head = r.get("type_probs"), r.get("head")
        if probs and head and r["box_h"] >= self.min_box_height_px:
            if self.soft:
                try:
                    mu, sd = expected_height(probs, self.type_priors, head)
                    return mu, sd, f"vehicle_types.{head}:soft"
                except KeyError:
                    pass
            else:
                key = self._argmax_key(r)
                if key in self.type_priors:
                    q = self.type_priors[key]
                    return q["height_m"], q["sigma_m"], f"vehicle_types.{key}"
        q = self.priors.get(r["broad_class"])
        return (q["height_m"], q["sigma_m"], f"classes.{r['broad_class']}") if q else (None, None, "none")

    def predict(self, rows):
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        self.last_prior_keys = []
        for i, r in enumerate(rows):
            h, sd, key = self._height(r)
            self.last_prior_keys.append(key)
            if h and r["box_h"] > 0:
                z[i], s[i] = z_sigma(r["fy"], h, sd, r["box_h"], self.bbox_sigma_px)
        return z, s

    def state(self):
        return {"priors": self.priors, "type_priors": self.type_priors, "soft": self.soft}
