"""Seed/member ensemble: geometric mean of member ranges (= mean log-range), mean sigma. Any member NaN -> NaN."""
from __future__ import annotations

import numpy as np

from .base import build_method, register


@register("ensemble")
class Ensemble:
    def __init__(self, members: list[dict]) -> None:
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = [build_method(m) for m in members]

    def fit(self, rows):
        for m in self.members:
            m.fit(rows)

    def predict(self, rows):
        zs, ss = zip(*(m.predict(rows) for m in self.members))
        z = np.exp(np.mean(np.log(np.stack(zs)), axis=0))
        return z, np.mean(np.stack(ss), axis=0)

    def state(self):
        return {"members": [m.state() for m in self.members]}
