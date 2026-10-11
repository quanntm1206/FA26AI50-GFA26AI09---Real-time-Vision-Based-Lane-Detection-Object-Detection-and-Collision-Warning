from __future__ import annotations

import math


def bin_label(lo: float, hi: float) -> str:
    return f">{lo:g}" if math.isinf(hi) else f"{lo:g}-{hi:g}"


def bin_of(value: float, bins) -> str:
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= value < hi:
            return bin_label(float(lo), float(hi))
    return "out_of_range"
