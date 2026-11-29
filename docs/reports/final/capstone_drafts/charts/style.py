"""Shared figure style for the thesis (SPEC.md section 6). Import with:  sys.path.insert(0, str(Path(__file__).parent)); import style

   style.setup(); fig, ax = style.figure(height_cm=8); ...; style.save(fig, "fig_example")   # writes charts/fig_example.png (<= 300 KB)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
WIDTH_CM = 16.0
MAX_BYTES = 300 * 1024

# one colour per system, the same in every figure
COLOR = {
    "OURS": "#1f3a93", "OURS_PC": "#5b7bd5", "NAIVE": "#9aa5b1",
    "OP": "#2e8b57", "FP": "#7bc47f",
    "LYNE": "#6c8ebf", "VCA": "#8fa8c8", "SDI": "#4a6fa5",
    "LYNE_A": "#d9822b", "VCA_A": "#f0a65a", "OADAS_A": "#b5651d",
    "LYNE_PHONE": "#6a5acd", "PHONE_OURS": "#1f3a93", "PHONE_NAIVE": "#9aa5b1",
    "V1": "#2a9d8f", "V2": "#e76f51",
    "PASS": "#2e8b57", "FAIL": "#c0392b", "NEUTRAL": "#7f8c8d", "GRID": "#d5d9de", "TEXT": "#222222",
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": COLOR["GRID"], "grid.linewidth": 0.5,
        "axes.edgecolor": "#555555", "text.color": COLOR["TEXT"], "axes.labelcolor": COLOR["TEXT"], "figure.facecolor": "white",
    })


def figure(height_cm: float = 8.0, width_cm: float = WIDTH_CM, **kw):
    setup()
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), constrained_layout=True, **kw)


def save(fig, name: str) -> Path:
    """Save charts/<name>.png at 300 dpi; lower the dpi stepwise until the file is <= 300 KB."""
    out = HERE / f"{name}.png"
    for dpi in (300, 250, 200, 170, 140, 120):
        fig.savefig(out, dpi=dpi, facecolor="white")
        if out.stat().st_size <= MAX_BYTES:
            break
    plt.close(fig)
    size = out.stat().st_size
    if size > MAX_BYTES:
        raise RuntimeError(f"{out} is {size} bytes (> 300 KB)")
    print(f"wrote {out.name} ({size // 1024} KB)")
    return out
