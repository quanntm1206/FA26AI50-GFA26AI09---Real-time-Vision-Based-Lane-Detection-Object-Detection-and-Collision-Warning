"""Report figures (static PNG, light surface) from recorded runs. Palette: dataviz reference categorical slots 1-4,
validated (CVD + normal-vision PASS; contrast WARN -> every chart is direct-labelled and backed by a table).

Usage: python scripts/make_figures.py --eval-key eval_p_day_final_rt48_test
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from geodepth.config import PROJECT_ROOT  # noqa: E402
from geodepth.data.table import load_table  # noqa: E402
from geodepth.io import read_jsonl, run_path  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3dc"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed order, never cycled
# colour follows the entity in every figure
COLOR = {"G1 class prior": SERIES[0], "A type prior": SERIES[1], "DisNet (ens)": SERIES[2], "Ours: B shape (ens)": SERIES[3]}
LABEL_GAP = 0.007
OUT = PROJECT_ROOT / "reports" / "figures"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_bins(res: dict, methods: list[tuple[str, str]], name: str) -> None:
    bins = list(next(iter(res["methods"].values()))["bins"])
    fig, ax = plt.subplots(figsize=(7.2, 3.8), facecolor=SURFACE)
    _style(ax)
    x = np.arange(len(bins))
    ends = []
    for k, (key, label) in enumerate(methods):
        y = [res["methods"][key]["bins"][b]["abs_rel"] for b in bins]
        ax.plot(
            x,
            y,
            color=COLOR[label],
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=label,
        )
        ends.append([y[-1], label])
    ends.sort()
    for i in range(1, len(ends)):  # de-collide end labels (min gap in data units)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + LABEL_GAP)
    for yv, label in ends:
        ax.annotate(label, (x[-1], yv), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"{b} m" for b in bins])
    ax.set_ylabel("AbsRel (lower is better)", color=MUTED, fontsize=9)
    ax.set_ylim(0, max(max(e[0] for e in ends), ax.get_ylim()[1]) + LABEL_GAP)
    ax.set_xlim(-0.3, len(bins) - 0.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, labelcolor=INK)
    ax.set_title(
        f"AbsRel by ground-truth distance - KITTI P-day test (n = {res['common_n']})",
        color=INK,
        fontsize=11,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig_height_spread(name: str) -> dict:
    """Why it works: spread of the true 3D height inside each prior bucket (train split)."""
    rows = [
        r
        for r in load_table("type_probs_min24_run")
        if r["split_day"] == "train" and r["kitti_class"] in ("Car", "Van")
    ]
    h_all = np.array([r["hwl"][0] for r in rows])
    buckets = {"car class (G1)": h_all}
    for lab in ("low", "tall", "minibus_van", "pickup"):
        hs = [r["hwl"][0] for r in rows if r.get("type_probs") and max(r["type_probs"], key=r["type_probs"].get) == lab]
        if len(hs) >= 20:
            buckets[f"pred. {lab}"] = np.array(hs)
    labels = list(buckets)
    sds = [float(np.std(v, ddof=1)) for v in buckets.values()]
    ns = [len(v) for v in buckets.values()]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), facecolor=SURFACE)
    _style(ax)
    bars = ax.bar(labels, sds, color=SERIES[0], width=0.55, edgecolor=SURFACE, linewidth=2)
    for b, sd, n in zip(bars, sds, ns):
        ax.annotate(
            f"{sd:.3f} m (n={n})",
            (b.get_x() + b.get_width() / 2, sd),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_ylabel("std of true height (m)", color=MUTED, fontsize=9)
    ax.set_title("Height spread inside each prior bucket (KITTI train, Car+Van)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return dict(zip(labels, zip(sds, ns)))


def fig_scatter(eval_key: str, methods: list[tuple[str, str]], name: str) -> None:
    preds = read_jsonl(run_path(eval_key) / "predictions.jsonl")
    gt_by = {r["object_id"]: r["gt_nearest_m"] for r in load_table()}
    gt = np.array([gt_by[p["object_id"]] for p in preds])
    fig, axes = plt.subplots(1, len(methods), figsize=(7.2, 3.6), facecolor=SURFACE, sharey=True)
    for k, (ax, (key, label)) in enumerate(zip(axes, methods)):
        _style(ax)
        z = np.array([p[f"z_{key}"] for p in preds])
        ax.plot([0, 90], [0, 90], color=MUTED, linewidth=1)
        ax.scatter(gt, z, s=8, color=COLOR[label], alpha=0.55, linewidths=0)
        ax.set_title(label, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("ground truth (m)", color=MUTED, fontsize=9)
        ax.set_xlim(0, 90)
        ax.set_ylim(0, 90)
    axes[0].set_ylabel("predicted (m)", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-key", default="eval_p_day_final_rt48_test")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((run_path(args.eval_key) / "results.json").read_text(encoding="utf-8"))
    keys = list(res["methods"])
    pick = lambda pref: next(k for k in keys if k.startswith(pref))  # noqa: E731
    methods = [
        (pick("g1_"), "G1 class prior"),
        (pick("a_type"), "A type prior"),
        ("disnet_ens", "DisNet (ens)"),
        (pick("b_shape"), "Ours: B shape (ens)"),
    ]
    fig_bins(res, methods, f"absrel_by_bin_{args.eval_key}.png")
    fig_scatter(
        args.eval_key,
        [("disnet_ens", "DisNet (ens)"), (pick("b_shape"), "Ours: B shape (ens)")],
        f"scatter_{args.eval_key}.png",
    )
    spread = fig_height_spread("height_spread_by_type.png")
    print(json.dumps(spread, indent=1))


if __name__ == "__main__":
    main()
