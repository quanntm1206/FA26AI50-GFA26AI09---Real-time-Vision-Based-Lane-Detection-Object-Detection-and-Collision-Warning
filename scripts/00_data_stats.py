"""Dataset statistics: source table numbers, cleaning funnel, per-split class / distance-bin counts, imbalance, figures.
Needs the split from scripts/01_make_split.py. Usage: python scripts/00_data_stats.py"""

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.kitti_io import apply_filter, filter_steps, load_all_objects
from dtt.metrics import bin_labels, bin_names
from dtt.split import load_split

plt.rcParams.update(
    {"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 12}
)
SPLITS = ["train", "val", "test"]


def folder_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 1)


def main():
    cfg = load_config()
    base = path_of(cfg, "kitti_object")
    edges = cfg["distance_bins_m"]
    bins = bin_names(edges)
    split = load_split(latest_run(cfg, "split") / "split.json")
    df = load_all_objects(cfg)
    df["split"] = df.frame.map(lambda f: split[f]["split"])
    n_frames = df.frame.nunique()

    # 1. source table
    source = dict(
        frames=n_frames,
        objects_per_type=df.type.value_counts().to_dict(),
        disk_mb={d: folder_mb(base / d) for d in ["image_2", "label_2", "calib"]},
        image_resolutions={
            f"{w}x{h}": int(n)
            for (w, h), n in Counter(
                zip(*[df.drop_duplicates("frame")[c] for c in ("img_w", "img_h")])
            ).items()
        },
    )

    # 2. funnel
    steps = filter_steps(df, cfg)
    funnel = [dict(stage=name, objects=int(m.sum())) for name, m in steps]

    # 3. per-split tables on the kept objects
    kept = apply_filter(df, cfg)
    kept["bin"] = bin_labels(kept.Z.to_numpy(), edges)
    classes = cfg["filter"]["classes"]
    per_split_class = {
        s: {c: int(((kept.split == s) & (kept.type == c)).sum()) for c in classes}
        for s in SPLITS
    }
    per_split_bin = {
        s: {b: int(((kept.split == s) & (kept.bin == b)).sum()) for b in bins}
        for s in SPLITS
    }
    frames_per_split = {
        s: int(sum(1 for v in split.values() if v["split"] == s)) for s in SPLITS
    }
    tr = {c: n for c, n in per_split_class["train"].items() if n > 0}
    imbalance = dict(
        train_class_counts=tr,
        largest=max(tr, key=tr.get),
        smallest=min(tr, key=tr.get),
        ratio=max(tr.values()) / min(tr.values()),
    )

    run = out_dir(cfg, "data_stats")
    write_json(
        run / "data_stats.json",
        dict(
            source=source,
            funnel=funnel,
            frames_per_split=frames_per_split,
            kept_objects_per_split_class=per_split_class,
            kept_objects_per_split_distance_bin=per_split_bin,
            imbalance_train=imbalance,
        ),
        cfg,
        n_samples=len(df),
    )

    # figures ------------------------------------------------------------------
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    # (a) class distribution per split
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(classes))
    for k, s in enumerate(SPLITS):
        ax.bar(
            x + (k - 1) * 0.27,
            [per_split_class[s][c] for c in classes],
            0.27,
            label=s,
            color=colors[s],
        )
    ax.set_yscale("log")
    ax.set_xticks(x, classes)
    ax.set_xlabel("KITTI class")
    ax.set_ylabel("Kept objects (count, log scale)")
    ax.set_title("Kept objects per class and split")
    ax.legend(title="split")
    fig.tight_layout()
    fig.savefig(run / "fig_class_per_split.png", dpi=150)
    plt.close(fig)
    # (b) distance histogram per split (density, because split sizes differ a lot)
    fig, ax = plt.subplots(figsize=(10, 5))
    for s in SPLITS:
        ax.hist(
            kept.Z[kept.split == s],
            bins=np.arange(0, 85, 5),
            density=True,
            histtype="step",
            linewidth=2,
            label=f"{s} (n={int((kept.split == s).sum())})",
            color=colors[s],
        )
    ax.set_xlabel("Ground-truth distance z (m)")
    ax.set_ylabel("Share of kept objects per metre")
    ax.set_title("Distance distribution per split")
    ax.legend(title="split")
    fig.tight_layout()
    fig.savefig(run / "fig_distance_per_split.png", dpi=150)
    plt.close(fig)
    # (c) funnel
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [f["stage"] for f in funnel]
    vals = [f["objects"] for f in funnel]
    ax.barh(range(len(vals)), vals, color="#1f77b4", label="objects remaining")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v}", va="center")
    ax.set_yticks(range(len(vals)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("Objects remaining (count)")
    ax.set_ylabel("Cleaning stage")
    ax.set_title("Cleaning funnel (KITTI Object, 7481 frames)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(run / "fig_cleaning_funnel.png", dpi=150)
    plt.close(fig)

    print("written to", run)
    print("source", source)
    print("funnel", funnel)
    print("frames_per_split", frames_per_split)
    print("class", per_split_class)
    print("bin", per_split_bin)
    print("imbalance", imbalance)


if __name__ == "__main__":
    main()
