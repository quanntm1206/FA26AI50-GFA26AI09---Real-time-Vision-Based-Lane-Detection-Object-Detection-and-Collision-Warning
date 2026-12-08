"""Failure analysis on val with YOLO boxes: error groups (V1 vs best of V2/V3), example figures, bias scatter.
Needs outputs/*_distance_val_yolo from scripts/03_run_distance.py. Usage: python scripts/06_failure_cases.py"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json

plt.rcParams.update(
    {"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 12}
)
GROUPS = [
    "class_mismatch",
    "image_edge",
    "occluded",
    "far",
    "other",
]  # priority order, exclusive
ERR_THRESHOLD = 0.2
FAR_M = 40.0


def categorise(d: pd.DataFrame) -> pd.Series:
    """First matching group in priority order class_mismatch > image_edge > occluded>0 > far (gt_z>40) > other."""
    g = np.select(
        [d.gt_class != d.yolo_class, d.at_image_edge, d.occluded > 0, d.gt_z > FAR_M],
        GROUPS[:4],
        default="other",
    )
    return pd.Series(g, index=d.index)


def group_table(d: pd.DataFrame, pred_col: str) -> dict:
    rel = (d[pred_col] - d.gt_z) / d.gt_z
    bad = d[rel.abs() > ERR_THRESHOLD]
    cats = categorise(bad)
    n = len(bad)
    return dict(
        n_objects=len(d),
        n_bad=n,
        bad_pct=100 * n / len(d),
        groups={
            g: dict(
                n=int((cats == g).sum()),
                pct_of_bad=100 * float((cats == g).sum()) / max(n, 1),
            )
            for g in GROUPS
        },
        bias_all=float(rel.mean()),
    )


def example_figure(run, cfg, d, pred_col, group, cats, img_dir, rng):
    idx = d.index[cats == group]
    if len(idx) == 0:
        return None
    pick = rng.choice(idx, size=min(4, len(idx)), replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        r = d.loc[i]
        img = cv2.cvtColor(
            cv2.imread(str(img_dir / f"{r.frame}.png")), cv2.COLOR_BGR2RGB
        )
        x1, y1, x2, y2 = r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2
        pad = max(40, 0.8 * max(x2 - x1, y2 - y1))
        cx0, cy0 = (
            int(max(0, min(x1, r.box_x1) - pad)),
            int(max(0, min(y1, r.box_y1) - pad)),
        )
        cx1, cy1 = (
            int(min(img.shape[1], max(x2, r.box_x2) + pad)),
            int(min(img.shape[0], max(y2, r.box_y2) + pad)),
        )
        ax.imshow(img[cy0:cy1, cx0:cx1])
        for (a, b, c, e), col, lab in [
            ((x1, y1, x2, y2), "lime", "GT"),
            ((r.box_x1, r.box_y1, r.box_x2, r.box_y2), "red", "YOLO"),
        ]:
            ax.add_patch(
                plt.Rectangle(
                    (a - cx0, b - cy0),
                    c - a,
                    e - b,
                    fill=False,
                    edgecolor=col,
                    linewidth=2,
                    label=lab,
                )
            )
        ax.set_title(
            f"frame {r.frame}\ngt z {r.gt_z:.1f} m, pred {r[pred_col]:.1f} m\n{r.gt_class} -> {r.yolo_class}",
            fontsize=12,
        )
    axes[0].legend(loc="lower left")
    fig.suptitle(
        f"Failure group '{group}' ({pred_col}, |rel. error| > {ERR_THRESHOLD:.0%}): GT box green, YOLO box red",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(run / f"fig_failures_{group}.png", dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    src = latest_run(cfg, "distance_val_yolo")
    res = json.loads((src / "distance.json").read_text())
    d = pd.read_csv(src / "per_object.csv", dtype={"frame": str})
    # V3 is only preferred when it is clearly better (> 0.001 AbsRel); otherwise keep the simpler V2
    best = "V3" if res["overall"]["V2"]["abs_rel"] - res["overall"]["V3"]["abs_rel"] > 0.001 else "V2"
    print(
        "best of V2/V3 on val yolo:",
        best,
        {m: round(res["overall"][m]["abs_rel"], 5) for m in ("V2", "V3")},
    )
    tables = {"V1": group_table(d, "pred_V1"), best: group_table(d, f"pred_{best}")}

    run = out_dir(cfg, "failure_cases")
    img_dir = path_of(cfg, "kitti_object") / "image_2"
    rng = np.random.RandomState(cfg["seed"])
    bad = d[((d[f"pred_{best}"] - d.gt_z) / d.gt_z).abs() > ERR_THRESHOLD]
    cats = categorise(bad)
    for g in GROUPS:
        example_figure(run, cfg, bad, f"pred_{best}", g, cats, img_dir, rng)

    # signed relative error vs distance, V1 vs best
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    edges = np.arange(0, 85, 10)
    for ax, m in zip(axes, ["V1", best]):
        rel = (d[f"pred_{m}"] - d.gt_z) / d.gt_z
        ax.scatter(d.gt_z, rel, s=6, alpha=0.3, color="#1f77b4", label="object")
        mid, med = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            s = rel[(d.gt_z >= a) & (d.gt_z < b)]
            if len(s) > 5:
                mid.append((a + b) / 2)
                med.append(s.median())
        ax.plot(mid, med, "o-", color="red", linewidth=2, label="median per 10 m bin")
        ax.axhline(0, color="black", linewidth=1)
        ax.axhline(
            rel.mean(),
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"mean bias {rel.mean():+.3f}",
        )
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Ground-truth distance z (m)")
        ax.set_title(f"{m}: signed relative error")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("(pred - gt) / gt")
    fig.tight_layout()
    fig.savefig(run / "fig_bias_scatter.png", dpi=150)
    plt.close(fig)

    write_json(
        run / "failure_groups.json",
        dict(
            source_run=str(src.name),
            best_of_V2_V3=best,
            err_threshold=ERR_THRESHOLD,
            far_m=FAR_M,
            group_priority=GROUPS,
            tables=tables,
        ),
        cfg,
        n_samples=len(d),
    )
    print("written to", run)
    for m, t in tables.items():
        print(
            m,
            f"bad {t['n_bad']}/{t['n_objects']} = {t['bad_pct']:.1f}%  bias {t['bias_all']:+.3f}",
            {g: f"{v['n']} ({v['pct_of_bad']:.0f}%)" for g, v in t["groups"].items()},
        )


if __name__ == "__main__":
    main()
