"""Charts of app_test_v1.json (and kitti_replay_v1.json when present), drawn from the JSON only.

  python scripts/phone/plot_app_test.py --summary docs/reports/app/app_test_v1.json [--kitti docs/reports/app/kitti_replay_v1.json] --out docs/reports/app
Writes app_test_fps.png (FPS minutes 5-20 per lane x detector config, one dot per valid run, bar = mean) and, with --kitti,
kitti_depth_ttc.png (AbsRel and TTC MAE per depth/TTC variant with CI95 error bars).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def fps_chart(summary: dict, out: Path) -> Path:
    # 1200 s runs only (group C is 600 s: protocol Q3, fps_5_20min undefined)
    cfgs = [c for c in summary["configs"].values() if c["range"] == "app" and c["ttc"] == "app" and c.get("group") != "C"]
    cfgs.sort(key=lambda c: (c["lane"], c["det"]))
    fig, ax = plt.subplots(figsize=(max(4, 1.6 * len(cfgs)), 3.2))
    for i, c in enumerate(cfgs):
        vals = [r["fps_5_20min"] for r in c["runs"] if r["valid"] and r["fps_5_20min"] is not None]
        if vals:
            ax.bar(i, sum(vals) / len(vals), color="#2a78d6", alpha=0.6)
            ax.scatter([i] * len(vals), vals, color="black", s=12, zorder=3)
    ax.set_xticks(range(len(cfgs)), [f"{c['lane']}\n{c['det']}" for c in cfgs], fontsize=7)
    ax.set_ylabel("FPS, minutes 5-20")
    ax.set_title("AdasTest on Galaxy A73: lane x detector (valid runs)", fontsize=9)
    fig.tight_layout()
    p = out / "app_test_fps.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def kitti_chart(kitti: dict, out: Path) -> Path:
    vs = kitti["variants"]
    keys = sorted(vs)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (metric, sub, label) in zip(axs, [("distance", "abs_rel", "AbsRel (near face)"), ("ttc", "mae_s", "TTC MAE (s)")]):
        for i, k in enumerate(keys):
            v = vs[k]["metrics"][metric][sub]
            if v is None:
                continue
            ci = (vs[k].get("boot") or {}).get("ci95")
            kind_ok = (metric == "distance" and vs[k]["kind"] in ("range", "base", "combo")) or \
                      (metric == "ttc" and vs[k]["kind"] in ("ttc", "base", "combo"))
            err = [[v - ci[0]], [ci[1] - v]] if ci and kind_ok else None
            ax.bar(i, v, color="#2a78d6" if vs[k]["kind"] != "base" else "#888888", alpha=0.7)
            if err:
                ax.errorbar(i, v, yerr=err, color="black", capsize=3)
        ax.set_xticks(range(len(keys)), [k.replace(",", "\n") for k in keys], fontsize=6)
        ax.set_ylabel(label)
    fig.suptitle("Depth / TTC variants, KITTI Tracking replay on the phone (16 sequences)", fontsize=9)
    fig.tight_layout()
    p = out / "kitti_depth_ttc.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--kitti", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print(fps_chart(json.loads(a.summary.read_text(encoding="utf-8")), a.out))
    if a.kitti and a.kitti.is_file():
        print(kitti_chart(json.loads(a.kitti.read_text(encoding="utf-8")), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
