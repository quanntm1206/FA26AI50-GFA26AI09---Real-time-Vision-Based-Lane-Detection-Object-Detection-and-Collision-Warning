"""Run TTC + collision warning on KITTI Tracking (all sequences).

  python scripts/04_run_ttc.py --boxes gt      # GT boxes, tracks = GT track ids
  python scripts/04_run_ttc.py --boxes yolo    # YOLO + ByteTrack boxes, matched to GT by IoU

Tracks are associated by GT id (gt mode) or by the tracker (yolo mode); in gt mode this isolates TTC
quality from tracking quality. Two methods: dist-diff (Z_hat = f_y*H/h, fit slope) and scale-change.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402
from dtt import ttc as T  # noqa: E402

COLS = [
    "seq",
    "frame",
    "track_id",
    "yolo_id",
    "cls",
    "x1",
    "y1",
    "x2",
    "y2",
    "h_px",
    "z_gt",
    "z_hat",
    "v_gt",
    "ttc_gt",
    "ttc_dd",
    "ttc_sc",
    "lvl_gt",
    "lvl_dd",
    "lvl_sc",
]


def load_priors(cfg, path):
    if not path:
        return cfg["prior_fixed_h"]
    d = json.loads(Path(path).read_text())
    return d.get("priors", d)


def predict_series(g, fy, priors, tcfg):
    """Add z_hat, ttc_dd, ttc_sc to one track's rows (sorted by frame). Needs columns cls, h_px, frame."""
    H = g["cls"].map(priors).to_numpy(float)
    g["z_hat"] = T.z_from_box(fy, H, g["h_px"])
    g["v_hat"], g["ttc_dd"] = T.ttc_from_depth(
        g["frame"].to_numpy(), g["z_hat"].to_numpy(), tcfg
    )
    _, g["ttc_sc"] = T.ttc_from_scale(
        g["frame"].to_numpy(), g["h_px"].to_numpy(), g["z_hat"].to_numpy(), tcfg
    )
    return g


def gt_table(cfg, seq, priors):
    """Per (track, frame) GT depth/TTC and GT-box predictions for one sequence."""
    tcfg = cfg["ttc"]
    fy = tio.read_fy(cfg, seq)
    lab = tio.read_labels(cfg, seq)
    lab = lab[lab["type"].isin(cfg["filter"]["classes"])].copy()
    lab["ok"] = tio.passes_filter(lab, cfg)
    parts = []
    for tid, g in lab.sort_values(["track_id", "frame"]).groupby("track_id"):
        g = g.copy()
        g["h_px"] = g["y2"] - g["y1"]
        g["cls"] = g["type"]
        g["z_gt"] = g["Z"]
        g["v_gt"], g["ttc_gt"] = T.ttc_from_depth(
            g["frame"].to_numpy(), g["z_gt"].to_numpy(), tcfg
        )
        parts.append(predict_series(g, fy, priors, tcfg))
    if not parts:
        return pd.DataFrame(columns=COLS)
    df = pd.concat(parts)
    df = df[
        df["ok"] & df["v_gt"].notna()
    ].copy()  # filter at frame t, full window available
    df["seq"] = seq
    df["yolo_id"] = -1
    return df


def yolo_table(cfg, seq, priors, gt, cache_dir):
    """YOLO tracks: TTC from each tracker track's own boxes; GT TTC via IoU match to a GT object."""
    tcfg = cfg["ttc"]
    fy = tio.read_fy(cfg, seq)
    yo = tio.yolo_tracks(cfg, seq, cache_dir)
    if yo.empty or gt.empty:
        return pd.DataFrame(columns=COLS)
    yo = yo.sort_values(["yolo_id", "frame"]).copy()
    yo["h_px"] = yo["y2"] - yo["y1"]
    yo = pd.concat(
        [predict_series(g.copy(), fy, priors, tcfg) for _, g in yo.groupby("yolo_id")]
    )
    yo = yo[yo["v_hat"].notna() & yo["frame"].isin(gt["frame"])]  # full window on the YOLO track
    # per-frame greedy one-to-one IoU matching (highest IoU first)
    gt_by_frame = {f: g for f, g in gt.groupby("frame")}
    out = []
    for f, y in yo.groupby("frame"):
        g = gt_by_frame[f]
        iou = tio.iou_matrix(
            y[["x1", "y1", "x2", "y2"]].to_numpy(),
            g[["x1", "y1", "x2", "y2"]].to_numpy(),
        )
        used_y, used_g = set(), set()
        for flat in np.argsort(-iou, axis=None):
            i, j = divmod(int(flat), iou.shape[1])
            if iou[i, j] < cfg["yolo"]["match_iou"]:
                break
            if i in used_y or j in used_g:
                continue
            used_y.add(i)
            used_g.add(j)
            yr, gr = y.iloc[i], g.iloc[j]
            out.append(
                {
                    "seq": seq,
                    "frame": f,
                    "track_id": int(gr["track_id"]),
                    "yolo_id": int(yr["yolo_id"]),
                    "cls": yr["cls"],
                    "x1": yr["x1"],
                    "y1": yr["y1"],
                    "x2": yr["x2"],
                    "y2": yr["y2"],
                    "h_px": yr["h_px"],
                    "z_gt": gr["z_gt"],
                    "z_hat": yr["z_hat"],
                    "v_gt": gr["v_gt"],
                    "ttc_gt": gr["ttc_gt"],
                    "ttc_dd": yr["ttc_dd"],
                    "ttc_sc": yr["ttc_sc"],
                }
            )
    return pd.DataFrame(out, columns=COLS)


# ------------------------------------------------------------------ figures
def make_figures(df, summ, cfg, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "legend.fontsize": 12,
        }
    )
    tcfg = cfg["ttc"]
    mx = tcfg["max_ttc_s"]

    # (1) GT vs predicted TTC
    d = df[(df["ttc_gt"] > 0) & (df["ttc_gt"] <= mx)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, col, name in zip(axs, ["ttc_dd", "ttc_sc"], ["dist-diff", "scale-change"]):
        e = d[d[col].notna()]
        ax.scatter(
            e["ttc_gt"],
            e[col].clip(upper=mx),
            s=6,
            alpha=0.3,
            label=f"frames (n={len(e)})",
        )
        ax.plot([0, mx], [0, mx], "r--", label="ideal (y = x)")
        ax.set(xlim=(0, mx), ylim=(0, mx), xlabel="GT TTC (s)", title=f"TTC: {name}")
        ax.legend(loc="upper left")
    axs[0].set_ylabel("Predicted TTC, clipped at 10 s (s)")
    fig.tight_layout()
    fig.savefig(out / "fig1_ttc_scatter.png", dpi=150)
    plt.close(fig)

    # (2) confusion matrices
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, key, name in zip(
        axs,
        ["confusion_dist_diff", "confusion_scale_change"],
        ["dist-diff", "scale-change"],
    ):
        m = np.array(summ[key]["matrix"])
        shade = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(shade, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    str(m[i, j]),
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white" if shade[i, j] > 0.5 else "black",
                )
        ax.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=T.LEVELS,
            yticklabels=T.LEVELS,
            xlabel="Predicted level",
            ylabel="GT level",
            title=f"Warning level: {name}",
        )
    fig.tight_layout()
    fig.savefig(out / "fig2_confusion.png", dpi=150)
    plt.close(fig)

    # (3) example track: most GT Warning/Critical frames, else most frames with a GT TTC
    alert = df[df["lvl_gt"] > 0].groupby(["seq", "track_id"]).size()
    key = (
        alert.idxmax() if len(alert) else d.groupby(["seq", "track_id"]).size().idxmax()
    )
    g = df[(df["seq"] == key[0]) & (df["track_id"] == key[1])].sort_values("frame")
    t = g["frame"] / tcfg["fps"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(t, g["z_gt"], "k-", label="GT Z")
    axs[0].plot(t, g["z_hat"], "C1--", label="Z_hat = f*H/h")
    axs[0].set(
        ylabel="Distance Z (m)",
        title=f"Example track: seq {key[0]}, id {key[1]} ({g['cls'].iloc[0]})",
    )
    axs[0].legend()
    axs[1].plot(t, g["ttc_gt"], "k-", label="GT TTC")
    axs[1].plot(t, g["ttc_dd"], "C1--", label="dist-diff")
    axs[1].plot(t, g["ttc_sc"], "C2:", label="scale-change")
    axs[1].axhline(tcfg["warn_s"], color="orange", lw=1, label="warn_s")
    axs[1].axhline(tcfg["critical_s"], color="red", lw=1, label="critical_s")
    axs[1].set(ylim=(0, mx), xlabel="Time (s)", ylabel="TTC (s)")
    axs[1].legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out / "fig3_example_track.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--boxes", choices=["gt", "yolo"], default="gt")
    ap.add_argument(
        "--priors",
        default=None,
        help="JSON with learned per-class heights (m); default = prior_fixed_h",
    )
    ap.add_argument("--config", default=str(tio.CONFIG_PATH))
    ap.add_argument(
        "--seqs", nargs="*", default=None, help="subset of sequences (default: all)"
    )
    args = ap.parse_args()

    cfg = tio.load_config(args.config)
    priors = load_priors(cfg, args.priors)
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = tio.outputs_dir(cfg) / f"{utc}_ttc_{args.boxes}"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = tio.outputs_dir(cfg) / "cache_yolo_tracks"

    parts = []
    for seq in args.seqs or tio.list_sequences(cfg):
        gt = gt_table(cfg, seq, priors)
        df = gt if args.boxes == "gt" else yolo_table(cfg, seq, priors, gt, cache_dir)
        df = df.copy()
        df["seq"] = seq
        df["lvl_gt"] = T.warning_level(df["ttc_gt"], cfg["ttc"])
        df["lvl_dd"] = T.warning_level(df["ttc_dd"], cfg["ttc"])
        df["lvl_sc"] = T.warning_level(df["ttc_sc"], cfg["ttc"])
        parts.append(df[COLS])
        print(
            f"seq {seq}: {len(df)} frames, {df['track_id'].nunique()} tracks",
            flush=True,
        )
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "ttc_frames.csv", index=False, float_format="%.4f")

    summ = T.summarize(df, cfg["ttc"])
    summ["per_sequence"] = {
        s: {
            "n_frames": int(len(g)),
            "n_tracks": int(g["track_id"].nunique()),
            "gt_warning_frames": int((g["lvl_gt"] == 1).sum()),
            "gt_critical_frames": int((g["lvl_gt"] == 2).sum()),
            "ttc_dist_diff": T.ttc_error_stats(g, "ttc_dd", cfg["ttc"]),
            "ttc_scale_change": T.ttc_error_stats(g, "ttc_sc", cfg["ttc"]),
        }
        for s, g in df.groupby("seq")
    }
    summ["_meta"] = {
        "argv": sys.argv,
        "config_sha256": tio.config_sha256(args.config),
        "utc": utc,
        "boxes": args.boxes,
        "priors": args.priors or "config prior_fixed_h",
        "association": "GT track ids"
        if args.boxes == "gt"
        else "YOLO ByteTrack ids, IoU-matched to GT",
        "n_frames": summ["n_frames"],
        "n_tracks": summ["n_tracks"],
        "n_sequences": int(df["seq"].nunique()),
    }
    (out / "ttc_metrics.json").write_text(json.dumps(summ, indent=2))
    make_figures(df, summ, cfg, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
