"""Render an MP4 demo: boxes coloured by predicted warning level, text "Z=xx.x m TTC=x.x s".

python scripts/07_demo_video.py                       # latest *_ttc_gt run, sequence with most GT alerts
python scripts/07_demo_video.py --run outputs/<run> --seq 0019 --method sc
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402

COLORS_BGR = {
    0: (0, 200, 0),
    1: (0, 165, 255),
    2: (0, 0, 255),
}  # Safe green, Warning orange, Critical red


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "--run",
        default=None,
        help="output folder holding ttc_frames.csv (default: latest *_ttc_gt)",
    )
    ap.add_argument(
        "--seq",
        default=None,
        help="sequence id (default: most GT Warning/Critical frames)",
    )
    ap.add_argument(
        "--method",
        choices=["dd", "sc"],
        default="dd",
        help="dd = dist-diff, sc = scale-change",
    )
    ap.add_argument("--config", default=str(tio.CONFIG_PATH))
    args = ap.parse_args()

    cfg = tio.load_config(args.config)
    out_root = tio.outputs_dir(cfg)
    run = Path(args.run) if args.run else sorted(out_root.glob("*_ttc_gt"))[-1]
    df = pd.read_csv(run / "ttc_frames.csv", dtype={"seq": str})
    seq = args.seq or df[df["lvl_gt"] > 0].groupby("seq").size().idxmax()
    d = df[df["seq"] == seq]
    print(f"run={run.name} seq={seq} GT alert frames={int((d['lvl_gt'] > 0).sum())}")

    frames = sorted(
        p.stem for p in (tio.tracking_dir(cfg) / "image_02" / seq).glob("*.png")
    )
    first = cv2.imread(str(tio.image_path(cfg, seq, int(frames[0]))))
    h, w = first.shape[:2]
    out_path = out_root / f"demo_{run.name}_{seq}_{args.method}.mp4"
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), cfg["ttc"]["fps"], (w, h)
    )
    by_frame = {f: g for f, g in d.groupby("frame")}
    for f in frames:
        img = cv2.imread(str(tio.image_path(cfg, seq, int(f))))
        for _, r in by_frame.get(int(f), pd.DataFrame()).iterrows():
            ttc = r[f"ttc_{args.method}"]
            color = COLORS_BGR[int(r[f"lvl_{args.method}"])]
            p1, p2 = (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"]))
            cv2.rectangle(img, p1, p2, color, 2)
            label = (
                f"Z={r['z_hat']:.1f} m TTC="
                + ("--" if np.isnan(ttc) else f"{ttc:.1f}")
                + " s"
            )
            cv2.putText(
                img,
                label,
                (p1[0], max(p1[1] - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            img,
            f"seq {seq}  frame {int(f)}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        writer.write(img)
    writer.release()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
