"""Render one runtime run (from scripts/run_parallel.py) to an overlay mp4 with the three modules.

Usage:
  python scripts/render_run.py --run outputs/<stamp>_par_0000_demo --images <KITTI>/training/image_02/0000
  python scripts/render_run.py --run outputs/<stamp>_par_clip_mycam --video clip.mp4 [--fps 30]
Writes <run>/overlay.mp4 and <run>/overlay_stats.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from geodepth.io import write_json
from geodepth.viz.render_video import Mp4Writer, iter_frames, render_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images")
    src.add_argument("--video")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()
    frames = iter_frames(images=Path(args.images)) if args.images else iter_frames(video=Path(args.video))
    first = next(frames)
    size = (first[1].shape[1], first[1].shape[0])
    writer = Mp4Writer(Path(args.run) / "overlay.mp4", args.fps, size)

    def chain():
        yield first
        yield from frames

    stats = render_run(chain(), Path(args.run), writer)
    writer.close()
    cap = cv2.VideoCapture(str(Path(args.run) / "overlay.mp4"))
    stats["frames_read_back"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    write_json(Path(args.run) / "overlay_stats.json", stats)
    print(Path(args.run) / "overlay.mp4", stats)


if __name__ == "__main__":
    main()
