"""Concatenate per-sequence overlays (det/track/type + lane + distance/TTC/warning) into one mp4.

Usage: python scripts/make_video.py --config configs/video/kitti_demo.yaml
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.io import new_run_dir, write_json
from geodepth.viz.render_video import Mp4Writer, render_sequence, title_card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/video/kitti_demo.yaml")
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    trk = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_tracking.yaml")
    out_dir = new_run_dir(paths()["outputs"], "video")
    mp4 = out_dir / cfg["out_name"]
    writer = Mp4Writer(mp4, cfg["fps"], cfg["size_wh"])
    stats = {}
    for seq in cfg["sequences"]:
        runs = sorted(glob.glob(str(paths()["outputs"] / f"*_par_{seq}_{cfg['run_tag']}")))
        if not runs:
            raise FileNotFoundError(f"no runtime run for sequence {seq} with tag {cfg['run_tag']}")
        card = title_card(cfg["size_wh"], [f"KITTI Tracking {seq}", "YOLOv10s+ByteTrack+vehicle type | CLRNet lane | "
                                           "GeoDepth range (similar triangles + type prior) + TTC", Path(runs[-1]).name])
        for _ in range(int(cfg["fps"] * cfg["title_seconds"])):
            writer(card)
        stats[seq] = render_sequence(Path(trk["root"]) / "training" / "image_02" / seq, Path(runs[-1]), seq, writer)
        stats[seq]["run"] = Path(runs[-1]).name
    writer.close()
    cap = cv2.VideoCapture(str(mp4))
    stats["video_frames_read_back"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stats["frames_written"] = writer.n
    cap.release()
    write_json(out_dir / "video_stats.json", stats)
    print(mp4)
    print(stats)


if __name__ == "__main__":
    main()
