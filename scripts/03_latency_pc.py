"""E3 (PC) — per-stage latency of the full pipeline, sequential vs parallel, on this machine's GPU.

  python scripts/03_latency_pc.py                                   # KITTI frames (seq 0000 onward)
  python scripts/03_latency_pc.py --video X.mp4 --camera prof.json  # A73 frames at 1280x720

Frames are decoded into memory first, so disk/video decode is not timed. warmup + n frames per mode
(config latency.*). e2e = lane || object (or lane + object) + range/TTC + corridor, in ms per frame.
"""

import argparse
import datetime
import time
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402


def collect_frames(cfg, args, need):
    from adas.sources import kitti_source, video_source

    if args.video:
        src = video_source(
            args.video,
            args.camera,
            cfg["ttc"]["fps"],
            cfg["lane"]["frame_size"],
            max_frames=need,
        )
        return src, [f for f in src["frames"]]
    from dtt import tracking_io as tio

    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    frames, first = [], None
    for seq in tio.list_sequences(dcfg):
        src = kitti_source(cfg, seq, need - len(frames))
        first = first or src
        img_dir = Path(cfg["paths"]["kitti_tracking"]) / "image_02" / seq
        frames += [
            (bgr, i * int(1e8), img_dir / f"{fid:06d}.png")
            for i, ((bgr, _), fid) in enumerate(zip(src["frames"], src["frame_ids"]), start=len(frames))
        ]
        if len(frames) >= need:
            break
    return first, frames


def stats(v):
    v = np.asarray(v)
    return {
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "mean": float(v.mean()),
        "n": int(len(v)),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--video")
    ap.add_argument("--camera")
    ap.add_argument("--with-decode", action="store_true", help="KITTI: time cv2.imread of every frame too (e2e_decode)")
    ap.add_argument("--no-lane", action="store_true", help="object branch only (distance/TTC module latency)")
    ap.add_argument("--fusion", action="store_true", help="range.fusion_gp on (FUc), KITTI camera height from the protocol")
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    if args.fusion:
        cfg["range"]["fusion_gp"]["enabled"] = True
    import cv2
    import torch

    from adas.detect import Detector
    from adas.lane import LaneModule, load_profile
    from adas.pipeline import Pipeline

    warm, n = cfg["latency"]["warmup"], cfg["latency"]["n_frames"]
    src, frames = collect_frames(cfg, args, warm + n)
    prof = load_profile(src["profile"], frames[0][0].shape[1])
    det = Detector(cfg)
    res = {}
    for mode in ("sequential", "parallel"):
        det.model.predictor = None
        pipe = Pipeline(
            cfg,
            det,
            None if args.no_lane else LaneModule(cfg, prof),
            prof.fx,
            prof.fy,
            prof.cx,
            parallel=mode == "parallel",
            cy=prof.cy,
        )
        ms = []
        for fr in frames:
            bgr, t = fr[0], fr[1]
            dec = 0.0
            if args.with_decode and len(fr) > 2:
                t0 = time.perf_counter()
                bgr = cv2.imread(str(fr[2]))
                dec = (time.perf_counter() - t0) * 1000.0
            m = dict(pipe.process(bgr, t)["ms"])
            m["decode"], m["e2e_decode"] = dec, dec + m["e2e"]
            ms.append(m)
        pipe.close()
        ms = ms[warm:]
        res[mode] = {k: stats([m[k] for m in ms]) for k in ms[0]}
        res[mode]["fps_from_mean_e2e"] = 1000.0 / res[mode]["e2e"]["mean"]
        print(
            mode,
            {
                k: round(v["p50"], 2)
                for k, v in res[mode].items()
                if isinstance(v, dict)
            },
            f"fps={res[mode]['fps_from_mean_e2e']:.1f}",
            flush=True,
        )
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_latency_pc"
    out.mkdir(parents=True)
    res["_meta"] = {
        "argv": sys.argv,
        "utc": utc,
        "config_sha256": config_sha256(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "with_decode": bool(args.with_decode),
        "fusion_fuc": bool(args.fusion),
        "lane": not args.no_lane,
        "frame_size": list(frames[0][0].shape[:2][::-1]),
        "warmup": warm,
        "n": n,
        "source": args.video or "KITTI Tracking from seq 0000",
        "detector": {
            "imgsz": cfg["detector"]["imgsz"],
            "half": cfg["detector"]["half"],
            "runtime": "ultralytics torch .pt + ByteTrack",
        },
        "lane_runtime": "onnxruntime " + __import__("onnxruntime").__version__,
    }
    (out / "latency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
