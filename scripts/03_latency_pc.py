"""E3 (PC) — per-stage latency of the full pipeline, sequential vs parallel, on this machine's GPU.

  python scripts/03_latency_pc.py                                   # KITTI frames (seq 0000 onward)
  python scripts/03_latency_pc.py --video X.mp4 --camera prof.json  # A73 frames at 1280x720

Frames are decoded into memory first, so disk/video decode is not timed. warmup + n frames per mode
(config latency.*). e2e = lane || object (or lane + object) + range/TTC + corridor, in ms per frame.
"""

import argparse
import datetime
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
        frames += [
            (bgr, i * int(1e8))
            for i, (bgr, _) in enumerate(src["frames"], start=len(frames))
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
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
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
            LaneModule(cfg, prof),
            prof.fx,
            prof.fy,
            prof.cx,
            parallel=mode == "parallel",
        )
        ms = [pipe.process(bgr, t)["ms"] for bgr, t in frames]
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
