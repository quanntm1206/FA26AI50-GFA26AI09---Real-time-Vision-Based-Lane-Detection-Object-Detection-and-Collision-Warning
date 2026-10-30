"""Latency of the pipeline parts: YOLO (GPU and CPU), distance V2/V3 and TTC (CPU, numpy), plus model size and hardware.
Usage: python scripts/05_latency.py"""

import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.geometry import fuse, ground_plane_z, z_from_height
from dtt.split import load_split
from dtt.ttc import ttc_from_depth, ttc_from_scale

N_WARMUP, N_GPU, N_CPU, N_CPU_WARMUP = (
    20,
    200,
    30,
    3,
)  # images (config has no latency section; these are measurement sizes)


def stats(ms):
    a = np.asarray(ms)
    return dict(
        n=len(a),
        mean_ms=float(a.mean()),
        p50_ms=float(np.percentile(a, 50)),
        p95_ms=float(np.percentile(a, 95)),
        fps_from_mean=float(1000 / a.mean()),
    )


def time_yolo(model, imgs, device, n_warm):
    for im in imgs[:n_warm]:
        model.predict(
            im,
            imgsz=CFG["yolo"]["imgsz"],
            conf=CFG["yolo"]["conf"],
            device=device,
            verbose=False,
        )
    out = []
    for im in imgs[n_warm:]:
        if device != "cpu":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model.predict(
            im,
            imgsz=CFG["yolo"]["imgsz"],
            conf=CFG["yolo"]["conf"],
            device=device,
            verbose=False,
        )
        if device != "cpu":
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return stats(out)


def cpu_name():
    try:
        r = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return platform.processor()


def time_distance_ttc(frames_boxes, cfg, h_eff, w):
    """Per frame: V2+V3 distance for all boxes, then TTC (depth and scale) for every box on a window-long history."""
    t_cfg, win = cfg["ttc"], cfg["ttc"]["window"]
    fr = np.arange(win)
    dist_ms, ttc_ms = [], []
    for boxes in frames_boxes:  # boxes: (N,4) x1,y1,x2,y2 of one frame
        fy, cy = 721.5377, 172.854
        H = np.full(len(boxes), h_eff)
        t0 = time.perf_counter()
        h = boxes[:, 3] - boxes[:, 1]
        z2 = z_from_height(fy, H, h)
        z3 = fuse(
            z2,
            ground_plane_z(
                fy,
                cy,
                boxes[:, 3],
                cfg["camera_height_m"],
                cfg["horizon_offset_px"],
                cfg["gp_min_px"],
            ),
            w,
        )
        t1 = time.perf_counter()
        for k in range(
            len(boxes)
        ):  # history: the object slowly approaches over the window
            hist_h = h[k] * (1 + 0.02 * fr)
            z_hist = fy * h_eff / hist_h
            _, tt = ttc_from_depth(fr, z_hist, t_cfg)
            ttc_from_scale(fr, hist_h, z_hist, t_cfg)
        t2 = time.perf_counter()
        dist_ms.append((t1 - t0) * 1000)
        ttc_ms.append((t2 - t1) * 1000)
    return stats(dist_ms), stats(ttc_ms)


def main():
    global CFG
    cfg = CFG = load_config()
    from ultralytics import YOLO
    import ultralytics

    weights = path_of(cfg, "yolo_weights")
    split = load_split(latest_run(cfg, "split") / "split.json")
    val = sorted(f for f, v in split.items() if v["split"] == "val")
    rng = np.random.RandomState(cfg["seed"])
    pick = rng.choice(val, N_WARMUP + N_GPU, replace=False)
    img_dir = path_of(cfg, "kitti_object") / "image_2"
    imgs = [
        cv2.imread(str(img_dir / f"{f}.png")) for f in pick
    ]  # decoding is excluded from the timing

    model = YOLO(str(weights))
    res = dict(
        weights=str(weights.name),
        weights_size_mb=round(weights.stat().st_size / 2**20, 2),
        parameters=int(sum(p.numel() for p in model.model.parameters())),
        imgsz=cfg["yolo"]["imgsz"],
        batch=1,
    )
    gpu = torch.cuda.is_available()
    if gpu:
        res["yolo_gpu"] = time_yolo(model, imgs, 0, N_WARMUP)
    res["yolo_cpu"] = time_yolo(
        model, imgs[: N_CPU_WARMUP + N_CPU], "cpu", N_CPU_WARMUP
    )

    # distance + TTC: the real YOLO boxes of 200 val frames (from the cache), V2 effective height of a Car, V3 weight 0.9 (see distance.json)
    import json

    dist_run = json.loads(
        (latest_run(cfg, "distance_val_yolo") / "distance.json").read_text()
    )
    h_eff, w = dist_run["priors"]["effective_h_V2"]["Car"], dist_run["v3"]["w"]
    cache = {}
    for line in open(
        path_of(cfg, "detections_cache") / "raw_dets.jsonl", encoding="utf-8"
    ):
        r = json.loads(line)
        if r["sample_id"] in set(pick[N_WARMUP:]):
            cache[r["sample_id"]] = np.array(
                [
                    d["bbox_xyxy_px"]
                    for d in r["dets"]
                    if d["broad_class"] in cfg["yolo_to_kitti"]
                ],
                float,
            ).reshape(-1, 4)
    frames_boxes = [b for b in cache.values() if len(b)]
    res["boxes_per_frame_mean"] = float(np.mean([len(b) for b in frames_boxes]))
    res["distance_v2_v3"], res["ttc_depth_and_scale"] = time_distance_ttc(
        frames_boxes, cfg, h_eff, w
    )
    res["hardware"] = dict(
        gpu=torch.cuda.get_device_name(0) if gpu else None,
        cpu=cpu_name(),
        cpu_threads=torch.get_num_threads(),
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        cuda=torch.version.cuda,
    )
    run = out_dir(cfg, "latency")
    write_json(run / "latency.json", res, cfg, n_samples=N_GPU)
    print("written to", run)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
