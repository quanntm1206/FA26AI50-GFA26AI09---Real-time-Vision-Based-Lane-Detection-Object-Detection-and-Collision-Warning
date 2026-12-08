"""Cut a window of a video and blur faces and licence plates with Meta EgoBlur Gen2, streaming frame batches (no re-use of
EgoBlur's own video writer, which holds every frame in memory). Same posture as scripts/egoblur_frames.py: low thresholds and
boxes enlarged by 30 %, so a missed plate is rarer than an over-blurred one. EgoBlur is a detector: look at the output.

  <egoblur venv>/bin/python scripts/ext75/blur_clip.py --in drive.mp4 --t0 430.5 --win 60 --out clip_blur.mp4 --models <dir of the .jit files>

Writes <out> and <out>.json (frames, boxes found, settings). The frame size is the source's unless --size is given.
For the app's scenario clips (asset swap, same timing and size): --t0 0 --win <ffprobe duration> --bitrate <source bit rate>
--pix-fmt yuvj420p, so frame count, duration, colour range and file size stay those of the source.
--extra-boxes adds hand-placed boxes for text the detector misses, such as the registration number painted on a truck's
rear: a JSON list of {"label": ..., "keys": [[t_s, x1, y1, x2, y2], ...]}, interpolated linearly between keys (t from the
window start, output pixels) and blurred as given, without the 30 % enlargement.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

FPS, BATCH = 30, 4
THRESHOLD, SCALE, NMS = 0.05, 1.3, 0.5


def manual_boxes(tracks: list, t: float) -> list[list[float]]:
    out = []
    for tr in tracks:
        keys = sorted(tr["keys"])
        if not keys[0][0] <= t <= keys[-1][0]:
            continue
        for k0, k1 in zip(keys, keys[1:] or keys):
            if k0[0] <= t <= k1[0]:
                f = 0.0 if k1[0] == k0[0] else (t - k0[0]) / (k1[0] - k0[0])
                out.append([a + f * (b - a) for a, b in zip(k0[1:], k1[1:])])
                break
    return out


def main() -> int:
    from gen2.script.constants import RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
    from gen2.script.detectron2.export.torchscript_patch import patch_instances
    from gen2.script.predictor import PATCH_INSTANCES_FIELDS, ClassID, EgoblurDetector
    from gen2.script.utils import get_device, get_image_tensor, visualize
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--win", type=float, default=60.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--size", default="", help="WxH of the output; default: the source's frame size")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--bitrate", default="", help="x264 average bit rate such as 3700k; default: CRF 16")
    ap.add_argument("--pix-fmt", default="yuv420p")
    ap.add_argument("--extra-boxes", type=Path, default=None, help="JSON keyframed boxes to blur in addition to the detections")
    ap.add_argument("--batch", type=int, default=BATCH, help="frames per detector call; lower it when GPU or commit memory is short")
    a = ap.parse_args()
    if a.size:
        W, H = (int(v) for v in a.size.lower().split("x"))
    else:
        W, H = (int(v) for v in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                                "-of", "csv=p=0", str(a.src)], capture_output=True, text=True, check=True).stdout.strip().split(","))
    tracks = json.loads(a.extra_boxes.read_text(encoding="utf-8")) if a.extra_boxes else []
    device = get_device()
    detectors = [EgoblurDetector(model_path=str(a.models / f), device=device, detection_class=c, score_threshold=a.threshold,
                                 nms_iou_threshold=NMS, resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2})
                 for f, c in (("ego_blur_face_gen2.jit", ClassID.FACE), ("ego_blur_lp_gen2.jit", ClassID.LICENSE_PLATE))]
    rd = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{a.t0:.3f}", "-i", str(a.src), "-t", f"{a.win:.3f}", "-an",
                           "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    wr = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "medium",
                           *(["-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", a.bitrate] if a.bitrate else ["-crf", "16"]),
                           "-pix_fmt", a.pix_fmt, "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    n, frames, boxes, manual, start = W * H * 3, 0, 0, 0, time.time()
    with torch.no_grad(), patch_instances(fields=PATCH_INSTANCES_FIELDS):
        done = False
        while not done:
            batch = []
            while len(batch) < a.batch:
                buf = rd.stdout.read(n)
                if len(buf) < n:
                    done = True
                    break
                batch.append(np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy())
            if not batch:
                break
            tensor = torch.stack([get_image_tensor(f) for f in batch])
            found = [[] for _ in batch]
            for det in detectors:
                for i, d in enumerate(det.run(tensor)[: len(batch)]):
                    found[i].extend(d)
            for frame, d in zip(batch, found):
                if d:
                    frame = visualize(frame, d, SCALE)
                extra = manual_boxes(tracks, frames / FPS)
                if extra:
                    frame = visualize(frame, extra, 1.0)
                    manual += len(extra)
                wr.stdin.write(frame.tobytes())
                boxes += len(d)
                frames += 1
            if frames % 300 < a.batch:
                print(f"{frames} frames, {boxes} boxes, {frames / (time.time() - start):.1f} fps", flush=True)
    rd.wait()
    wr.stdin.close()
    if wr.wait() != 0 or frames == 0:
        return 1
    meta = {"source": a.src.name, "t0_s": a.t0, "win_s": a.win, "frames": frames, "boxes_blurred": boxes, "manual_tracks": [{"label": tr.get("label", ""), "from_s": min(k[0] for k in tr["keys"]),
            "to_s": max(k[0] for k in tr["keys"]), "keys": len(tr["keys"])} for tr in tracks], "manual_boxes_blurred": manual,
            "score_threshold": a.threshold, "size": f"{W}x{H}", "bitrate": a.bitrate or "crf16", "box_scale": SCALE, "nms_iou": NMS, "models": "EgoBlur Gen2 face + licence plate", "device": device}
    a.out.with_name(a.out.name + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
