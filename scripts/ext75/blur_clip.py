"""Cut a window of a video and blur faces and licence plates with Meta EgoBlur Gen2, streaming frame batches (no re-use of
EgoBlur's own video writer, which holds every frame in memory). Same posture as scripts/egoblur_frames.py: low thresholds and
boxes enlarged by 30 %, so a missed plate is rarer than an over-blurred one. EgoBlur is a detector: look at the output.

  <egoblur venv>/bin/python scripts/ext75/blur_clip.py --in drive.mp4 --t0 430.5 --win 60 --out clip_blur.mp4 --models <dir of the .jit files>

Writes <out> and <out>.json (frames, boxes found, settings).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

W, H, FPS, BATCH = 1920, 1080, 30, 4
THRESHOLD, SCALE, NMS = 0.05, 1.3, 0.5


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
    a = ap.parse_args()
    device = get_device()
    detectors = [EgoblurDetector(model_path=str(a.models / f), device=device, detection_class=c, score_threshold=THRESHOLD,
                                 nms_iou_threshold=NMS, resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2})
                 for f, c in (("ego_blur_face_gen2.jit", ClassID.FACE), ("ego_blur_lp_gen2.jit", ClassID.LICENSE_PLATE))]
    rd = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{a.t0:.3f}", "-i", str(a.src), "-t", f"{a.win:.3f}", "-an",
                           "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    wr = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", str(a.out)], stdin=subprocess.PIPE)
    n, frames, boxes, start = W * H * 3, 0, 0, time.time()
    with torch.no_grad(), patch_instances(fields=PATCH_INSTANCES_FIELDS):
        done = False
        while not done:
            batch = []
            while len(batch) < BATCH:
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
                wr.stdin.write((visualize(frame, d, SCALE) if d else frame).tobytes())
                boxes += len(d)
                frames += 1
            if frames % 300 < BATCH:
                print(f"{frames} frames, {boxes} boxes, {frames / (time.time() - start):.1f} fps", flush=True)
    rd.wait()
    wr.stdin.close()
    if wr.wait() != 0 or frames == 0:
        return 1
    meta = {"source": a.src.name, "t0_s": a.t0, "win_s": a.win, "frames": frames, "boxes_blurred": boxes,
            "score_threshold": THRESHOLD, "box_scale": SCALE, "nms_iou": NMS, "models": "EgoBlur Gen2 face + licence plate", "device": device}
    a.out.with_name(a.out.name + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
