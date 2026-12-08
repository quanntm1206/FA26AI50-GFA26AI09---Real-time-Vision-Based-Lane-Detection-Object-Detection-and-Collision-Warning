"""Extract frames from the Drive demo clips and blur faces and licence plates with Meta EgoBlur Gen2 (Apache-2.0), for report figures.

  python scripts/egoblur_frames.py --egoblur <path to egoblur-gen2.exe> --face <ego_blur_face_gen2.jit> --lp <ego_blur_lp_gen2.jit> --out-dir <dir> \
      --item name,video,t,panels,panel,width[,y0,y1] [--item ...] [--tmp <dir>]   (y0,y1 = optional vertical crop as fractions of the frame height)

The raw frame is written to a temporary folder only to feed EgoBlur and is deleted straight after; only the blurred JPEG (<= 150 KB) is kept. Thresholds are
deliberately low (0.05) and the boxes are enlarged by 30 % so that missed plates are rarer than over-blurring. EgoBlur is a detector: the owner must still look
at every output.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_frames import grab, save_jpeg  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egoblur", required=True)
    ap.add_argument("--face", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--item", action="append", required=True, help="name,video,t_seconds,panels,panel,width[,y0,y1]")
    ap.add_argument("--tmp", type=Path, default=None)
    ap.add_argument("--thr", default="0.05")
    ap.add_argument("--scale", default="1.3")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="eb_", dir=a.tmp))
    try:
        for it in a.item:
            parts = it.split(",")
            name, video, t, panels, panel, width = parts[:6]
            y0f, y1f = (float(parts[6]), float(parts[7])) if len(parts) >= 8 else (0.0, 1.0)
            img = grab(video, float(t))
            panels, panel = int(panels), int(panel)
            if panels > 1:
                pw = img.shape[1] // panels
                img = img[:, panel * pw:(panel + 1) * pw]
            if (y0f, y1f) != (0.0, 1.0):
                img = img[int(y0f * img.shape[0]):int(y1f * img.shape[0])]
            raw, blurred = tmp / f"{name}_raw.png", tmp / f"{name}_blur.png"
            cv2.imwrite(str(raw), img)
            cmd = [a.egoblur, "--camera_name", "camera-rgb", "--face_model_path", a.face, "--lp_model_path", a.lp,
                   "--face_model_score_threshold", a.thr, "--lp_model_score_threshold", a.thr, "--scale_factor_detections", a.scale,
                   "--input_image_path", str(raw), "--output_image_path", str(blurred)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            raw.unlink(missing_ok=True)                       # never keep the raw frame
            if r.returncode != 0 or not blurred.is_file():
                print(f"{name}: EgoBlur failed: {r.stderr[-400:]}")
                return 1
            out = cv2.imread(str(blurred))
            w = int(width)
            out = cv2.resize(out, (w, int(round(out.shape[0] * w / out.shape[1]))), interpolation=cv2.INTER_AREA)
            size = save_jpeg(out, a.out_dir / f"{name}.jpg")
            print(f"{name}.jpg: {out.shape[1]}x{out.shape[0]}, {size // 1024} KB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
