"""Post-hoc anonymization of a clip before it goes into slides (stricter than the run-time overlay heuristic).

  python scripts/12_anonymize_clip.py IN.mp4 OUT.mp4 [--start-s 0] [--dur-s 20] [--fps 10] [--sheet SHEET.png]

Per frame: D1 at a very low confidence (0.05, imgsz 960) -> pixelate the WHOLE box of pedestrians / riders and the
lower half of vehicle boxes; plus OpenCV's bundled Haar frontal-face cascade -> pixelate faces. Writes H.264 (yuv420p,
via imageio-ffmpeg) and optionally a 4x3 contact sheet of evenly spaced frames for a visual check by a person.
No EgoBlur weights on this machine, so this is still a heuristic: check the sheet before publishing.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import load_config  # noqa: E402

PEOPLE = {"pedestrian", "rider"}
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "train"}


def pixelate(img, x1, y1, x2, y2, k=10):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(
        roi,
        (max(1, (x2 - x1) // k), max(1, (y2 - y1) // k)),
        interpolation=cv2.INTER_AREA,
    )
    img[y1:y2, x1:x2] = cv2.resize(
        small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--dur-s", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--sheet")
    a = ap.parse_args()

    import os

    from ultralytics import YOLO

    ffmpeg = os.environ.get("FFMPEG")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    cfg = load_config(HERE / "config.yaml")
    det = YOLO(cfg["models"]["detector_pt"])
    face = None  # Haar cascade only if this OpenCV build ships it (the project venv's build does not)
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    cap = cv2.VideoCapture(a.src)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / a.fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start_s * 1000)
    W, H = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2,
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2,
    )
    ff = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(a.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            a.dst,
        ],
        stdin=subprocess.PIPE,
    )
    kept, i = [], 0
    n_max = int(a.dur_s * a.fps)
    while len(kept) < n_max:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step:
            continue
        f = f[:H, :W].copy()
        r = det.predict(f, imgsz=960, conf=0.05, verbose=False)[0]
        for b, c in zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        ):
            name = det.names[c]
            x1, y1, x2, y2 = b
            if name in PEOPLE:
                pixelate(f, x1 - 4, y1 - 4, x2 + 4, y2 + 4)
            elif name in VEHICLES:
                pixelate(f, x1, (y1 + y2) / 2, x2, y2)
        if face is not None:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            for x, y, w, h in face.detectMultiScale(g, 1.1, 3, minSize=(12, 12)):
                pixelate(f, x - 4, y - 4, x + w + 4, y + h + 4, k=6)
        ff.stdin.write(f.tobytes())
        kept.append(f)
    ff.stdin.close()
    ff.wait()
    if a.sheet and kept:
        idx = np.linspace(0, len(kept) - 1, 12).astype(int)
        th = [cv2.resize(kept[j], (480, int(480 * H / W))) for j in idx]
        cv2.imwrite(
            a.sheet, np.vstack([np.hstack(th[k : k + 4]) for k in range(0, 12, 4)])
        )
    print(f"wrote {len(kept)} frames -> {a.dst}")


if __name__ == "__main__":
    main()
