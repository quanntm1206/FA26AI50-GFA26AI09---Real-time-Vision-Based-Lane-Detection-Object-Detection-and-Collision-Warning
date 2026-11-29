"""Extract a frame from a video and blur licence-plate-like regions, for report figures (owner: automatic blur, owner reviews every image).

  python scripts/mask_frames.py --video clip.mp4 --t 11.6 --out out.jpg [--panels 3 --panel 0] [--width 640] [--extra-blur x0,y0,x1,y1 ...]

Steps: ffmpeg grabs the frame at --t; with --panels N the frame is cut into N side-by-side panels and panel --panel kept; the image is scaled to --width;
plate-like regions (small high-contrast rectangles with plate aspect ratio, found with a black-hat + gradient + closing + contour filter) are blurred with a
generous margin; --extra-blur x0,y0,x1,y1 (fractions of the image, repeatable) blurs hand-placed boxes; JPEG is written at quality 82 and re-encoded lower
until it is <= 150 KB. The raw frame is held in memory only. This is a heuristic: it can miss plates and faces, so every output must be looked at by the owner.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def grab(video: str, t: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"no frame at t={t} in {video}")
    return img


def plate_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(3, int(w * 0.02)) | 1
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k * 2 + 1, k)))
    gx = cv2.convertScaleAbs(cv2.Sobel(bh, cv2.CV_16S, 1, 0, ksize=3))
    _, th = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(w * 0.03)), max(2, int(h * 0.01)))))
    th = cv2.erode(th, None, iterations=1)
    th = cv2.dilate(th, None, iterations=2)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, bw, bh_ = cv2.boundingRect(c)
        ar = bw / max(bh_, 1)
        if 1.8 <= ar <= 7.5 and w * 0.015 <= bw <= w * 0.22 and h * 0.008 <= bh_ <= h * 0.12 and y > h * 0.18:
            out.append((x, y, bw, bh_))
    return out


def blur_region(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = img[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(2, (x1 - x0) // 8), max(2, (y1 - y0) // 8)), interpolation=cv2.INTER_AREA)   # pixelate, then smooth
    img[y0:y1, x0:x1] = cv2.GaussianBlur(cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), (0, 0), 3)


def process(img: np.ndarray, extra: list[tuple[float, float, float, float]]) -> tuple[np.ndarray, int]:
    h, w = img.shape[:2]
    boxes = plate_boxes(img)
    for x, y, bw, bh in boxes:
        mx, my = int(bw * 0.6), int(bh * 1.2)
        blur_region(img, x - mx, y - my, x + bw + mx, y + bh + my)
    for fx0, fy0, fx1, fy1 in extra:
        blur_region(img, int(fx0 * w), int(fy0 * h), int(fx1 * w), int(fy1 * h))
    return img, len(boxes)


def save_jpeg(img: np.ndarray, out: Path, limit: int = 150 * 1024) -> int:
    for q in (82, 74, 66, 58, 50):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok and len(buf) <= limit:
            break
    out.write_bytes(buf.tobytes())
    return len(buf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", type=int, default=1)
    ap.add_argument("--panel", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--extra-blur", action="append", default=[], help="x0,y0,x1,y1 as fractions of the output image")
    a = ap.parse_args()
    img = grab(a.video, a.t)
    if a.panels > 1:
        pw = img.shape[1] // a.panels
        img = img[:, a.panel * pw:(a.panel + 1) * pw]
    scale = a.width / img.shape[1]
    img = cv2.resize(img, (a.width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    extra = [tuple(float(v) for v in s.split(",")) for s in a.extra_blur]
    img, n = process(img, extra)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    size = save_jpeg(img, a.out)
    print(f"{a.out.name}: {img.shape[1]}x{img.shape[0]}, plate-like regions blurred: {n}, extra boxes: {len(extra)}, {size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
