"""GT5 labelling tiles (no model box, no earlier label is drawn). For each frame: the whole frame plus left and right crops of the
horizon band at 2x, each with a coordinate grid in original-image pixels, so a labeller can read boxes off the ticks.
  python gt5_tiles.py pilot --n 30 --out D:/FA26AI71_d4/d5/gt5_agent/pilot   (sample + tiles, seed 17, stratified by session group)
  python gt5_tiles.py frames --list <frames.txt> --out <dir>"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
LISTS = {f: Path(f"D:/FA26AI71_d4/eval_taskC/frames_test_{f}.txt") for f in "AB"}
FONT = ImageFont.load_default(size=20)
BAND = (360, 760)
CROPS = {"L": (240, 1040), "R": (880, 1680)}
GRID_FULL, GRID_CROP = 100, 50


def group(frame):
    return "/".join(frame.split("/")[:2])[:24] if frame.startswith("dashcam") else frame.split("/")[0]


def sample(n):
    groups = defaultdict(list)
    for p in LISTS.values():
        for line in p.read_text().split():
            groups[group(line)].append(line)
    rng = random.Random(17)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        groups[k].sort()
        rng.shuffle(groups[k])
    out, i = [], 0
    while len(out) < n:
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
    return sorted(out)


def ticks(im, x0, y0, scale, step, major):
    d = ImageDraw.Draw(im)
    w, h = im.size
    first = lambda v: v + (step - v % step) % step
    x = first(x0)
    while (x - x0) * scale < w:
        px = (x - x0) * scale
        d.line([(px, 0), (px, h)], fill=(255, 255, 0) if x % major == 0 else (255, 255, 0, 90), width=1)
        if x % major == 0:
            d.text((px + 3, 2), str(x), fill=(255, 40, 40), font=FONT, stroke_width=2, stroke_fill=(255, 255, 255))
        x += step
    y = first(y0)
    while (y - y0) * scale < h:
        py = (y - y0) * scale
        d.line([(0, py), (w, py)], fill=(255, 255, 0) if y % major == 0 else (255, 255, 0, 90), width=1)
        if y % major == 0:
            d.text((3, py + 2), str(y), fill=(255, 40, 40), font=FONT, stroke_width=2, stroke_fill=(255, 255, 255))
        y += step
    return im


def tiles(frames, out):
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for i, f in enumerate(frames):
        im = Image.open(ROOT / f).convert("RGB")
        w, h = im.size
        if (w, h) != (1920, 1080):
            raise SystemExit(f"{f}: {w}x{h}; tile geometry assumes 1920x1080")
        tag = f"f{i:03d}"
        ticks(im.resize((1536, 864)), 0, 0, 0.8, GRID_FULL, 200).save(out / f"{tag}_full.jpg", quality=88)
        for k, (x0, x1) in CROPS.items():
            c = im.crop((x0, BAND[0], x1, BAND[1])).resize(((x1 - x0) * 2, (BAND[1] - BAND[0]) * 2), Image.LANCZOS)
            ticks(c, x0, BAND[0], 2, GRID_CROP, GRID_CROP).save(out / f"{tag}_{k}.jpg", quality=88)
        index.append({"tag": tag, "frame_file": f})
    (out / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")
    print(len(index), "frames ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "frames"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tiles(sample(a.n) if a.mode == "pilot" else a.list.read_text().split(), a.out)
