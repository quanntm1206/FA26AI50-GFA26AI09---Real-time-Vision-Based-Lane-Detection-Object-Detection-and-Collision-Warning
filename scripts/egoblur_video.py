"""Blur faces and licence plates in the side-by-side comparison clips (a75_sbs) with Meta EgoBlur Gen2, for the defence slides.

  python scripts/egoblur_video.py --egoblur <egoblur-gen2.exe> --face <face.jit> --lp <lp.jit> --src <a75_sbs dir> --out-dir <dir> --work <dir on a roomy drive>

Clip selection is fixed and does not look at the pictures: for each comparison group, the clip with the most systems warning in the window
(`systems_with_onset` in index.csv; ties go to the first file name in sorted order) and the first clip with 0 systems warning (the quiet control).
Each grid cell (one system) is cut out with ffmpeg, blurred on its own (small cells would lose small plates if the whole mosaic were resized),
and the cells are stacked again with ffmpeg. Raw cells live only in --work and are deleted; the source clips are only read. Thresholds are low (0.05)
and boxes are enlarged by 30 % so that over-blurring is more likely than a miss; EgoBlur is a detector, so the owner must still look at every output.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

GRID = {  # group -> (cols, rows, cell width, cell height)
    "phone_vs_phone": (3, 1, 640, 360),
    "pc_native": (3, 2, 640, 360),
    "pc_tierB_same_rule": (2, 2, 960, 540),
    "ourspc_vs_oursphone": (2, 1, 960, 540),
}


def select(src: Path) -> list[tuple[str, str, str]]:
    rows = list(csv.DictReader(open(src / "index.csv", encoding="utf-8")))
    picks = []
    for g in GRID:
        v = sorted((r for r in rows if r["comparison"] == g), key=lambda r: r["file"])
        top = max(int(r["systems_with_onset"]) for r in v)
        busy = next(r for r in v if int(r["systems_with_onset"]) == top)
        quiet = next((r for r in v if int(r["systems_with_onset"]) == 0), None)
        picks.append((g, "busy", busy["file"]))
        if quiet:
            picks.append((g, "quiet", quiet["file"]))
    return picks


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd[:3])} ...\n{r.stderr[-600:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egoblur", required=True)
    ap.add_argument("--face", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--only", default="", help="substring of a file name, to run one clip")
    ap.add_argument("--thr", default="0.05")
    ap.add_argument("--scale", default="1.3")
    ap.add_argument("--crf", default="28")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    picks = select(a.src)
    for g, kind, name in picks:
        if a.only and a.only not in name:
            continue
        cols, rows, cw, ch = GRID[g]
        out = a.out_dir / name.replace(".mp4", f"_blur_{kind}.mp4")
        if out.is_file():
            print("skip", out.name)
            continue
        w = a.work / name.replace(".mp4", "")
        w.mkdir(parents=True, exist_ok=True)
        cells = []
        for r in range(rows):
            for c in range(cols):
                raw, blurred = w / f"raw_{r}{c}.mp4", w / f"blur_{r}{c}.mp4"
                run(["ffmpeg", "-v", "error", "-y", "-i", str(a.src / name), "-an", "-vf", f"crop={cw}:{ch}:{c * cw}:{r * ch}",
                     "-c:v", "libx264", "-crf", "14", str(raw)])
                run([a.egoblur, "--camera_name", "camera-rgb", "--face_model_path", a.face, "--lp_model_path", a.lp,
                     "--face_model_score_threshold", a.thr, "--lp_model_score_threshold", a.thr, "--scale_factor_detections", a.scale,
                     "--input_video_path", str(raw), "--output_video_path", str(blurred)])
                raw.unlink(missing_ok=True)                    # never keep a raw cell
                cells.append(blurred)
        n = len(cells)
        layout = "|".join(f"{(i % cols) * cw}_{(i // cols) * ch}" for i in range(n))
        cmd = ["ffmpeg", "-v", "error", "-y"]
        for p in cells:
            cmd += ["-i", str(p)]
        cmd += ["-filter_complex", "".join(f"[{i}:v]" for i in range(n)) + f"xstack=inputs={n}:layout={layout}[v]", "-map", "[v]", "-an",
                "-c:v", "libx264", "-crf", a.crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        run(cmd)
        shutil.rmtree(w, ignore_errors=True)
        print("wrote", out.name, f"{out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
