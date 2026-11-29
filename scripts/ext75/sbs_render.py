"""amendment 75: side-by-side comparison clips of the A73 runs of several pipelines (drawn from each system's own logged output).

Every panel is the same LaneTeach frame with that system's logged lead rows (tracks.csv, is_lead = 1, nearest video_ms within 70 ms):
box (white = level 0, orange = 1, red = 2), red border while level >= 1, header "<name>  L<level>  TTC <s>  <range> m". Systems without
boxes (openpilot / flowpilot: lead x / v only) show the header only. Nothing is re-detected here; the clip shows what each run logged.

Windows (deterministic): the comparison's warning onsets (loso_eval.load_point on the given dirs) are pooled per segment; the K windows
of WIN s with the most onsets of distinct systems (ties -> earlier) are rendered, greedily without overlap, plus one window with no onset
of any system (the calm reference, the earliest such window after 60 s). Output: <out>/<name>_<seg>_<t0>.mp4 + index.csv.

  python scripts/ext75/sbs_render.py --name pc_tierB --system OURS_PC=/mnt/f/a75_runs/_filled/OURS_PC --system LYNE=... --cols 2 \
      --out /mnt/c/a75_sbs [--segments 20261004_082052,...] [--k 5] [--win 16]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
import loso_eval as le  # noqa: E402

VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
SRC_W, SRC_H, FPS = 1920, 1080, 30.0
COL = {0: (255, 255, 255), 1: (0, 165, 255), 2: (0, 0, 255)}       # BGR


def lead_rows(d: Path, seg: str) -> pd.DataFrame | None:
    run = next((p for p in sorted(d.iterdir()) if seg in p.name and (p / "tracks.csv").is_file()), None)
    if run is None:
        return None
    tr = pd.read_csv(run / "tracks.csv", dtype=str, keep_default_na=False)
    tr = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1].copy()
    tr["_t"] = pd.to_numeric(tr.video_ms, errors="coerce") / 1000.0
    return tr.dropna(subset=["_t"]).sort_values("_t", kind="stable").reset_index(drop=True)


def at(tr: pd.DataFrame | None, t: float) -> pd.DataFrame:
    if tr is None or tr.empty:
        return pd.DataFrame()
    ts = tr["_t"].to_numpy()
    j = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)) if len(ts) > 1 else 0
    k = j - 1 if len(ts) > 1 and abs(ts[j - 1] - t) <= abs(ts[j] - t) else j
    if abs(ts[k] - t) > 0.07:
        return pd.DataFrame()
    return tr[tr["_t"] == ts[k]]


def num(v) -> float | None:
    try:
        x = float(v)
        return None if np.isnan(x) else x
    except (TypeError, ValueError):
        return None


def panel(frame: np.ndarray, name: str, rows: pd.DataFrame, w: int, h: int) -> np.ndarray:
    img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    s = w / SRC_W
    level, ttc, rng = 0, None, None
    for _, r in rows.iterrows():
        lv = int(num(r.get("level")) or 0)
        level = max(level, lv)
        ttc = ttc if ttc is not None else num(r.get("ttc_s"))
        rng = rng if rng is not None else num(r.get("range_m"))
        b = [num(r.get(c)) for c in ("x1", "y1", "x2", "y2")]
        if all(v is not None for v in b):
            x1, y1, x2, y2 = (int(v * s) for v in b)
            cv2.rectangle(img, (x1, y1), (x2, y2), COL[min(lv, 2)], max(2, round(w / 480)))   # 2 px up to 960 wide
    if level >= 1:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), COL[min(level, 2)], max(4, w // 160))
    txt = f"{name}  L{level}" + (f"  TTC {ttc:.1f}s" if ttc is not None and ttc < 99 else "") + (f"  {rng:.0f} m" if rng is not None else "")
    fs = max(0.45, w / 1400)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(img, (0, 0), (tw + 12, th + 14), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, COL[min(level, 2)] if level else (255, 255, 255), 2, cv2.LINE_AA)
    return img


def windows(onsets: dict[str, dict], seg: str, k: int, win: float) -> list[tuple[float, int]]:
    ev = sorted((t, sys_) for sys_, pts in onsets.items() for (t, _ttc) in pts.get(seg, {}).get("onsets", []))
    dur = max((pts.get(seg, {}).get("dur_s", 0.0) for pts in onsets.values()), default=0.0)
    cand = []
    for t, _ in ev:
        t0 = max(0.0, min(t - win / 2, dur - win))
        n = len({s for (u, s) in ev if t0 <= u <= t0 + win})
        cand.append((-n, t0))
    out: list[tuple[float, int]] = []
    for negn, t0 in sorted(cand):
        if len(out) >= k:
            break
        if all(abs(t0 - u) >= win for u, _ in out):
            out.append((t0, -negn))
    t0 = 60.0
    while t0 + win <= dur:
        if not any(t0 - 2 <= u <= t0 + win + 2 for u, _ in ev):
            out.append((t0, 0))
            break
        t0 += 5.0
    return out


def render(seg: str, t0: float, win: float, systems: list[tuple[str, pd.DataFrame | None]], cols: int, pw: int, dst: Path,
           video: Path | None = None, video_t0: float = 0.0, crf: int = 26, preset: str = "veryfast") -> None:
    """[video] replaces the segment file; its time 0 is segment time [video_t0] (a pre-cut, e.g. face / plate blurred, window)."""
    ph = pw * SRC_H // SRC_W
    rows_n = (len(systems) + cols - 1) // cols
    W, H = pw * cols, ph * rows_n
    src = video if video is not None else VIDEO / f"LaneTeach_{seg}.mp4"
    rd = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t0 - video_t0:.3f}", "-i", str(src), "-t", f"{win:.3f}",
                           "-an", "-vf", f"fps={FPS},scale={SRC_W}:{SRC_H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    wr = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    n = SRC_W * SRC_H * 3
    i = 0
    while True:
        buf = rd.stdout.read(n)
        if len(buf) < n:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(SRC_H, SRC_W, 3)
        t = t0 + i / FPS
        canvas = np.zeros((H, W, 3), np.uint8)
        for j, (name, tr) in enumerate(systems):
            p = panel(fr, name, at(tr, t), pw, ph)
            y, x = (j // cols) * ph, (j % cols) * pw
            canvas[y:y + ph, x:x + pw] = p
        cv2.putText(canvas, f"{seg}  t={t:7.2f}s", (W - 330, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        wr.stdin.write(canvas.tobytes())
        i += 1
    rd.wait()
    wr.stdin.close()
    wr.wait()


def parse_clip(spec: str) -> tuple[str, float, Path]:
    """SEG=T0=PATH: use PATH, whose first frame is segment time T0, for segment SEG."""
    seg, t0, path = spec.split("=", 2)
    return seg, float(t0), Path(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", default="")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--win", type=float, default=16.0)
    ap.add_argument("--panel-w", type=int, default=0, help="panel width px (default 1920 / cols)")
    ap.add_argument("--clip", action="append", default=[], metavar="SEG=T0=PATH",
                    help="render exactly the window starting at T0 of SEG from the pre-cut PATH (no window search)")
    ap.add_argument("--solo", action="store_true", help="also write one 1920x1080 file per system")
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--preset", default="veryfast")
    a = ap.parse_args(argv)
    clips = {seg: (t0, p) for seg, t0, p in (parse_clip(c) for c in a.clip)}
    specs = [s.split("=", 1) for s in a.system]
    onsets = {n: le.load_point(Path(d)) for n, d in specs}
    segs = a.segments.split(",") if a.segments else sorted(clips or set.intersection(*(set(v) for v in onsets.values())))
    a.out.mkdir(parents=True, exist_ok=True)
    pw = a.panel_w or 1920 // a.cols
    idx = a.out / "index.csv"
    new = not idx.is_file()
    with open(idx, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "comparison", "systems", "segment", "t0_s", "win_s", "systems_with_onset"])
        for seg in segs:
            systems = [(n, lead_rows(Path(d), seg)) for n, d in specs]
            if seg in clips:
                t_clip, video = clips[seg]
                n_on = sum(any(t_clip <= t <= t_clip + a.win for t, _ in pts.get(seg, {}).get("onsets", [])) for pts in onsets.values())
                todo, source = [(t_clip, n_on)], {"video": video, "video_t0": t_clip}
            else:
                todo, source = windows(onsets, seg, a.k, a.win), {}
            for t0, nsys in todo:
                outputs = [(f"{a.name}_{seg}_{int(t0):04d}.mp4", a.name, systems, a.cols, pw)]
                if a.solo:
                    outputs += [(f"solo_{n}_{seg}_{int(t0):04d}.mp4", "solo", [(n, tr)], 1, SRC_W) for n, tr in systems]
                for fname, comparison, shown, cols, width in outputs:
                    dst = a.out / fname
                    if not dst.is_file():
                        render(seg, t0, a.win, shown, cols, width, dst, crf=a.crf, preset=a.preset, **source)
                        w.writerow([dst.name, comparison, ";".join(n for n, _ in shown), seg, round(t0, 1), a.win, nsys])
                        f.flush()
                    print(dst.name, nsys, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
