"""amendment_13b: stopped-scene frames (GPS < 1 m/s) cut from the raw A73 MP4s inside the block ranges of chosen splits.

Block range per (session, block_id) of eval_split.csv: [min row video_ms, max row video_ms + 2000); a time in no range or in two ranges is
not used. Stopped GPS samples (gps.csv, 1 Hz) closer than 1500 ms form one stop run; inside a run every --step-ms of video time from its
first sample is kept. Each kept time is decoded from the session MP4 (cv2 CAP_PROP_POS_MSEC) and written as a full-frame JPEG; the output
csv has the eval_split.csv columns the lane scripts read (split, session, frame_file, video_ms, speed_kmh) + block_split + stop_run.

  D3 train frames:   --splits pool --skip-session 20261004_132657 --step-ms 2000 --csv-split pool
  test-only frames:  --splits eval,embargo --step-ms 1000 --csv-split eval
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

STOP_MPS = 1.0
RUN_GAP_MS = 1500


def block_ranges(split_csv: Path) -> dict[str, list[tuple[int, int, str]]]:
    blocks: dict = collections.defaultdict(list)
    for r in csv.DictReader(open(split_csv, newline="", encoding="utf-8-sig")):
        if r["session"].startswith("2026"):
            blocks[(r["session"], r["block_id"], r["split"])].append(int(r["video_ms"]))
    out: dict = collections.defaultdict(list)
    for (s, _, sp), v in blocks.items():
        out[s].append((min(v), max(v) + 2000, sp))
    return out


def split_at(ranges: list[tuple[int, int, str]], t: int) -> str | None:
    hit = [sp for a, b, sp in ranges if a <= t < b]
    return hit[0] if len(hit) == 1 else None


def stop_runs(gps_csv: Path) -> list[list[tuple[int, float]]]:
    pts = []
    with open(gps_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("video_ms") and r.get("speed_mps") not in (None, "") and int(r["video_ms"]) >= 0:
                if float(r["speed_mps"]) < STOP_MPS:
                    pts.append((int(r["video_ms"]), float(r["speed_mps"])))
    pts.sort()
    runs: list = []
    for p in pts:
        if runs and p[0] - runs[-1][-1][0] <= RUN_GAP_MS:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def pick_times(run: list[tuple[int, float]], step_ms: int) -> list[tuple[int, float]]:
    out, nxt = [], run[0][0]
    for t, v in run:
        if t >= nxt:
            out.append((t, v))
            nxt = t + step_ms
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--gps-root", type=Path, required=True, help="<root>/<session>/gps.csv")
    ap.add_argument("--video-root", type=Path, required=True, help="<root>/LaneTeach_<session>.mp4")
    ap.add_argument("--splits", required=True, help="comma list of block splits to mine")
    ap.add_argument("--csv-split", required=True, help="value of the output csv 'split' column")
    ap.add_argument("--step-ms", type=int, required=True)
    ap.add_argument("--exclude-session", action="append", default=None)
    ap.add_argument("--skip-session", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import cv2
    want = set(a.splits.split(","))
    skip = set(a.exclude_session or ["20261004_130656"]) | set(a.skip_session)
    ranges = block_ranges(a.split_csv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, n_runs, n_fail = [], 0, 0
    for s in sorted(ranges):
        if s in skip or not (a.gps_root / s / "gps.csv").exists():
            continue
        picks = []
        for run in stop_runs(a.gps_root / s / "gps.csv"):
            sel = [(t, v, split_at(ranges[s], t)) for t, v in pick_times(run, a.step_ms)]
            sel = [x for x in sel if x[2] in want]
            if sel:
                n_runs += 1
                picks += [(t, v, sp, n_runs) for t, v, sp in sel]
        if not picks:
            continue
        cap = cv2.VideoCapture(str(a.video_root / f"LaneTeach_{s}.mp4"))
        for t, v, sp, run_id in picks:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t))
            ok, img = cap.read()
            if not ok:
                n_fail += 1
                continue
            rel = Path(s) / "frames" / f"{t:08d}_stop.jpg"
            (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"split": a.csv_split, "block_id": "", "session": s, "frame_file": rel.as_posix(), "video_ms": t,
                         "speed_kmh": round(v * 3.6, 2), "block_split": sp, "stop_run": run_id})
        cap.release()
    with open(a.out / "stopped_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "block_id", "session", "frame_file", "video_ms", "speed_kmh", "block_split", "stop_run"])
        w.writeheader()
        w.writerows(rows)
    by = collections.Counter(r["block_split"] for r in rows)
    print({"frames": len(rows), "stop_runs": n_runs, "decode_fail": n_fail, "by_block_split": dict(by),
           "sessions": sorted({r["session"] for r in rows})})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
