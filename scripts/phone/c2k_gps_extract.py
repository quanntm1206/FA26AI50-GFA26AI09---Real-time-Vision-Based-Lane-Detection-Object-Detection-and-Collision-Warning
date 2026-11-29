"""addendum 59c / S12 on comma2k19: raw_log GPS events -> per-segment gps.csv in the A73 column layout (input of osm_divided.py).

Run with the WSL comma2k19 venv (pycapnp, numpy, pandas), like E:/week_runs/c2k_radar_label.py:
  ~/c2k_venv/bin/python scripts/phone/c2k_gps_extract.py --cereal /mnt/e/datasets/comma2k19/cereal_v052 \
      --zip <Chunk_1.zip> --index E:/week_runs/c2k/index.txt --c1-root /mnt/e/datasets/comma2k19/c1 --out <dir> [--hz 1]

For every `cNNN <path>` line of index.txt: the `gpsLocationExternal` events of the segment's raw_log.bz2 (`gpsLocation` when there is none),
t = logMonoTime / 1e9 - global_pose/frame_times[0], one fix per 1 / hz s (the first fix of each bin floor(t * hz)).
Writes <out>/<cNNN>/gps.csv (segments without a GPS event get no file and are listed in <out>/summary.json) and prints one JSON line per segment.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import json
import math
import zipfile
from pathlib import Path

COLUMNS = ["elapsed_ns", "utc_ms", "lat", "lon", "alt_m", "h_acc_m", "speed_mps", "speed_acc_mps",
           "bearing_deg", "bearing_acc_deg", "video_ms"]
SOURCES = ("gpsLocationExternal", "gpsLocation")        # preference order


# ------------------------------------------------------------------ pure helpers (no capnp)
def parse_index(text: str) -> list[tuple[str, Path]]:
    """index.txt lines `cNNN <path>` -> [(cNNN, path)]; blank lines skipped."""
    out = []
    for line in text.splitlines():
        if line.strip():
            n, p = line.split(" ", 1)
            out.append((n, Path(p.strip())))
    return out


def zip_member(seg_path: Path) -> str:
    """.../c1/<dongle_route>/<segnum> -> Chunk_1/<dongle|route>/<segnum>/raw_log.bz2 (same mapping as c2k_radar_label.py)."""
    parts = seg_path.parts
    return f"Chunk_1/{parts[-2].replace('_', '|', 1)}/{parts[-1]}/raw_log.bz2"


def segment_dir(c1_root: Path, seg_path: Path) -> Path:
    """Segment folder under --c1-root (holds global_pose/frame_times)."""
    return c1_root / seg_path.parts[-2] / seg_path.parts[-1]


def thin_fixes(fixes: list[dict], hz: float) -> list[dict]:
    """Keep the first fix (input order) of each bin floor(t * hz). Each fix has a float `t` (s)."""
    seen, out = set(), []
    for f in fixes:
        b = math.floor(f["t"] * hz)
        if b not in seen:
            seen.add(b)
            out.append(f)
    return out


def _num(v, nd: int) -> str:
    return "" if v is None or not math.isfinite(v) else repr(round(float(v), nd))


def csv_row(f: dict) -> list:
    """Fix -> row of COLUMNS. utc_ms empty when the event has no timestamp (<= 0), *_acc empty when absent."""
    utc = f.get("utc_ms")
    return [int(f["elapsed_ns"]), "" if not utc or utc <= 0 else int(utc),
            _num(f["lat"], 8), _num(f["lon"], 8), _num(f.get("alt"), 3), _num(f.get("h_acc"), 3),
            _num(f.get("speed"), 4), _num(f.get("speed_acc"), 4), _num(f.get("bearing"), 3), _num(f.get("bearing_acc"), 3),
            int(round(f["t"] * 1000.0))]


def write_gps_csv(path: Path, fixes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for f in fixes:
            w.writerow(csv_row(f))


def segment_report(seg: str, fixes: list[dict], source: str | None) -> dict:
    return {"seg": seg, "fixes": len(fixes), "first_video_ms": int(round(fixes[0]["t"] * 1000.0)) if fixes else None,
            "last_video_ms": int(round(fixes[-1]["t"] * 1000.0)) if fixes else None, "source": source}


# ------------------------------------------------------------------ capnp side
def _first_field(obj, names):
    """First existing field of a capnp struct among `names` (cereal versions differ), else None."""
    for n in names:
        try:
            return float(getattr(obj, n))
        except AttributeError:
            continue
    return None


def read_gps_events(log, raw: bytes, t0: float) -> tuple[list[dict], str | None]:
    """(fixes of the preferred source in log order, source name); ([], None) without any GPS event."""
    by_src: dict[str, list[dict]] = {s: [] for s in SOURCES}
    for ev in log.Event.read_multiple_bytes(raw):
        w = ev.which()
        if w not in by_src:
            continue
        g = getattr(ev, w)
        by_src[w].append({
            "t": ev.logMonoTime / 1e9 - t0, "elapsed_ns": int(ev.logMonoTime), "utc_ms": int(g.timestamp),
            "lat": float(g.latitude), "lon": float(g.longitude), "alt": float(g.altitude),
            "h_acc": float(g.accuracy), "speed": float(g.speed),
            "speed_acc": _first_field(g, ("speedAccuracy",)),
            "bearing": _first_field(g, ("bearingDeg", "bearing")),
            "bearing_acc": _first_field(g, ("bearingAccuracyDeg",))})
    for s in SOURCES:
        if by_src[s]:
            return by_src[s], s
    return [], None


def main(argv=None) -> int:
    import numpy as np

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--cereal", type=Path, required=True, help="cereal_v052 folder (log.capnp)")
    ap.add_argument("--zip", type=Path, required=True, help="comma2k19 Chunk_1.zip")
    ap.add_argument("--index", type=Path, required=True, help="index.txt: `cNNN <segment path>` per line")
    ap.add_argument("--c1-root", type=Path, required=True, help="folder with the extracted <dongle_route>/<segnum> segments (frame_times)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hz", type=float, default=1.0)
    a = ap.parse_args(argv)
    if not a.hz > 0:
        ap.error("--hz must be > 0")
    import capnp
    capnp.remove_import_hook()
    log = capnp.load(str(a.cereal) + "/log.capnp", imports=[str(a.cereal)])
    z = zipfile.ZipFile(a.zip)
    a.out.mkdir(parents=True, exist_ok=True)
    per_seg, no_gps = {}, []
    for n, p in parse_index(a.index.read_text(encoding="utf-8")):
        t0 = float(np.load(segment_dir(a.c1_root, p) / "global_pose" / "frame_times")[0])
        fixes, src = read_gps_events(log, bz2.decompress(z.read(zip_member(p))), t0)
        fixes = thin_fixes(fixes, a.hz)
        rep = segment_report(n, fixes, src)
        if fixes:
            write_gps_csv(a.out / n / "gps.csv", fixes)
        else:
            no_gps.append(n)
        per_seg[n] = rep
        print(json.dumps(rep), flush=True)
    (a.out / "summary.json").write_text(json.dumps({"hz": a.hz, "n_segments": len(per_seg), "no_gps": no_gps, "segments": per_seg}, indent=1),
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
