"""Build the built-in replay scenarios (clip + GPS CSV + scenarios.json) for the proto app.

Usage:
  python build_scenarios.py --raw <A73_raw_private dir> --out <apps/android/app/src/proto/assets/scenarios>
                            [--selection selection.csv] [--work D:/scenario_build]

For each row of selection.csv (id, title, description, segment, start_s, end_s, why):
  - copy videos/LaneTeach_<segment>.mp4 to the work dir once (Drive streams are slow to seek),
  - cut [start_s, end_s) with ffmpeg: H.264 1280x720, 30 fps, CRF 23, no audio, faststart,
  - cut logs/<segment>/gps.csv to the same window, shift video_ms by -start_ms (rows from -1000 ms to end + 1000 ms),
    keep the original columns (GpsCsvSpeed needs video_ms and speed_mps; lat, lon, bearing_deg feed the S12 map gate),
  - write scenarios.json with title, description, file names, duration, source window and sha256 of both files.
The clips this writes are not blurred. The shipped clips were then blurred with scripts/ext75/blur_clip.py (logs and
hand-placed boxes in scripts/demo/blur/) and scenarios.json's clip_sha256 / clip_bytes updated; redo both after a rebuild.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cut_gps(src: Path, dst: Path, start_s: float, end_s: float) -> int:
    """Shift video_ms to clip time and keep rows within [-1000, dur_ms + 1000]. Returns rows written."""
    start_ms, dur_ms = start_s * 1000.0, (end_s - start_s) * 1000.0
    with src.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames or []
        if "video_ms" not in fields or "speed_mps" not in fields:
            raise ValueError(f"{src}: needs video_ms and speed_mps, has {fields}")
        out = []
        for r in rd:
            try:
                t = float(r["video_ms"]) - start_ms
            except ValueError:
                continue
            if -1000.0 <= t <= dur_ms + 1000.0:
                r["video_ms"] = str(int(round(t)))
                out.append(r)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    return len(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selection", default=str(HERE / "selection.csv"))
    ap.add_argument("--work", default="D:/scenario_build")
    a = ap.parse_args()
    raw, out, work = Path(a.raw), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    (work / "src").mkdir(parents=True, exist_ok=True)
    items = []
    with open(a.selection, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seg, s0, s1 = r["segment"], float(r["start_s"]), float(r["end_s"])
            local = work / "src" / f"LaneTeach_{seg}.mp4"
            if not local.exists():
                shutil.copyfile(raw / "videos" / local.name, local)
            clip = out / f"scenario_{r['id']}.mp4"
            gps = out / f"scenario_{r['id']}_gps.csv"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(s0), "-t", str(s1 - s0), "-i", str(local),
                            "-vf", "scale=1280:720", "-r", "30", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                            "-g", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)], check=True)
            n = cut_gps(raw / "logs" / seg / "gps.csv", gps, s0, s1)
            items.append({"id": r["id"], "title": r["title"], "description": r["description"],
                          "clip": clip.name, "gps": gps.name, "duration_s": s1 - s0, "gps_rows": n,
                          "source": {"segment": seg, "start_s": s0, "end_s": s1, "why": r["why"]},
                          "clip_sha256": sha256(clip), "gps_sha256": sha256(gps), "clip_bytes": clip.stat().st_size,
                          # addendum_80k: optional field_ui column (true/false) = field UI on/off for that scenario
                          **({"field_ui": r["field_ui"].strip().lower() == "true"} if (r.get("field_ui") or "").strip() else {})})
            print(f"{r['id']} {r['title']}: {clip.stat().st_size / 1e6:.1f} MB, gps rows {n}")
    (out / "scenarios.json").write_text(json.dumps({"schema": "demo-scenarios-v1", "scenarios": items}, indent=1),
                                        encoding="utf-8")
    print("total MB", sum(i["clip_bytes"] for i in items) / 1e6)


if __name__ == "__main__":
    main()
