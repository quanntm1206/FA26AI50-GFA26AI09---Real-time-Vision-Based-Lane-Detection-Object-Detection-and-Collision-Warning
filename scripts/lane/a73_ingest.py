"""Ingest one or more LaneTeach (Samsung A73) recording sessions copied to E:/A73_raw.

Research data only; LaneTeach warnings are experimental and not a safety system.

Expected raw layout (copied as-is from the phone):
  <raw>/**/LaneTeach_<id>.mp4                     (Movies/LaneTeach)
  <raw>/**/<id>/{session.json, frames.csv[, teach_profile.json]}   (Documents/LaneTeach)

Per session it writes <out>/<id>/:
  manifest.json   sha256 + size of every raw file, video metadata (fps, frames, duration, resolution)
  qc.json         rows, state mix, infer_ms p50/p95, tilt, speed coverage, teach outcome, video sync, PASS/WARN checks
  events.csv      every non-empty event (TEACH_*, STATE_*, VIDEO_START ...) with video_ms
  frames/         one JPEG every --every-s seconds of video (labelling pool) + CROSS event frames
  label_queue.csv frames to label by hand: left/right marking type (solid, broken, double_solid, solid_broken,
                  broken_solid, double_broken, none, unsure) + crossing truth (none/left/right) + notes

  python scripts/lane/a73_ingest.py --raw E:/A73_raw --out E:/FA26AI71_Quan/artifacts/lane/a73 [--every-s 1.0]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

MARK_TYPES = ["solid", "broken", "double_solid", "solid_broken", "broken_solid", "double_broken", "none", "unsure"]
QUEUE_COLUMNS = ["frame_file", "video_ms", "reason", "app_state", "speed_kmh", "left_type", "right_type", "crossing", "notes"]
CROSS_STATES = {"CROSS_LEFT", "CROSS_RIGHT"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_sessions(raw: Path) -> dict[str, dict[str, Path]]:
    out: dict[str, dict[str, Path]] = {}
    for sj in raw.rglob("session.json"):
        out.setdefault(sj.parent.name, {})["dir"] = sj.parent
    for mp4 in raw.rglob("LaneTeach_*.mp4"):
        out.setdefault(mp4.stem[len("LaneTeach_"):], {})["video"] = mp4
    return out


def read_frames(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(v: str) -> float | None:
    try:
        return float(v) if v != "" else None
    except ValueError:
        return None


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 2) if xs else None


def video_meta(p: Path) -> dict:
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"readable": False}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    m = {"readable": True, "fps": round(fps, 3), "frames": n, "duration_s": round(n / fps, 2) if fps else None,
         "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return m


def qc(rows: list[dict[str, str]], vmeta: dict | None, has_profile: bool) -> dict:
    states = Counter(r["state"] for r in rows)
    infer = [x for x in (fnum(r["infer_ms"]) for r in rows) if x is not None]
    speed = [x for x in (fnum(r["speed_mps"]) for r in rows) if x is not None]
    pitch = [x for x in (fnum(r["pitch_deg"]) for r in rows) if x is not None]
    roll = [x for x in (fnum(r["roll_deg"]) for r in rows) if x is not None]
    vms = [x for x in (fnum(r["video_ms"]) for r in rows) if x is not None]
    events = [r["event"] for r in rows if r["event"]]
    teach = {k: sum(e == f"TEACH_{k}_OK" for e in events) for k in ("LEFT_TOUCH", "CENTER", "RIGHT_TOUCH")}
    n = max(len(rows), 1)
    taught_rows = n - states.get("UNTAUGHT", 0)
    rep = {
        "rows": len(rows),
        "state_fraction": {k: round(v / n, 4) for k, v in states.most_common()},
        "no_lane_fraction_of_taught": round(states.get("NO_LANE", 0) / taught_rows, 4) if taught_rows else None,
        "infer_ms": {"p50": pct(infer, 50), "p95": pct(infer, 95)},
        "speed_kmh": {"coverage": round(len(speed) / n, 4), "p50": pct([s * 3.6 for s in speed], 50), "max": pct([s * 3.6 for s in speed], 100)},
        "tilt_deg": {"pitch_p5_p95": [pct(pitch, 5), pct(pitch, 95)], "roll_p5_p95": [pct(roll, 5), pct(roll, 95)]},
        "teach_ok_counts_in_session": teach,
        "teach_profile_file": has_profile,
        "cross_events": sum(e.endswith("_TO_CROSS_LEFT") or e.endswith("_TO_CROSS_RIGHT") for e in events),
        "video_synced_rows": round(len(vms) / n, 4),
        "video": vmeta,
    }
    checks = {
        "video_present_and_readable": bool(vmeta and vmeta.get("readable")),
        "video_sync_ok": rep["video_synced_rows"] >= 0.95,
        "teach_profile_complete": has_profile and states.get("UNTAUGHT", 0) / n < 0.5,
        "lane_visible": rep["no_lane_fraction_of_taught"] is not None and rep["no_lane_fraction_of_taught"] <= 0.5,
        "speed_logged": rep["speed_kmh"]["coverage"] >= 0.5,
        "app_realtime": rep["infer_ms"]["p95"] is not None and rep["infer_ms"]["p95"] <= 100,
    }
    if vmeta and vmeta.get("readable") and vms and vmeta.get("duration_s"):
        checks["video_duration_matches_log"] = abs(max(vms) / 1000 - vmeta["duration_s"]) <= 5
    rep["checks"] = {k: "PASS" if v else "WARN" for k, v in checks.items()}
    rep["overall"] = "PASS" if all(checks.values()) else "WARN"
    return rep


def nearest_row(rows_vms: list[tuple[float, dict]], ms: float) -> dict | None:
    if not rows_vms:
        return None
    i = int(np.argmin([abs(v - ms) for v, _ in rows_vms]))
    return rows_vms[i][1] if abs(rows_vms[i][0] - ms) <= 500 else None


def extract(video: Path, out: Path, rows: list[dict[str, str]], every_s: float) -> list[dict]:
    rows_vms: list[tuple[float, dict]] = [(v, r) for r in rows if (v := fnum(r["video_ms"])) is not None]
    targets: list[tuple[float, str]] = []
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur_ms = 1000.0 * (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    t = 0.0
    while t <= dur_ms:
        targets.append((t, "grid"))
        t += every_s * 1000.0
    for v, r in rows_vms:
        if r["event"].endswith("_TO_CROSS_LEFT") or r["event"].endswith("_TO_CROSS_RIGHT"):
            targets += [(max(v - 1000, 0), "pre_cross"), (v, "cross_event"), (v + 1000, "post_cross")]
    out.mkdir(parents=True, exist_ok=True)
    queue = []
    for ms, why in sorted(set(targets)):
        cap.set(cv2.CAP_PROP_POS_MSEC, ms)
        ok, img = cap.read()
        if not ok:
            continue
        name = f"{int(ms):08d}_{why}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        r = nearest_row(rows_vms, ms)
        sp = fnum(r["speed_mps"]) if r else None
        queue.append({"frame_file": f"frames/{name}", "video_ms": int(ms), "reason": why, "app_state": r["state"] if r else "",
                      "speed_kmh": round(sp * 3.6, 1) if sp is not None else "", "left_type": "", "right_type": "", "crossing": "", "notes": ""})
    cap.release()
    return queue


def ingest(sid: str, parts: dict[str, Path], out_root: Path, every_s: float) -> dict:
    out = out_root / sid
    if (out / "manifest.json").exists():
        return {"id": sid, "status": "skipped_exists"}
    d, video = parts.get("dir"), parts.get("video")
    raw_files: list[Path] = sorted([*(d.iterdir() if d else []), *([video] if video else [])], key=str)
    vmeta = video_meta(video) if video else None
    rows = read_frames(d / "frames.csv") if d and (d / "frames.csv").exists() else []
    out.mkdir(parents=True, exist_ok=True)
    rep = qc(rows, vmeta, bool(d and (d / "teach_profile.json").exists()))
    events = [{"video_ms": r["video_ms"], "elapsed_ns": r["elapsed_ns"], "state": r["state"], "event": r["event"]} for r in rows if r["event"]]
    with (out / "events.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["video_ms", "elapsed_ns", "state", "event"]); w.writeheader(); w.writerows(events)
    queue = extract(video, out / "frames", rows, every_s) if video and vmeta and vmeta.get("readable") else []
    with (out / "label_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, QUEUE_COLUMNS); w.writeheader(); w.writerows(queue)
    rep["label_queue_frames"] = len(queue)
    (out / "qc.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {"schema": "quan-a73-ingest-v1", "id": sid, "ingested_utc": datetime.now(timezone.utc).isoformat(),
                "raw_files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in raw_files],
                "video": vmeta, "every_s": every_s, "mark_types": MARK_TYPES, "script_sha256": sha256(Path(__file__)),
                "note": "research recording; LaneTeach warnings are experimental, not a safety system"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"id": sid, "status": "ingested", "overall": rep["overall"], "checks": rep["checks"], "label_queue_frames": len(queue)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("E:/A73_raw"))
    ap.add_argument("--out", type=Path, default=Path("E:/FA26AI71_Quan/artifacts/lane/a73"))
    ap.add_argument("--every-s", type=float, default=1.0)
    a = ap.parse_args()
    sessions = find_sessions(a.raw)
    if not sessions:
        raise SystemExit(f"no LaneTeach session under {a.raw}")
    for sid, parts in sorted(sessions.items()):
        print(json.dumps(ingest(sid, parts, a.out, a.every_s), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
