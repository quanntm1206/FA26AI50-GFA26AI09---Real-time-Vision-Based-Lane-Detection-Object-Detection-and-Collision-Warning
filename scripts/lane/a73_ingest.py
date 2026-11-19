"""Ingest one or more LaneTeach (Samsung A73) recording sessions copied to E:/A73_raw.

Research data only; LaneTeach warnings are experimental and not a safety system.

Expected raw layout (copied as-is from the phone):
  <raw>/**/LaneTeach_<id>.mp4                     (Movies/LaneTeach)
  <raw>/**/<id>/{session.json, frames.csv[, teach_profile.json, gps.csv (app >= 0.2.0)]}   (Documents/LaneTeach)

Per session it writes <out>/<id>/:
  manifest.json   sha256 + size of every raw file, video metadata (fps, frames, duration, resolution)
  qc.json         rows, state mix, infer_ms p50/p95, tilt, speed coverage, teach outcome, video sync, PASS/WARN checks
  events.csv      every non-empty event (TEACH_*, STATE_*, VIDEO_START ...) with video_ms
  track.geojson / track.gpx   GPS track (app >= 0.2.0), for the road map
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
QUEUE_COLUMNS = ["frame_file", "video_ms", "reason", "app_state", "speed_kmh", "lat", "lon", "left_type", "right_type", "crossing", "notes"]
CROSS_STATES = {"CROSS_LEFT", "CROSS_RIGHT"}
REALTIME_P95_MS = 500.0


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
    for prefix in ("LaneTeach_", "LaneMarking_"):                # app flavors (>= 0.4.0)
        for mp4 in raw.rglob(f"{prefix}*.mp4"):
            out.setdefault(mp4.stem[len(prefix):], {})["video"] = mp4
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
    }
    if infer:                                        # model-on rows only; A73 CPU runs UFLD-R18 at ~0.3 s/frame
        checks["app_realtime"] = rep["infer_ms"]["p95"] <= REALTIME_P95_MS
    if states.get("MODEL_OFF", 0) == len(rows):      # record-only session: no lane state to check
        checks.pop("teach_profile_complete"); checks.pop("lane_visible")
    if vmeta and vmeta.get("readable") and vms and vmeta.get("duration_s"):
        checks["video_duration_matches_log"] = abs(max(vms) / 1000 - vmeta["duration_s"]) <= 5
    rep["checks"] = {k: "PASS" if v else "WARN" for k, v in checks.items()}
    rep["overall"] = "PASS" if all(checks.values()) else "WARN"
    return rep


def imu_qc(p: Path) -> dict:
    """Sample rate per sensor and the largest gap (app >= 0.3.0 imu.csv)."""
    by: dict[str, list[float]] = {}
    for r in read_frames(p):
        ns = fnum(r["elapsed_ns"])
        if ns is not None:
            by.setdefault(r["sensor"], []).append(ns)
    out = {}
    for k, ts in by.items():
        ts.sort()
        span = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0.0
        out[k] = {"samples": len(ts), "rate_hz": round(len(ts) / span, 1) if span else None,
                  "max_gap_s": round(float(np.diff(ts).max()) / 1e9, 3) if len(ts) > 1 else None}
    return out


def health_qc(p: Path) -> dict:
    """Battery/thermal/storage trend over the session (app >= 0.3.0 health.csv)."""
    rows = read_frames(p)
    temps = [x for x in (fnum(r["battery_temp_c"]) for r in rows) if x is not None]
    pcts = [x for x in (fnum(r["battery_pct"]) for r in rows) if x is not None]
    thermal = [x for x in (fnum(r["thermal_status"]) for r in rows) if x is not None]
    return {"rows": len(rows), "battery_temp_c_max": max(temps) if temps else None,
            "battery_pct_start_end": [pcts[0], pcts[-1]] if pcts else None,
            "thermal_status_max": max(thermal) if thermal else None,
            "plugged_fraction": round(sum(r["plugged"] == "true" for r in rows) / len(rows), 3) if rows else None,
            "model_off_fraction": round(sum(r["model_on"] == "false" for r in rows) / len(rows), 3) if rows else None}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def read_gps(p: Path) -> list[dict]:
    """Fixes sorted by elapsed_ns; rows without a numeric lat/lon are dropped."""
    out = []
    for r in read_frames(p):
        lat, lon, ns = fnum(r["lat"]), fnum(r["lon"]), fnum(r["elapsed_ns"])
        if lat is None or lon is None or ns is None:
            continue
        out.append({**r, "lat": lat, "lon": lon, "ns": ns, "vms": fnum(r["video_ms"]), "acc": fnum(r["h_acc_m"]), "utc_ms": fnum(r["utc_ms"])})
    return sorted(out, key=lambda g: g["ns"])


def gps_qc(fixes: list[dict], session_s: float | None) -> dict:
    if not fixes:
        return {"fixes": 0}
    acc = [g["acc"] for g in fixes if g["acc"] is not None]
    gaps = np.diff([g["ns"] for g in fixes]) / 1e9
    length = sum(haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(fixes, fixes[1:]))
    span = (fixes[-1]["ns"] - fixes[0]["ns"]) / 1e9
    return {"fixes": len(fixes), "span_s": round(span, 1), "fix_rate_hz": round(len(fixes) / max(session_s or span, 1e-9), 3),
            "h_acc_m": {"p50": pct(acc, 50), "p95": pct(acc, 95)}, "gaps_over_5s": int((gaps > 5).sum()),
            "max_gap_s": round(float(gaps.max()), 1) if gaps.size else 0.0, "track_km": round(length / 1000, 3),
            "video_synced": round(sum(g["vms"] is not None for g in fixes) / len(fixes), 4)}


def gps_at(fixes: list[dict], ms: float, max_gap_ms: float = 3000) -> tuple[float, float] | None:
    """Linear interpolation of lat/lon at video time ms between the two surrounding video-synced fixes."""
    pts = [(g["vms"], g["lat"], g["lon"]) for g in fixes if g["vms"] is not None]
    for (t0, la0, lo0), (t1, la1, lo1) in zip(pts, pts[1:]):
        if t0 <= ms <= t1 and t1 - t0 <= max_gap_ms:
            w = (ms - t0) / (t1 - t0) if t1 > t0 else 0.0
            return round(la0 + w * (la1 - la0), 7), round(lo0 + w * (lo1 - lo0), 7)
    return None


def write_track(fixes: list[dict], sid: str, out: Path) -> None:
    coords = [[g["lon"], g["lat"]] for g in fixes]
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                                                     "properties": {"session": sid, "fixes": len(fixes)}}]}
    (out / "track.geojson").write_text(json.dumps(gj) + "\n", encoding="utf-8")
    pts = []
    for g in fixes:
        t = datetime.fromtimestamp(g["utc_ms"] / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if g["utc_ms"] else None
        pts.append(f'<trkpt lat="{g["lat"]:.7f}" lon="{g["lon"]:.7f}">' + (f"<time>{t}</time>" if t else "") + "</trkpt>")
    (out / "track.gpx").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="a73_ingest" xmlns="http://www.topografix.com/GPX/1/1">'
                                   f"<trk><name>{sid}</name><trkseg>" + "".join(pts) + "</trkseg></trk></gpx>\n", encoding="utf-8")


def nearest_row(rows_vms: list[tuple[float, dict]], ms: float) -> dict | None:
    if not rows_vms:
        return None
    i = int(np.argmin([abs(v - ms) for v, _ in rows_vms]))
    return rows_vms[i][1] if abs(rows_vms[i][0] - ms) <= 500 else None


def extract(video: Path, out: Path, rows: list[dict[str, str]], every_s: float, fixes: list[dict] | None = None) -> list[dict]:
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
        ll = gps_at(fixes or [], ms)
        queue.append({"frame_file": f"frames/{name}", "video_ms": int(ms), "reason": why, "app_state": r["state"] if r else "",
                      "speed_kmh": round(sp * 3.6, 1) if sp is not None else "", "lat": ll[0] if ll else "", "lon": ll[1] if ll else "", "left_type": "", "right_type": "", "crossing": "", "notes": ""})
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
    fixes = read_gps(d / "gps.csv") if d and (d / "gps.csv").exists() else []
    t0, t1 = (fnum(rows[0]["elapsed_ns"]), fnum(rows[-1]["elapsed_ns"])) if rows else (None, None)
    session_s = (t1 - t0) / 1e9 if t0 is not None and t1 is not None and t1 > t0 else None
    rep["gps"] = gps_qc(fixes, session_s)
    g = rep["gps"]
    rep["checks"]["gps_track"] = "PASS" if g["fixes"] and g["fix_rate_hz"] >= 0.5 and (g["h_acc_m"]["p50"] or 99) <= 15 else "WARN"
    if d and (d / "imu.csv").exists():
        rep["imu"] = imu_qc(d / "imu.csv")
        rep["checks"]["imu_logged"] = "PASS" if all((v["rate_hz"] or 0) >= 25 and (v["max_gap_s"] or 99) <= 1.0
                                                    for v in rep["imu"].values()) and {"gyro", "accel"} <= set(rep["imu"]) else "WARN"
    if d and (d / "health.csv").exists():
        rep["health"] = health_qc(d / "health.csv")
        rep["checks"]["device_not_critical"] = "PASS" if (rep["health"]["thermal_status_max"] or 0) < 4 else "WARN"
    if d and (d / "camera.json").exists():
        rep["camera"] = json.loads((d / "camera.json").read_text(encoding="utf-8"))
    rep["overall"] = "PASS" if all(v == "PASS" for v in rep["checks"].values()) else "WARN"
    if fixes:
        write_track(fixes, sid, out)
    events = [{"video_ms": r["video_ms"], "elapsed_ns": r["elapsed_ns"], "state": r["state"], "event": r["event"]} for r in rows if r["event"]]
    with (out / "events.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["video_ms", "elapsed_ns", "state", "event"]); w.writeheader(); w.writerows(events)
    queue = extract(video, out / "frames", rows, every_s, fixes) if video and vmeta and vmeta.get("readable") else []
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
