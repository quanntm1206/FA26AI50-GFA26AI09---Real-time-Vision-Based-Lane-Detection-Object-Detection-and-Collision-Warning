"""Build a conservative, reproducible drive-level report from completed A73 ingest.

No source file is modified. Dashcam dates are metadata only, never ground truth.
Research data, not a driving safety system.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

QUEUE_COLUMNS = ["source", "session", "frame_file", "video_ms", "reason", "app_state", "speed_kmh", "lat", "lon",
                 "left_type", "right_type", "crossing", "notes"]
SEGMENT_COLUMNS = ["session", "t_start_s", "t_end_s", "reason", "max_bearing_deg_s", "gyro_x_support", "lat", "lon", "evidence_frame"]


def number(value) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def haversine_m(a: dict, b: dict) -> float:
    la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
    dla, dlo = la2 - la1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 12742000 * math.asin(min(1, math.sqrt(h)))


def filter_track(fixes: list[dict], max_acc_m: float = 25) -> tuple[list[dict], float, int]:
    """Filter accuracy and reject implausible legs without bridging a rejected jump."""
    kept = [g for g in fixes if g.get("acc") is not None and 0 <= g["acc"] <= max_acc_m
            and -90 <= g["lat"] <= 90 and -180 <= g["lon"] <= 180]
    km, jumps = 0.0, 0
    for a, b in zip(kept, kept[1:]):
        dt = (b["ns"] - a["ns"]) / 1e9
        if not 0 < dt <= 5:
            continue
        dist = haversine_m(a, b)
        if dist / dt > 70:
            jumps += 1
            continue
        km += dist / 1000
    return kept, km, jumps


def turn_candidates(fixes: list[dict], threshold_deg_s: float = 4) -> list[tuple[float, float, float]]:
    out = []
    for a, b in zip(fixes, fixes[1:]):
        ba, bb = number(a.get("bearing_deg")), number(b.get("bearing_deg"))
        sa, sb = number(a.get("speed_mps")), number(b.get("speed_mps"))
        aa, ab = number(a.get("acc")), number(b.get("acc"))
        if None in (ba, bb, sa, sb, aa, ab) or min(sa, sb) < 5 or max(aa, ab) > 12:
            continue
        dt = (b["ns"] - a["ns"]) / 1e9
        if not 0.5 <= dt <= 2:
            continue
        rate = abs(((bb - ba + 180) % 360 - 180) / dt)
        if rate >= threshold_deg_s and a.get("vms") is not None and b.get("vms") is not None:
            out.append((a["vms"] / 1000, b["vms"] / 1000, round(rate, 2)))
    return out


def merge_intervals(intervals: list[tuple[float, float]], duration_s: float, pad_s: float = 8,
                    join_s: float = 5) -> list[tuple[float, float]]:
    spans = sorted((max(0, a - pad_s), min(duration_s, b + pad_s)) for a, b in intervals)
    merged: list[tuple[float, float]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= join_s:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def classify_light(mean_gray: float, dark_fraction: float) -> str:
    if dark_fraction >= 0.53 or mean_gray < 70:
        return "night"
    if dark_fraction < 0.30 and mean_gray >= 95:
        return "day"
    return "dusk"


def load_manual_review(path: Path) -> dict[str, list[tuple[float, float, str, str]]]:
    """Explicit visual *candidates*, not ground-truth marking labels."""
    by_session = defaultdict(list)
    if not path.exists():
        return by_session
    for row in csv_rows(path):
        start, end = number(row.get("t_start_s")), number(row.get("t_end_s"))
        if start is None or end is None or not 0 <= start < end or not row.get("session") or not row.get("reason"):
            raise ValueError(f"Invalid manual review row: {row}")
        by_session[row["session"]].append((start, end, row["reason"], row.get("evidence_frame", "")))
    return by_session


def gps_fixes(path: Path) -> list[dict]:
    out = []
    for row in csv_rows(path):
        lat, lon, ns = number(row.get("lat")), number(row.get("lon")), number(row.get("elapsed_ns"))
        if None in (lat, lon, ns):
            continue
        out.append({"lat": lat, "lon": lon, "ns": ns, "acc": number(row.get("h_acc_m")),
                    "vms": number(row.get("video_ms")), "bearing_deg": row.get("bearing_deg"),
                    "speed_mps": row.get("speed_mps")})
    return sorted(out, key=lambda g: g["ns"])


def gyro_x_seconds(path: Path, first_fix: dict) -> dict[int, float]:
    """Phone-mounted x axis is a *candidate* yaw proxy; retain no raw IMU data."""
    sums, counts = defaultdict(float), Counter()
    for row in csv_rows(path):
        if row.get("sensor") != "gyro":
            continue
        ns, x = number(row.get("elapsed_ns")), number(row.get("x"))
        if ns is None or x is None:
            continue
        sec = int(((ns - first_fix["ns"]) / 1e6 + (first_fix["vms"] or 0)) / 1000)
        if sec >= 0:
            sums[sec] += x
            counts[sec] += 1
    return {sec: sums[sec] / n for sec, n in counts.items()}


def nearest_fix(fixes: list[dict], ms: float) -> dict | None:
    synced = [g for g in fixes if g["vms"] is not None]
    if not synced:
        return None
    times = [g["vms"] for g in synced]
    i = bisect.bisect_left(times, ms)
    candidates = synced[max(0, i - 1):min(len(synced), i + 1)]
    best = min(candidates, key=lambda g: abs(g["vms"] - ms))
    return best if abs(best["vms"] - ms) <= 2000 and best["acc"] is not None and best["acc"] <= 25 else None


def frame_row_at(rows: list[dict], ms: float) -> dict | None:
    valid = [(number(r.get("video_ms")), r) for r in rows]
    valid = [(v, r) for v, r in valid if v is not None]
    times = [v for v, _ in valid]
    i = bisect.bisect_left(times, ms)
    nearby = valid[max(0, i - 1):min(len(valid), i + 1)]
    return min(nearby, key=lambda item: abs(item[0] - ms))[1] if nearby else None


def cadence(video: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
           "-of", "csv=p=0", str(video)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    pts = [float(line.strip().split(",")[0]) for line in proc.stdout.splitlines() if line.strip()]
    delta = np.diff(pts)
    positive = delta[delta > 0]
    if not positive.size:
        return {"packet_pts": len(pts), "gap_candidates": None, "median_interval_ms": None, "max_gap_ms": None}
    median = float(np.median(positive))
    return {"packet_pts": len(pts), "gap_candidates": int((delta > 1.5 * median).sum()),
            "median_interval_ms": round(median * 1000, 2), "max_gap_ms": round(float(delta.max()) * 1000, 2)}


def audio_start_peak_ms(video: Path) -> int | None:
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-t", "1.5", "-af", "highpass=f=1200",
           "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)
    n = len(samples) // 320
    if not n:
        return None
    rms = np.sqrt(np.mean(samples[:n * 320].reshape(n, 320) ** 2, axis=1))
    return int(np.argmax(rms[:min(n, 50)]) * 20)  # high-frequency peak, not beep identification


def dashcam_index(dash_dir: Path, out: Path) -> tuple[list[dict], list[dict]]:
    index, queue = [], []
    frame_dir = out / "dashcam_frames"
    frame_dir.mkdir(exist_ok=True)
    for video in sorted(dash_dir.glob("VID_*.AVI")):
        cap = cv2.VideoCapture(str(video))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = count / fps if fps else 0
        samples = []
        for sec in (min(5, duration / 2), duration / 2, max(0, duration - 5)):
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
            ok, img = cap.read()
            if ok:
                gray = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY)
                samples.append((float(gray.mean()), float((gray < 50).mean())))
        if samples:
            mean = float(np.median([x[0] for x in samples]))
            dark = float(np.median([x[1] for x in samples]))
            lighting = classify_light(mean, dark)
            mixed = len({classify_light(*x) for x in samples}) > 1
        else:
            mean = dark = None
            lighting, mixed = "unreadable", False
        mtime = datetime.fromtimestamp(video.stat().st_mtime).astimezone()
        overlap = "time_candidate_unverified" if mtime.date().isoformat() == "2026-10-04" else "unknown_clock_or_other_day"
        index.append({"file": video.name, "mtime_local": mtime.isoformat(timespec="seconds"),
                      "duration_s": round(duration, 2), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "lighting": lighting,
                      "mixed_light_samples": mixed, "mean_gray": round(mean, 1) if mean is not None else "",
                      "dark_fraction": round(dark, 3) if dark is not None else "", "same_a73_drive": overlap})
        # Classify each queued frame as well: a file can cross dusk/night and its median can mislead.
        for sec in range(5, int(duration), 5):
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
            ok, img = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY)
            frame_light = classify_light(float(gray.mean()), float((gray < 50).mean()))
            if frame_light == "day" or (frame_light == "dusk" and sec % 10):
                continue
            # Camera has 1088 rows. Center-crop 4 pixels on each edge; no A73 calibration applies.
            if img.shape[0] == 1088:
                img = img[4:1084]
            name = f"{video.stem}_{sec:04d}.jpg"
            dest = frame_dir / name
            if not dest.exists() and not cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError(f"JPEG write failed: {dest}")
            queue.append({"source": "dashcam", "session": video.stem, "frame_file": f"dashcam_frames/{name}",
                          "video_ms": sec * 1000, "reason": frame_light, "app_state": "", "speed_kmh": "",
                          "lat": "", "lon": "", "left_type": "", "right_type": "", "crossing": "",
                          "notes": "Dashcam clock/location unverified; separate camera geometry"})
        cap.release()
    write_csv(out / "dashcam_index.csv", list(index[0]) if index else [], index)
    return index, queue


def build_map(track: dict, out: Path) -> None:
    geojson = json.dumps(track, ensure_ascii=False, separators=(",", ":"))
    html = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A73 drive 2026-10-04</title><link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css"><style>html,body,#map{height:100%;margin:0}.legend{background:white;padding:8px;font:14px sans-serif}</style></head><body><div id="map" role="application" aria-label="Bản đồ tuyến đường Samsung A73"></div><script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script><script>const data=GEOJSON;const map=L.map('map');L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'&copy; OpenStreetMap contributors',maxZoom:19}).addTo(map);const color={slow:'#2563eb',urban:'#16a34a',fast:'#f59e0b',highway:'#dc2626'};const layer=L.geoJSON(data,{style:f=>({color:color[f.properties.speed_band]||'#555',weight:4,opacity:.8}),pointToLayer:(f,ll)=>L.circleMarker(ll,{radius:7,color:'#111',fillColor:'#fff',fillOpacity:1}),onEachFeature:(f,l)=>{if(f.properties.thumbnail){const p=f.properties;l.bindPopup('<b>'+p.session+'</b><br><img width="240" alt="Ảnh đầu phiên" src="'+p.thumbnail+'">')}else if(f.properties.session){l.bindTooltip(f.properties.session)}}}).addTo(map);map.fitBounds(layer.getBounds());const legend=L.control({position:'bottomright'});legend.onAdd=()=>{const d=L.DomUtil.create('div','legend');d.innerHTML='<b>Tốc độ GPS</b><br><span style="color:#2563eb">■</span> &lt;30 km/h<br><span style="color:#16a34a">■</span> 30–60<br><span style="color:#f59e0b">■</span> 60–90<br><span style="color:#dc2626">■</span> ≥90<br><small>Chỉ điểm GPS accuracy ≤25 m; cần mạng để tải nền bản đồ.</small>';return d};legend.addTo(map);</script></body></html>""".replace("GEOJSON", geojson)
    (out / "map.html").write_text(html, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive", type=Path, required=True, help="directory containing raw and pull_manifest.json")
    ap.add_argument("--out", type=Path, required=True, help="completed a73_ingest output")
    args = ap.parse_args()
    drive, out = args.drive, args.out
    raw, docs, movies = drive / "raw", drive / "raw/Documents/LaneTeach", drive / "raw/Movies/LaneTeach"
    out.mkdir(parents=True, exist_ok=True)
    pull = json.loads((drive / "pull_manifest.json").read_text(encoding="utf-8"))
    expected = {x["path"].replace("\\", "/"): x for x in pull["files"]}
    observed = {}
    review_path = Path(__file__).resolve().parents[2] / "docs/lane/a73_drive_20261004_manual_review.csv"
    manual_review = load_manual_review(review_path)
    sessions, queue, priority, features = [], [], [], []
    total_km, all_speeds, all_acc, all_gaps, thermal_s = 0.0, [], [], [], 0.0
    for doc in sorted(docs.iterdir()):
        if not doc.is_dir() or not doc.name.startswith("20261004_"):
            continue
        sid = doc.name
        q = json.loads((out / sid / "qc.json").read_text(encoding="utf-8"))
        manifest = json.loads((out / sid / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["raw_files"]:
            rel = Path(entry["path"]).relative_to(drive).as_posix()
            observed[rel] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        video = movies / f"LaneTeach_{sid}.mp4"
        duration = q["video"]["duration_s"]
        session = json.loads((doc / "session.json").read_text(encoding="utf-8"))
        start = datetime.fromisoformat(session["created_utc"].replace("Z", "+00:00"))
        fixes = gps_fixes(doc / "gps.csv")
        kept, km, jumps = filter_track(fixes)
        total_km += km
        all_acc.extend(g["acc"] for g in fixes if g["acc"] is not None)
        all_speeds.extend(float(g["speed_mps"]) * 3.6 for g in fixes if number(g["speed_mps"]) is not None)
        health = list(csv_rows(doc / "health.csv"))
        thermal_hot = sum(number(h.get("thermal_status")) is not None and number(h["thermal_status"]) >= 4 for h in health) * 10
        thermal_s += thermal_hot
        cadence_info = cadence(video)
        rows = list(csv_rows(doc / "frames.csv"))
        beep_events = [number(r["video_ms"]) for r in rows if r.get("event") == "VIDEO_START_BEEP"]
        turn = turn_candidates(fixes)
        windows = [(a, b, "GPS_bearing_turn_candidate", "") for a, b in
                   merge_intervals([(a, b) for a, b, _ in turn], duration)]
        for a, b, reason, evidence in manual_review.get(sid, []):
            if b > duration or (evidence and not (out / evidence).is_file()):
                raise ValueError(f"Review interval/evidence invalid: {sid} {a}-{b} {evidence}")
            windows.append((a, b, reason, evidence))
        gyro = gyro_x_seconds(doc / "imu.csv", fixes[0]) if fixes else {}
        cap = cv2.VideoCapture(str(video))
        extracted_priority_ms = set()
        for a, b, reason, evidence in windows:
            mid = (a + b) / 2
            loc = nearest_fix(kept, mid * 1000)
            support = any(abs(gyro.get(sec, 0)) >= 0.04 for sec in range(int(a), int(b) + 1))
            peak = max((v for x, y, v in turn if a <= x <= b or a <= y <= b), default=0)
            priority.append({"session": sid, "t_start_s": round(a, 2), "t_end_s": round(b, 2),
                             "reason": "GPS_bearing_turn+gyro_x_candidate" if support and reason.startswith("GPS_") else reason,
                             "max_bearing_deg_s": peak, "gyro_x_support": support,
                             "lat": loc["lat"] if loc else "", "lon": loc["lon"] if loc else "", "evidence_frame": evidence})
            # Grid is 2 s; add only missing odd seconds in priority windows.
            for sec in range(max(1, math.ceil(a)), min(math.floor(b), math.floor(duration)) + 1):
                if sec % 2 == 0:
                    continue
                if sec in extracted_priority_ms:
                    continue
                fr = frame_row_at(rows, sec * 1000)
                speed = number(fr.get("speed_mps")) if fr else None
                if speed is None or speed < 2:
                    continue
                cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
                ok, img = cap.read()
                if not ok:
                    continue
                name = f"{sec * 1000:08d}_priority.jpg"
                dest = out / sid / "frames" / name
                if not dest.exists() and not cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    raise OSError(f"JPEG write failed: {dest}")
                fix = nearest_fix(kept, sec * 1000)
                queue.append({"source": "A73", "session": sid, "frame_file": f"{sid}/frames/{name}",
                              "video_ms": sec * 1000, "reason": "priority_turn", "app_state": fr["state"],
                              "speed_kmh": round(speed * 3.6, 1), "lat": fix["lat"] if fix else "",
                              "lon": fix["lon"] if fix else "", "left_type": "", "right_type": "", "crossing": "", "notes": ""})
                extracted_priority_ms.add(sec)
        cap.release()
        for item in csv_rows(out / sid / "label_queue.csv"):
            speed = number(item.get("speed_kmh"))
            if speed is None or speed < 7.2:  # stationary / near-duplicate traffic-light frames
                continue
            queue.append({**item, "source": "A73", "session": sid, "frame_file": f"{sid}/{item['frame_file']}"})
        # Contiguous speed bands keep the Leaflet layer count bounded.
        bands = defaultdict(list)
        for a, b in zip(kept, kept[1:]):
            dt = (b["ns"] - a["ns"]) / 1e9
            if not 0 < dt <= 5 or haversine_m(a, b) / dt > 70:
                continue
            kmh = (number(b["speed_mps"]) or 0) * 3.6
            band = "slow" if kmh < 30 else "urban" if kmh < 60 else "fast" if kmh < 90 else "highway"
            bands[band].append([[a["lon"], a["lat"]], [b["lon"], b["lat"]]])
        for band, lines in bands.items():
            features.append({"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": lines},
                             "properties": {"session": sid, "speed_band": band}})
        if kept:
            features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [kept[0]["lon"], kept[0]["lat"]]},
                             "properties": {"session": sid, "thumbnail": f"{sid}/frames/00000000_grid.jpg"}})
        sessions.append({"session": sid, "start_utc": start.isoformat(), "duration_s": duration,
                         "end_utc": (start + timedelta(seconds=duration)).isoformat(), "fps": q["video"]["fps"],
                         "frames": q["video"]["frames"], "resolution": [q["video"]["width"], q["video"]["height"]],
                         "gps_fixes": len(fixes), "gps_span_s": q["gps"].get("span_s"), "gps_usable_25m": len(kept),
                         "track_km_filtered": round(km, 3),
                         "rejected_gps_jumps": jumps, "thermal_ge4_est_s": thermal_hot, "battery_pct_start_end": q["health"]["battery_pct_start_end"],
                         "plugged_fraction": q["health"]["plugged_fraction"], "ingest_overall": q["overall"],
                         "beep_event_ms": beep_events, "audio_highpass_peak_ms": audio_start_peak_ms(video), **cadence_info})
    mismatch = sorted(k for k in expected.keys() | observed.keys()
                      if k not in expected or k not in observed or expected[k]["bytes"] != observed[k]["bytes"]
                      or expected[k]["sha256"] != observed[k]["sha256"])
    if mismatch:
        raise RuntimeError(f"Pull/ingest manifest mismatch: {mismatch[:5]} ({len(mismatch)} total)")
    for before, after in zip(sessions, sessions[1:]):
        gap = (datetime.fromisoformat(after["start_utc"]) - datetime.fromisoformat(before["end_utc"])).total_seconds()
        all_gaps.append({"after": before["session"], "before": after["session"], "seconds": round(gap, 2)})
    dash, night_queue = dashcam_index(drive / "dashcam_F/1", out)
    queue.extend(night_queue)
    queue = list({(r["source"], r["frame_file"]): r for r in queue}.values())
    queue.sort(key=lambda r: (r["source"], r["session"], int(r["video_ms"])))
    write_csv(out / "label_queue.csv", QUEUE_COLUMNS, queue)
    write_csv(out / "priority_segments.csv", SEGMENT_COLUMNS, priority)
    track = {"type": "FeatureCollection", "features": features}
    (out / "track_all.geojson").write_text(json.dumps(track, ensure_ascii=False) + "\n", encoding="utf-8")
    build_map(track, out)
    light_counts = Counter(r["lighting"] for r in dash)
    summary = {"schema": "a73-drive-report-v1", "session_count": len(sessions), "sessions": sessions,
               "video_total_s": round(sum(s["duration_s"] for s in sessions), 2),
               "video_weighted_fps": round(sum(s["frames"] for s in sessions) / sum(s["duration_s"] for s in sessions), 3),
               "gps_total_span_s": round(sum(s["gps_span_s"] or 0 for s in sessions), 2),
               "gps_total_fixes": sum(s["gps_fixes"] for s in sessions), "gps_usable_25m": sum(s["gps_usable_25m"] for s in sessions),
               "gps_accuracy_le10_pct": round(100 * sum(a <= 10 for a in all_acc) / len(all_acc), 2) if all_acc else None,
               "gps_accuracy_p95_m": round(float(np.percentile(all_acc, 95)), 1) if all_acc else None,
               "distance_km_filtered": round(total_km, 2), "speed_kmh_p50_p95_max": [round(float(np.percentile(all_speeds, q)), 1) for q in (50, 95, 100)],
               "thermal_ge4_est_s": thermal_s, "battery_first_last_pct": [sessions[0]["battery_pct_start_end"][0], sessions[-1]["battery_pct_start_end"][1]],
               "plugged_est_s": round(sum(s["plugged_fraction"] * s["duration_s"] for s in sessions), 1),
               "inter_session_gaps": all_gaps, "manifest_files_verified": len(expected),
               "manifest_bytes_verified": sum(x["bytes"] for x in expected.values()), "label_queue_total": len(queue),
               "label_queue_a73": sum(r["source"] == "A73" for r in queue), "label_queue_dashcam": len(night_queue),
               "priority_segments": len(priority), "dashcam_files": len(dash), "dashcam_lighting": dict(light_counts),
               "dashcam_overlap_status": "time candidate only; no visual landmark match established",
               "limitations": ["Dashcam file clocks and same-drive matches unverified", "Pixel-light classification is heuristic; review contact sheets",
                               "Gyro x is a mount-specific yaw proxy, not calibrated yaw", "PTS gaps are candidates, not proven dropped sensor frames",
                               "Audio peak is high-pass energy, not a verified beep onset", "Stationary speed filter is not perceptual deduplication",
                               "No automatic solid/broken/yellow marking labels or model accuracy claims"]}
    (out / "qc.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Drive 2026-10-04 — QC", "", "Research recording only; not a driving safety system.", "",
             f"- A73: **{len(sessions)}** sessions, **{summary['video_total_s']/3600:.3f} h** video at {summary['video_weighted_fps']} fps; GPS span {summary['gps_total_span_s']/3600:.3f} h / {summary['gps_total_fixes']} fixes.",
             f"- GPS: {summary['gps_accuracy_le10_pct']}% accuracy ≤10 m (p95 {summary['gps_accuracy_p95_m']} m); {summary['gps_usable_25m']} fixes ≤25 m; filtered track **{summary['distance_km_filtered']} km**.",
             f"- Speed GPS p50/p95/max: {summary['speed_kmh_p50_p95_max']} km/h.",
             f"- Thermal ≥4: ~{thermal_s/60:.1f} min (10 s sampling estimate); {sum(s['ingest_overall']=='WARN' for s in sessions)} ingest WARN sessions. Battery first→last {summary['battery_first_last_pct']}%; plugged ~{summary['plugged_est_s']/3600:.2f} h (sample estimate).",
             f"- Video PTS gap candidates: {sum(s['gap_candidates'] or 0 for s in sessions)}; see per-session QC; not a proven frame-drop count.",
             f"- Pull ↔ ingest SHA-256/size manifest match: {len(expected)} files, {summary['manifest_bytes_verified']} bytes. This is PC-to-PC comparison, **not** phone-side verification.",
             f"- Dashcam: {len(dash)} AVI, lighting {dict(light_counts)}; clock/same-drive unverified.",
             f"- Label queue: {len(queue)} frames ({summary['label_queue_a73']} A73, {len(night_queue)} dashcam); {len(priority)} GPS/IMU turn candidates.",
             "", "## Session gaps (video-end → next session-start)", ""]
    lines.extend(f"- {g['after']} → {g['before']}: {g['seconds']:.2f} s" for g in all_gaps)
    lines.extend(["", "## Caveats", ""] + [f"- {x}" for x in summary["limitations"]])
    lines.extend(["", "## Artifacts", "", "`qc.json`, `track_all.geojson`, `map.html`, `dashcam_index.csv`, `priority_segments.csv`, `label_queue.csv`.",
                  "Leaflet/OSM map needs internet for library and tiles. A73 camera calibration does not apply to dashcam.", ""])
    (out / "qc_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("session_count", "video_total_s", "distance_km_filtered", "label_queue_total",
                                             "priority_segments", "dashcam_files", "dashcam_lighting")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
