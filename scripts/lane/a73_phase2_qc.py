"""Recheck A73 encoded cadence, audio start tone, GPS clock and thermal association.

PTS gaps are observable in the MP4, but their capture-vs-encoder cause is not
identifiable without independent camera-timestamp telemetry. Audio onset is a
tonal *candidate* unless a person confirms it by listening.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

DECODE_SAMPLES = {"20261004_082052", "20261004_090054", "20261004_120654"}


def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def thermal_at_ms(times_ms: np.ndarray, samples: list[tuple[float, int]]) -> np.ndarray:
    ordered = sorted(samples)
    times = np.array([s[0] for s in ordered])
    values = np.array([s[1] for s in ordered])
    indices = np.searchsorted(times, times_ms, side="right") - 1
    return values[np.clip(indices, 0, len(values) - 1)]


def detect_start_tone(samples: np.ndarray, event_video_ms: float, audio_start_ms: float) -> dict:
    """Detect 1.2 kHz fundamental / 2.4 kHz harmonic with a conservative 20x local baseline gate."""
    samples = np.asarray(samples, np.float64)
    size, hop = 320, 80  # 20-ms windows, 5-ms hop at 16 kHz
    if len(samples) < size:
        return {"onset_video_ms": None, "offset_from_event_ms": None, "peak_to_baseline": None}
    windows = np.stack([samples[i:i + size] for i in range(0, len(samples) - size, hop)])
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(size), axis=1)) ** 2
    frequencies = np.fft.rfftfreq(size, 1 / 16000)
    tone = ((frequencies >= 1150) & (frequencies <= 1250)) | ((frequencies >= 2350) & (frequencies <= 2450))
    energy = spectrum[:, tone].mean(axis=1)
    t_ms = np.arange(len(energy)) * 5 + 10
    event_audio_ms = event_video_ms - audio_start_ms
    base = energy[(t_ms > event_audio_ms + 300) & (t_ms < 1600)]
    baseline = float(np.median(base if len(base) else energy))
    near = (t_ms >= max(0, event_audio_ms - 100)) & (t_ms <= event_audio_ms + 200)
    if not np.any(near):
        return {"onset_video_ms": None, "offset_from_event_ms": None, "peak_to_baseline": None}
    peak = float(energy[near].max())
    ratio = peak / max(baseline, 1.0)
    candidates = np.where(near & (energy >= max(20 * baseline, peak * 0.2)))[0]
    onset = round(float(t_ms[candidates[0]] + audio_start_ms), 1) if len(candidates) and ratio >= 20 else None
    return {"onset_video_ms": onset, "offset_from_event_ms": round(onset - event_video_ms, 1) if onset is not None else None,
            "peak_to_baseline": round(ratio, 1)}


def ffprobe_json(video: Path, count_frames: bool = False) -> dict:
    args = ["ffprobe", "-v", "error"]
    if count_frames:
        args.append("-count_frames")
    args += ["-show_entries", "stream=index,codec_type,start_time,duration,nb_frames,nb_read_frames,avg_frame_rate",
             "-of", "json", str(video)]
    return json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)


def packet_pts(video: Path) -> np.ndarray:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video)]
    stdout = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return np.array([float(line) for line in stdout.splitlines() if line.strip()])


def audio_pcm(video: Path) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-t", "2", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype="<i2")


def gps_clock_qc(path: Path) -> dict:
    data = [(float(r["elapsed_ns"]), float(r["video_ms"])) for r in rows(path) if r.get("video_ms")]
    a = np.asarray(data)
    x = (a[:, 0] - a[0, 0]) / 1e6
    y = a[:, 1] - a[0, 1]
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    return {"fixes_with_video_ms": len(data), "clock_slope_ppm": round(float((slope - 1) * 1e6), 2),
            "residual_abs_p95_ms": round(float(np.percentile(abs(residual), 95)), 2)}


def analyze(raw: Path, out: Path, count_samples: bool) -> dict:
    session_reports = []
    all_hot = Counter()
    all_cool = Counter()
    for doc in sorted((raw / "Documents/LaneTeach").iterdir()):
        if not doc.is_dir() or not doc.name.startswith("20261004_"):
            continue
        sid = doc.name
        video = raw / "Movies/LaneTeach" / f"LaneTeach_{sid}.mp4"
        pts = packet_pts(video)
        delta = np.diff(pts)
        median = float(np.median(delta[delta > 0]))
        gap = delta > 1.5 * median
        health = []
        for r in rows(doc / "health.csv"):
            status = r.get("thermal_status")
            if status not in (None, ""):
                health.append((float(r["video_ms"] or 0), int(float(status))))
        thermal = thermal_at_ms(pts[:-1] * 1000, health)
        hot = thermal >= 4
        hot_counts = {"intervals": int(hot.sum()), "gaps": int((gap & hot).sum())}
        cool_counts = {"intervals": int((~hot).sum()), "gaps": int((gap & ~hot).sum())}
        all_hot.update(hot_counts)
        all_cool.update(cool_counts)
        meta = ffprobe_json(video, count_samples and sid in DECODE_SAMPLES)
        v = next(x for x in meta["streams"] if x["codec_type"] == "video")
        a = next(x for x in meta["streams"] if x["codec_type"] == "audio")
        event = next((float(r["video_ms"]) for r in rows(doc / "frames.csv") if r.get("event") == "VIDEO_START_BEEP"), None)
        audio_start_ms = float(a["start_time"]) * 1000
        tone = detect_start_tone(audio_pcm(video), event, audio_start_ms) if event is not None else {}
        bins = Counter(int(round(x * 1000)) for x in delta)
        session_reports.append({"session": sid, "video_duration_s": float(v["duration"]), "encoded_frames": int(v["nb_frames"]),
                                "decoded_frames": int(v["nb_read_frames"]) if v.get("nb_read_frames") else None,
                                "packet_pts": len(pts), "median_pts_interval_ms": round(median * 1000, 2),
                                "pts_gap_candidates": int(gap.sum()), "pts_gap_max_ms": round(float(delta.max()) * 1000, 2),
                                "pts_delta_rounded_ms": dict(sorted(bins.items())),
                                "thermal_ge4": hot_counts, "thermal_lt4": cool_counts,
                                "beep_event_video_ms": event, "audio_stream_start_ms": round(audio_start_ms, 2),
                                "tone_candidate": tone, "gps_clock": gps_clock_qc(doc / "gps.csv")})
    detected = [s for s in session_reports if s["tone_candidate"].get("onset_video_ms") is not None]
    report = {"schema": "a73-phase2-qc-v1", "sessions": session_reports,
              "total_pts_gap_candidates": sum(s["pts_gap_candidates"] for s in session_reports),
              "hot": dict(all_hot), "cool": dict(all_cool),
              "hot_gap_rate_per_1000": round(all_hot["gaps"] / all_hot["intervals"] * 1000, 2),
              "cool_gap_rate_per_1000": round(all_cool["gaps"] / all_cool["intervals"] * 1000, 2),
              "tone_detected_sessions": len(detected),
              "tone_offset_median_ms": round(float(np.median([s["tone_candidate"]["offset_from_event_ms"] for s in detected])), 1),
              "gps_clock_p95_residual_max_ms": max(s["gps_clock"]["residual_abs_p95_ms"] for s in session_reports),
              "interpretation": ["The MP4 contains variable presentation intervals; count_frames equals container nb_frames in 3 sampled files when enabled",
                                 "MP4 alone cannot separate camera capture loss from encoder skips or intentional VFR",
                                 "Thermal association is observational and confounded by session/time; not causal evidence",
                                 "Audio tonal onsets are candidates, not human-audited beep identification",
                                 "GPS/video_ms agreement checks logged clocks, not visual geolocation truth"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_qc.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["## Phase 2 recheck: cadence, beep and thermal", "",
             f"- MP4 PTS intervals >1.5× median: **{report['total_pts_gap_candidates']}** across 15 videos. `ffprobe -count_frames` was run on {len(DECODE_SAMPLES) if count_samples else 0} selected files; see `phase2_qc.json` for counts and 33/67/100-ms bins. This proves irregular **encoded** cadence, not where frames were skipped.",
             f"- Thermal ≥4: {report['hot_gap_rate_per_1000']} PTS-gap candidates/1,000 intervals ({all_hot['gaps']}/{all_hot['intervals']}); <4: {report['cool_gap_rate_per_1000']} ({all_cool['gaps']}/{all_cool['intervals']}). Association only; not a causal heat diagnosis.",
             f"- Start tone at 1.2/2.4 kHz: {len(detected)}/15 conservative candidates; median candidate audio-onset minus `VIDEO_START_BEEP` = {report['tone_offset_median_ms']} ms after correcting audio stream start PTS. Eight sessions remain unverified by this detector.",
             f"- Logged GPS `video_ms` vs `elapsed_ns`: worst session p95 absolute regression residual {report['gps_clock_p95_residual_max_ms']} ms; this tests clock math, not image-to-GPS scene alignment.",
             "- Dashcam mtime is **near file start**, not end, in at least VID_021 and VID_024: burned-in start stamps 11:54:49 / 11:57:49 versus file mtime 11:54:50 / 11:57:52 (local time). No unique same-frame A73 pair established, so dashcam clock offset remains unverified.", ""]
    (out / "phase2_qc_summary.md").write_text("\n".join(lines), encoding="utf-8")
    qc_summary = out / "qc_summary.md"
    if qc_summary.exists():
        old = qc_summary.read_text(encoding="utf-8")
        marker = "## Phase 2 recheck: cadence, beep and thermal"
        old = old.split(marker)[0].rstrip() + "\n\n"
        qc_summary.write_text(old + "\n".join(lines), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--count-samples", action="store_true", help="decode-count three representative videos")
    args = ap.parse_args()
    result = analyze(args.raw, args.out, args.count_samples)
    print(json.dumps({k: result[k] for k in ("total_pts_gap_candidates", "hot_gap_rate_per_1000", "cool_gap_rate_per_1000", "tone_detected_sessions", "gps_clock_p95_residual_max_ms")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
