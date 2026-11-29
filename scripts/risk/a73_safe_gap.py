"""Join GPS speed + track range into safe-gap frame assessments (offline research only).

  python scripts/risk/a73_safe_gap.py --gps gps.csv --tracks tracks.jsonl --frames frames.csv --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from adas_baselines.risk.safe_gap import (
    LeadHold,
    SpeedSeries,
    assess,
    load_rule,
    select_lead,
    select_lead_corridor,
    select_lead_hybrid_img,
)

NOTE = "offline research analysis; not a real-vehicle safety system"
BANDS = [(0, 30), (30, 60), (60, 80), (80, 100), (100, float("inf"))]
OUT_FILES = ("safe_gap_frames.csv", "summary.json")
FRAME_ID_RE = re.compile(r"^LaneTeach_\d{8}_\d{6}_(\d{6})$")

CSV_FIELDS = [
    "frame_id", "video_ms", "speed_kmh", "speed_sigma_kmh", "lead_track_id",
    "range_m", "range_sigma_m", "state", "required_gap_m", "margin_m", "rule_id",
    "reason_codes", "lead_mode", "lead_reason_codes",
]


def band_label(lo: float, hi: float) -> str:
    if hi == float("inf"):
        return f"[{int(lo)},inf)"
    return f"[{int(lo)},{int(hi)})"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tracks(path: Path) -> dict[str, list[dict]]:
    by_frame: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fid = rec.get("frame_id")
            if fid is None:
                continue
            by_frame[str(fid)].append(rec)
    return by_frame


def read_corridor(path: Path) -> dict[str, dict]:
    by_frame: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fid = rec.get("frame_id")
            if fid is None:
                continue
            by_frame[str(fid)] = rec
    return by_frame


def read_frames(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def frame_index_from_id(frame_id: str) -> int | None:
    m = FRAME_ID_RE.match(frame_id)
    if not m:
        parts = frame_id.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1])
        return None
    return int(m.group(1))


def build_frames_from_sources(
    by_frame: dict[str, list[dict]],
    corridor_by_frame: dict[str, dict],
    video_fps: float,
) -> list[dict]:
    ids = set(by_frame) | set(corridor_by_frame)
    rows: list[dict] = []
    for fid in sorted(ids):
        idx = frame_index_from_id(fid)
        if idx is None:
            continue
        video_ms = idx / video_fps * 1000.0
        t_ns = None
        if fid in by_frame and by_frame[fid]:
            t_ns = by_frame[fid][0].get("timestamp_ns")
        if t_ns is None and fid in corridor_by_frame:
            t_ns = corridor_by_frame[fid].get("timestamp_ns")
        if t_ns is None:
            continue
        rows.append({"frame_id": fid, "video_ms": str(video_ms), "timestamp_ns": str(t_ns)})
    return rows


def empty_band_counts() -> dict:
    states = ["TOO_CLOSE", "SAFE", "UNCERTAIN", "UNKNOWN"]
    return {s: 0 for s in states}


def run(
    gps: Path,
    tracks: Path,
    frames: Path | None,
    out: Path,
    adverse: bool = False,
    lead_mode: str = "same_lane",
    corridor: Path | None = None,
    video_fps: float | None = None,
    calibration_unverified: bool = False,
    lane_frames: Path | None = None,
    track_frames: Path | None = None,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
    lead_hold_s: float = 0.0,
) -> dict:
    for name in OUT_FILES:
        if (out / name).exists():
            raise SystemExit(f"refusing to overwrite {out / name}")
    out.mkdir(parents=True, exist_ok=True)
    rule_path = Path(__file__).resolve().parents[2] / "configs" / "risk" / "safe_gap_rule_v1.json"
    rule = load_rule(rule_path)
    series = SpeedSeries.from_gps_csv(gps)
    by_frame = read_tracks(tracks)
    corridor_by_frame: dict[str, dict] = {}
    lane_by_frame: dict[str, dict] = {}
    track_frame_by_frame: dict[str, dict] = {}
    if lead_mode == "corridor":
        if corridor is None:
            raise SystemExit("--corridor is required for --lead-mode corridor")
        corridor_by_frame = read_corridor(corridor)
    elif lead_mode == "hybrid_img":
        if lane_frames is None or track_frames is None:
            raise SystemExit("--lane-frames and --track-frames are required for --lead-mode hybrid_img")
        if corridor is not None:
            corridor_by_frame = read_corridor(corridor)
        lane_by_frame = read_corridor(lane_frames)
        track_frame_by_frame = read_corridor(track_frames)

    if frames is None:
        if video_fps is None:
            raise SystemExit("--video-fps is required when --frames is omitted")
        frame_rows = build_frames_from_sources(by_frame, corridor_by_frame, float(video_fps))
    else:
        frame_rows = read_frames(frames)

    rows_out = []
    band_stats = {band_label(lo, hi): empty_band_counts() for lo, hi in BANDS}
    overall = empty_band_counts()
    holder = LeadHold(hold_s=float(lead_hold_s)) if float(lead_hold_s) > 0.0 else None

    def _frame_time_key(fr: dict):
        try:
            return (float(fr.get("video_ms", 0.0)), int(float(fr.get("timestamp_ns", 0))))
        except (TypeError, ValueError):
            return (float("inf"), 0)

    for fr in sorted(frame_rows, key=_frame_time_key):
        frame_id = fr.get("frame_id", "")
        try:
            video_ms = float(fr["video_ms"])
            t_ns = int(float(fr["timestamp_ns"]))
        except (KeyError, TypeError, ValueError):
            continue
        sp = series.at(video_ms)
        speed_mps = sp[0] if sp else None
        speed_sigma = sp[1] if sp else None
        lead_reasons: list[str] = []
        records = by_frame.get(str(frame_id), [])
        if lead_mode == "corridor":
            lead, lead_reasons = select_lead_corridor(
                records,
                corridor_by_frame.get(str(frame_id)),
                t_ns,
            )
        elif lead_mode == "hybrid_img":
            lead, lead_reasons = select_lead_hybrid_img(
                records,
                corridor_by_frame.get(str(frame_id)),
                track_frame_by_frame.get(str(frame_id)),
                lane_by_frame.get(str(frame_id)),
                t_ns,
                margin_frac=margin_frac,
                corridor_max_m=corridor_max_m,
            )
        else:
            lead = select_lead(records, t_ns)
        if holder is not None:
            lead, hold_reasons = holder.update(lead, records, t_ns)
            if lead_reasons:
                lead_reasons = list(lead_reasons) + [r for r in hold_reasons if r not in lead_reasons]
            else:
                lead_reasons = list(hold_reasons)
        if lead is None:
            range_m = None
            range_sigma = None
            lead_id = ""
        else:
            fused = lead.get("fused") or {}
            range_m = fused.get("range_longitudinal_m")
            range_sigma = fused.get("range_sigma_m")
            lead_id = lead.get("track_id", "")
        result = assess(range_m, range_sigma, speed_mps, speed_sigma, rule, adverse=adverse)
        reason_codes = list(result["reason_codes"])
        if calibration_unverified:
            reason_codes.append("CALIBRATION_UNVERIFIED")
        state = result["state"]
        overall[state] = overall.get(state, 0) + 1
        speed_kmh = None if speed_mps is None else speed_mps * 3.6
        if speed_kmh is not None:
            for lo, hi in BANDS:
                if lo <= speed_kmh < hi:
                    band_stats[band_label(lo, hi)][state] += 1
                    break
        rows_out.append({
            "frame_id": frame_id,
            "video_ms": video_ms,
            "speed_kmh": None if speed_kmh is None else round(speed_kmh, 4),
            "speed_sigma_kmh": None if speed_sigma is None else round(speed_sigma * 3.6, 4),
            "lead_track_id": lead_id,
            "range_m": result["range_m"],
            "range_sigma_m": range_sigma,
            "state": state,
            "required_gap_m": result["required_gap_m"],
            "margin_m": result["margin_m"],
            "rule_id": result["rule_id"],
            "reason_codes": ";".join(reason_codes),
            "lead_mode": lead_mode,
            "lead_reason_codes": ";".join(lead_reasons),
        })

    n = len(rows_out)

    def with_frac(counts: dict) -> dict:
        total = sum(counts.values()) or 1
        return {"counts": counts, "fractions": {k: round(v / total, 6) for k, v in counts.items()}, "n": sum(counts.values())}

    summary = {
        "note": NOTE,
        "adverse": adverse,
        "lead_mode": lead_mode,
        "calibration_verified": not calibration_unverified,
        "rule_sha256": sha256_file(rule_path),
        "n_frames": n,
        "overall": with_frac(overall),
        "by_speed_band_kmh": {k: with_frac(v) for k, v in band_stats.items()},
    }
    with (out / "safe_gap_frames.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gps", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--frames", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adverse", action="store_true")
    ap.add_argument("--lead-mode", choices=("same_lane", "corridor", "hybrid_img"), default="same_lane")
    ap.add_argument("--lead-hold-s", type=float, default=0.0,
                    help="sticky lead hold seconds (0=off)")
    ap.add_argument("--corridor", type=Path, default=None)
    ap.add_argument("--lane-frames", type=Path, default=None)
    ap.add_argument("--track-frames", type=Path, default=None)
    ap.add_argument("--margin-frac", type=float, default=0.0)
    ap.add_argument("--corridor-max-m", type=float, default=40.0)
    ap.add_argument("--video-fps", type=float, default=None)
    ap.add_argument("--calibration-unverified", action="store_true")
    args = ap.parse_args(argv)
    if args.lead_mode == "corridor" and args.corridor is None:
        raise SystemExit("--corridor is required for --lead-mode corridor")
    if args.lead_mode == "hybrid_img" and (args.lane_frames is None or args.track_frames is None):
        raise SystemExit("--lane-frames and --track-frames are required for --lead-mode hybrid_img")
    if args.frames is None and args.video_fps is None:
        raise SystemExit("--video-fps is required when --frames is omitted")
    summary = run(
        args.gps,
        args.tracks,
        args.frames,
        args.out,
        adverse=args.adverse,
        lead_mode=args.lead_mode,
        corridor=args.corridor,
        video_fps=args.video_fps,
        calibration_unverified=args.calibration_unverified,
        lane_frames=args.lane_frames,
        track_frames=args.track_frames,
        margin_frac=args.margin_frac,
        corridor_max_m=args.corridor_max_m,
        lead_hold_s=args.lead_hold_s,
    )
    print(json.dumps({"out": str(args.out), "n_frames": summary["n_frames"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
