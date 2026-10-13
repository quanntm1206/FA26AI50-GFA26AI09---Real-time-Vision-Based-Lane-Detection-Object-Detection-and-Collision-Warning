"""Join CARLA capture frames with pipeline tracks into eval episodes (offline research only).

  python scripts/risk/carla_build_eval_input.py --frames frames.jsonl --tracks tracks.jsonl --out episodes.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.safe_gap import select_lead, select_lead_corridor

NOTE = "offline research analysis; not a real-vehicle safety system"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_tracks(path: Path) -> dict[str, list[dict]]:
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for rec in read_jsonl(path):
        fid = rec.get("frame_id")
        if fid is not None:
            by_frame[str(fid)].append(rec)
    return by_frame


def read_corridor(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for rec in read_jsonl(path):
        fid = rec.get("frame_id")
        if fid is not None:
            out[str(fid)] = rec
    return out


def frame_stem(frame_file: str) -> str:
    return Path(frame_file).stem


def build_episodes(
    frames: list[dict],
    tracks_by_frame: dict[str, list[dict]],
    corridor_by_frame: dict[str, dict],
    lead_mode: str,
    latency: float,
) -> list[dict]:
    lat_key = f"sim_gps_speed_mps_L{latency:g}"
    # also accept exact primary field names
    out = []
    for fr in frames:
        stem = frame_stem(str(fr.get("frame_file", "")))
        t_ns = fr.get("timestamp_ns")
        if t_ns is None and fr.get("t_s") is not None:
            t_ns = int(float(fr["t_s"]) * 1e9)
        t_ns = int(t_ns) if t_ns is not None else 0
        records = tracks_by_frame.get(stem, [])
        if lead_mode == "corridor":
            lead, _reasons = select_lead_corridor(records, corridor_by_frame.get(stem), t_ns)
        else:
            lead = select_lead(records, t_ns)

        if lead is None:
            pred_range = None
            pred_sigma = None
        else:
            fused = lead.get("fused") or {}
            pred_range = fused.get("range_longitudinal_m")
            pred_sigma = fused.get("range_sigma_m")

        sim_speed = fr.get("sim_gps_speed_mps")
        if sim_speed is None:
            sim_speed = fr.get(lat_key)
        sim_sigma = fr.get("sim_gps_sigma_mps")

        out.append({
            "episode": fr.get("episode"),
            "t_s": fr.get("t_s"),
            "gt_speed_mps": fr.get("gt_speed_mps"),
            "gt_gap_m": fr.get("gt_gap_m"),
            "sim_gps_speed_mps": sim_speed,
            "sim_gps_sigma_mps": sim_sigma,
            "pred_range_m": pred_range,
            "pred_range_sigma_m": pred_sigma,
            "weather_adverse": bool(fr.get("weather_adverse", False)),
            "note": NOTE,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--corridor", type=Path, default=None)
    ap.add_argument("--lead-mode", choices=("same_lane", "corridor"), default="same_lane")
    ap.add_argument("--latency", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    if args.lead_mode == "corridor" and args.corridor is None:
        raise SystemExit("--corridor is required for --lead-mode corridor")

    frames = read_jsonl(args.frames)
    tracks = read_tracks(args.tracks)
    corridor = read_corridor(args.corridor) if args.corridor else {}
    episodes = build_episodes(frames, tracks, corridor, args.lead_mode, args.latency)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in episodes:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "n": len(episodes)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
