"""Join CARLA capture frames with pipeline tracks into eval episodes (offline research only).

  python scripts/risk/carla_build_eval_input.py --frames frames.jsonl --tracks tracks.jsonl --out episodes.jsonl

Perception runs use frame_id = "<images_dir_name>_<i:06d>" (0-based name-sorted index).
Capture writes the same as frame_id = "<episode>_<NNNNNN>" with frames under frames/<episode>/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, TextIO

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.safe_gap import (
    LeadHold,
    select_lead,
    select_lead_corridor,
    select_lead_hybrid,
    select_lead_hybrid_img,
)

NOTE = "offline research analysis; not a real-vehicle safety system"

TRACK_BASENAMES = ("track_range_risk.jsonl", "track_range_risk.jsonl.gz")
CORRIDOR_BASENAMES = ("corridor_frames.jsonl", "corridor_frames.jsonl.gz")
LANE_BASENAMES = ("lane_frames.jsonl", "lane_frames.jsonl.gz")
TRACK_FRAME_BASENAMES = ("track_frames.jsonl", "track_frames.jsonl.gz")


def _open_text(path: Path) -> TextIO:
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with _open_text(path) as f:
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


def resolve_frame_id(fr: dict) -> str:
    """Join key: capture ``frame_id`` = "<episode>_<NNNNNN>" (matches perception --images)."""
    fid = fr.get("frame_id")
    if fid is not None and str(fid) != "":
        return str(fid)
    episode = fr.get("episode")
    ff = Path(str(fr.get("frame_file", "")))
    # frames/<episode>/<NNNNNN>.jpg → episode_NNNNNN
    if episode is not None and ff.parent.name not in ("", ".", "frames"):
        return f"{episode}_{ff.stem}"
    return ff.stem


def merge_tracks(paths: Iterable[Path]) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    for path in paths:
        by_frame = read_tracks(path)
        for fid, recs in by_frame.items():
            if fid in merged:
                raise SystemExit(f"duplicate frame_id across inputs: {fid}")
            merged[fid] = recs
    return merged


def merge_corridor(paths: Iterable[Path]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for path in paths:
        by_frame = read_corridor(path)
        for fid, rec in by_frame.items():
            if fid in merged:
                raise SystemExit(f"duplicate frame_id across inputs: {fid}")
            merged[fid] = rec
    return merged



def merge_frame_index(paths: Iterable[Path]) -> dict[str, dict]:
    """Merge lane_frames / track_frames style files keyed by frame_id."""
    return merge_corridor(paths)


def discover_run_files(root: Path, basenames: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for base in basenames:
        found.extend(p for p in root.rglob(base) if p.is_file())
    return sorted(set(found))


def build_episodes(
    frames: list[dict],
    tracks_by_frame: dict[str, list[dict]],
    corridor_by_frame: dict[str, dict],
    lead_mode: str,
    latency: float,
    range_offset_m: float = 0.0,
    speed_source: str = "zoh",
    fusion_by_frame: dict[str, dict] | None = None,
    track_frame_by_frame: dict[str, dict] | None = None,
    lane_frame_by_frame: dict[str, dict] | None = None,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
    lead_hold_s: float = 0.0,
) -> list[dict]:
    """range_offset_m: subtracted from the pipeline range (camera-referenced) to put it on the GT reference (ego front bumper).
    Staleness is judged on the perception runtime clock: t_ns = newest record timestamp of that frame (the runtime clock is
    independent of the simulator clock t_s)."""
    lat_key = f"sim_gps_speed_mps_L{latency:g}"
    out = []
    holders: dict[str, LeadHold] = {}
    use_hold = float(lead_hold_s) > 0.0

    def _frame_sort_key(fr: dict):
        t_s = fr.get("t_s")
        try:
            t_s_f = float(t_s) if t_s is not None else float("inf")
        except (TypeError, ValueError):
            t_s_f = float("inf")
        ts = fr.get("timestamp_ns")
        try:
            ts_i = int(ts) if ts is not None else 0
        except (TypeError, ValueError):
            ts_i = 0
        return (t_s_f, ts_i, resolve_frame_id(fr))

    # Process each episode in time order with its own LeadHold; emit in that order.
    by_episode: dict[str, list[dict]] = defaultdict(list)
    episode_order: list[str] = []
    for fr in frames:
        ep = str(fr.get("episode") or "")
        if ep not in by_episode:
            episode_order.append(ep)
        by_episode[ep].append(fr)

    ordered_frames: list[dict] = []
    for ep in episode_order:
        ordered_frames.extend(sorted(by_episode[ep], key=_frame_sort_key))

    for fr in ordered_frames:
        fid = resolve_frame_id(fr)
        t_ns = fr.get("timestamp_ns")
        if t_ns is None and fr.get("t_s") is not None:
            t_ns = int(float(fr["t_s"]) * 1e9)
        t_ns = int(t_ns) if t_ns is not None else 0
        records = tracks_by_frame.get(fid, [])
        if records:
            t_ns = max(int(r.get("timestamp_ns", 0)) for r in records)
        tf = (track_frame_by_frame or {}).get(fid)
        lf = (lane_frame_by_frame or {}).get(fid)
        if lead_mode == "corridor":
            lead, _reasons = select_lead_corridor(records, corridor_by_frame.get(fid), t_ns)
        elif lead_mode == "hybrid":
            lead, _reasons = select_lead_hybrid(records, corridor_by_frame.get(fid), t_ns)
        elif lead_mode == "hybrid_img":
            lead, _reasons = select_lead_hybrid_img(
                records,
                corridor_by_frame.get(fid),
                tf,
                lf,
                t_ns,
                margin_frac=margin_frac,
                corridor_max_m=corridor_max_m,
            )
        else:
            lead = select_lead(records, t_ns)

        if use_hold:
            ep = str(fr.get("episode") or "")
            holder = holders.get(ep)
            if holder is None:
                holder = LeadHold(hold_s=float(lead_hold_s))
                holders[ep] = holder
            lead, _ = holder.update(lead, records, t_ns)

        if lead is None:
            pred_range = None
            pred_sigma = None
        else:
            fused = lead.get("fused") or {}
            pred_range = fused.get("range_longitudinal_m")
            if pred_range is not None:
                pred_range = float(pred_range) - range_offset_m
            pred_sigma = fused.get("range_sigma_m")

        if speed_source == "fused":
            # fused speed at requested latency; sigma documented as 0.1 m/s for fused source
            frow = (fusion_by_frame or {}).get(fid, {})
            fkey = f"fused_speed_mps_L{latency:g}"
            sim_speed = frow.get(fkey)
            sim_sigma = 0.1
        else:
            sim_speed = fr.get(lat_key) if lat_key in fr else fr.get("sim_gps_speed_mps")  # requested latency first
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
            # additive (validation v1): identify the selected lead so per-cue / phone-replica ranges can be joined
            "frame_id": fid,
            "lead_track_id": None if lead is None else lead.get("track_id"),
            "lead_class": None if lead is None else lead.get("broad_class"),
            "lead_size_cue_m": None if lead is None else ((lead.get("cues") or {}).get("size") or {}).get("value_m"),
            "note": NOTE,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument(
        "--tracks",
        type=Path,
        action="append",
        default=None,
        help="track_range_risk.jsonl[.gz]; may be repeated (one per episode run)",
    )
    ap.add_argument(
        "--corridor",
        type=Path,
        action="append",
        default=None,
        help="corridor_frames.jsonl[.gz]; may be repeated",
    )
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="search recursively for track_range_risk.jsonl[.gz] and corridor_frames.jsonl[.gz]",
    )
    ap.add_argument("--lead-mode", choices=("same_lane", "corridor", "hybrid", "hybrid_img"), default="same_lane")
    ap.add_argument("--margin-frac", type=float, default=0.0,
                    help="image-lane lateral margin as fraction of ego width (hybrid_img)")
    ap.add_argument("--corridor-max-m", type=float, default=40.0,
                    help="max range for corridor fallback in hybrid_img")
    ap.add_argument("--lead-hold-s", type=float, default=0.0,
                    help="sticky lead hold seconds (0=off)")
    ap.add_argument(
        "--lane-frames",
        type=Path,
        action="append",
        default=None,
        help="lane_frames.jsonl[.gz]; may be repeated (hybrid_img)",
    )
    ap.add_argument(
        "--track-frames",
        type=Path,
        action="append",
        default=None,
        help="track_frames.jsonl[.gz]; may be repeated (hybrid_img)",
    )
    ap.add_argument("--latency", type=float, default=0.5)
    ap.add_argument("--range-offset-m", type=float, default=0.0,
                    help="subtract from pipeline range (camera -> ego front bumper offset)")
    ap.add_argument("--speed-source", choices=("zoh", "fused"), default="zoh",
                    help="zoh=capture GPS hold (default); fused=Kalman fusion rows")
    ap.add_argument("--fusion-rows", type=Path, default=None,
                    help="apply-mode jsonl from carla_speed_fusion.py (required for --speed-source fused)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    track_paths: list[Path]
    corridor_paths: list[Path]
    if args.runs_root is not None:
        track_paths = discover_run_files(args.runs_root, TRACK_BASENAMES)
        corridor_paths = discover_run_files(args.runs_root, CORRIDOR_BASENAMES)
        lane_paths = discover_run_files(args.runs_root, LANE_BASENAMES)
        track_frame_paths = discover_run_files(args.runs_root, TRACK_FRAME_BASENAMES)
        if args.tracks:
            track_paths = list(args.tracks) + track_paths
        if args.corridor:
            corridor_paths = list(args.corridor) + corridor_paths
        if args.lane_frames:
            lane_paths = list(args.lane_frames) + lane_paths
        if args.track_frames:
            track_frame_paths = list(args.track_frames) + track_frame_paths
    else:
        if not args.tracks:
            raise SystemExit("--tracks or --runs-root is required")
        track_paths = list(args.tracks)
        corridor_paths = list(args.corridor) if args.corridor else []
        lane_paths = list(args.lane_frames) if args.lane_frames else []
        track_frame_paths = list(args.track_frames) if args.track_frames else []

    if args.lead_mode in ("corridor", "hybrid") and not corridor_paths:
        raise SystemExit(
            f"--corridor (or corridor files under --runs-root) is required for --lead-mode {args.lead_mode}"
        )
    if args.lead_mode == "hybrid_img" and (not lane_paths or not track_frame_paths):
        raise SystemExit(
            "--lane-frames and --track-frames (or files under --runs-root) are required for --lead-mode hybrid_img"
        )

    frames = read_jsonl(args.frames)
    tracks = merge_tracks(track_paths)
    corridor = merge_corridor(corridor_paths) if corridor_paths else {}
    lane_by_frame = merge_frame_index(lane_paths) if lane_paths else {}
    track_frame_by_frame = merge_frame_index(track_frame_paths) if track_frame_paths else {}
    fusion_by_frame: dict[str, dict] = {}
    if args.speed_source == "fused":
        if args.fusion_rows is None:
            raise SystemExit("--fusion-rows is required when --speed-source fused")
        for row in read_jsonl(args.fusion_rows):
            fid = row.get("frame_id")
            if fid is not None:
                fusion_by_frame[str(fid)] = row
    episodes = build_episodes(
        frames, tracks, corridor, args.lead_mode, args.latency, args.range_offset_m,
        speed_source=args.speed_source, fusion_by_frame=fusion_by_frame,
        track_frame_by_frame=track_frame_by_frame, lane_frame_by_frame=lane_by_frame,
        margin_frac=args.margin_frac, corridor_max_m=args.corridor_max_m,
        lead_hold_s=args.lead_hold_s,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in episodes:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "n": len(episodes)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
