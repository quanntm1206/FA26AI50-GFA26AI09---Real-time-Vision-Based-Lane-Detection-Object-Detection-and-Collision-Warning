"""Batch A73 safe-gap corridor analysis across sessions (offline research only).

  python scripts/risk/a73_safe_gap_batch.py --sessions-root <dir> --runs-root <dir> --fps-json <json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import importlib.util
import sys

_SG_PATH = Path(__file__).resolve().with_name("a73_safe_gap.py")
_SPEC = importlib.util.spec_from_file_location("a73_safe_gap", _SG_PATH)
_sg = importlib.util.module_from_spec(_SPEC)
sys.modules["a73_safe_gap"] = _sg
_SPEC.loader.exec_module(_sg)
BANDS = _sg.BANDS
band_label = _sg.band_label
empty_band_counts = _sg.empty_band_counts
run_safe_gap = _sg.run

NOTE = "offline research analysis; not a real-vehicle safety system"
RUN_RE = re.compile(r"^(?P<prefix>.+)_par_LaneTeach_(?P<sid>.+)_safegap$")


def discover_sessions(sessions_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for gps in sessions_root.rglob("gps.csv"):
        sid = gps.parent.name
        out[sid] = gps.parent
    return out


def discover_runs(runs_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in runs_root.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if not name.endswith("_safegap"):
            continue
        m = RUN_RE.match(name)
        if not m:
            continue
        out[m.group("sid")] = p
    return out


def find_tracks(run_dir: Path) -> Path | None:
    for name in ("track_range_risk.jsonl", "tracks.jsonl"):
        cand = run_dir / name
        if cand.exists():
            return cand
    matches = list(run_dir.rglob("track_range_risk.jsonl"))
    return matches[0] if matches else None


def find_corridor(run_dir: Path) -> Path | None:
    for name in ("corridor_frames.jsonl", "corridor.jsonl"):
        cand = run_dir / name
        if cand.exists():
            return cand
    matches = list(run_dir.rglob("corridor_frames.jsonl"))
    return matches[0] if matches else None


def plot_pooled_states(pooled: dict, out_path: Path) -> None:
    bands = list(pooled["by_speed_band_kmh"].keys())
    states = ["TOO_CLOSE", "SAFE", "UNCERTAIN", "UNKNOWN"]
    colors = {"TOO_CLOSE": "#c44e52", "SAFE": "#55a868", "UNCERTAIN": "#dd8452", "UNKNOWN": "#8c8c8c"}
    fig, ax = plt.subplots(figsize=(8, 4))
    bottoms = [0.0] * len(bands)
    x = range(len(bands))
    for st in states:
        heights = [pooled["by_speed_band_kmh"][b]["fractions"].get(st, 0.0) for b in bands]
        ax.bar(x, heights, bottom=bottoms, label=st, color=colors[st])
        bottoms = [b + h for b, h in zip(bottoms, heights)]
    ax.set_xticks(list(x))
    ax.set_xticklabels(bands, rotation=30, ha="right")
    ax.set_ylabel("fraction")
    ax.set_title("Pooled safe-gap states by speed band")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def pool_summaries(summaries: list[tuple[str, dict]]) -> dict:
    band_counts = {band_label(lo, hi): empty_band_counts() for lo, hi in BANDS}
    overall = empty_band_counts()
    per_session = []
    for sid, summary in summaries:
        per_session.append({
            "sid": sid,
            "n_frames": summary["n_frames"],
            "overall": summary["overall"],
            "status_note": summary.get("note"),
        })
        for st, n in summary["overall"]["counts"].items():
            overall[st] = overall.get(st, 0) + int(n)
        for band, payload in summary["by_speed_band_kmh"].items():
            if band not in band_counts:
                band_counts[band] = empty_band_counts()
            for st, n in payload["counts"].items():
                band_counts[band][st] = band_counts[band].get(st, 0) + int(n)

    def with_frac(counts: dict) -> dict:
        total = sum(counts.values()) or 1
        return {
            "counts": counts,
            "fractions": {k: round(v / total, 6) for k, v in counts.items()},
            "n": sum(counts.values()),
        }

    return {
        "note": NOTE,
        "n_sessions": len(summaries),
        "overall": with_frac(overall),
        "by_speed_band_kmh": {k: with_frac(v) for k, v in band_counts.items()},
        "per_session": per_session,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions-root", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--fps-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    out = args.out
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    with args.fps_json.open(encoding="utf-8") as f:
        fps_map = json.load(f)

    sessions = discover_sessions(args.sessions_root)
    runs = discover_runs(args.runs_root)
    skipped: list[dict] = []
    summaries: list[tuple[str, dict]] = []

    all_sids = sorted(set(sessions) | set(runs) | set(str(k) for k in fps_map))
    # only sids present in both session and run roots
    for sid in sorted(set(sessions) & set(runs)):
        fps = fps_map.get(sid)
        if fps is None:
            skipped.append({"sid": sid, "reason": "missing_fps"})
            continue
        run_dir = runs[sid]
        tracks = find_tracks(run_dir)
        corridor = find_corridor(run_dir)
        gps = sessions[sid] / "gps.csv"
        if tracks is None:
            skipped.append({"sid": sid, "reason": "missing_tracks"})
            continue
        if corridor is None:
            skipped.append({"sid": sid, "reason": "missing_corridor"})
            continue
        sess_out = out / sid
        summary = run_safe_gap(
            gps,
            tracks,
            None,
            sess_out,
            lead_mode="corridor",
            corridor=corridor,
            video_fps=float(fps),
            calibration_unverified=True,
        )
        summaries.append((sid, summary))

    for sid in sorted(set(sessions) - set(runs)):
        skipped.append({"sid": sid, "reason": "missing_run"})
    for sid in sorted(set(runs) - set(sessions)):
        skipped.append({"sid": sid, "reason": "missing_session"})

    out.mkdir(parents=True, exist_ok=True)
    pooled = pool_summaries(summaries)
    pooled["skipped"] = skipped
    with (out / "pooled_summary.json").open("w", encoding="utf-8") as f:
        json.dump(pooled, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    plot_pooled_states(pooled, out / "pooled_states_by_band.png")
    print(json.dumps({
        "out": str(out),
        "n_sessions": len(summaries),
        "n_skipped": len(skipped),
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
