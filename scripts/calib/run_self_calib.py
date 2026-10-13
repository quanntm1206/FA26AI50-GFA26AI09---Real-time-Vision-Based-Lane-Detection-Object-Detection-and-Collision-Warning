#!/usr/bin/env python3
"""Offline A73 self-calibration + holdout cross-cue validation.

Writes per-session calibrated profiles, sidecar v2, validation.json, summary.md,
and charts (width vs distance, ln-ratio histogram). Does not claim surveyed accuracy.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.calib.self_calib import (  # noqa: E402
    LANE_WIDTH_PRIOR_M,
    SELF_CALIB_METHOD,
    self_calibrate,
)
from adas_baselines.calib.validate import (  # noqa: E402
    VALIDATED_METHOD,
    load_validation_gates,
    validate_calibration,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".jsonl.gz") else open
    mode = "rt"
    with opener(path, mode, encoding="utf-8") as fh:  # type: ignore[arg-type]
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _find_run_jsonl(runs_root: Path, session: str, name: str) -> Path | None:
    """Locate runtime/parallel/<name>.jsonl(.gz) under a session run dir."""
    candidates = [
        runs_root / session / "runtime" / "parallel" / f"{name}.jsonl.gz",
        runs_root / session / "runtime" / "parallel" / f"{name}.jsonl",
        runs_root / session / f"{name}.jsonl.gz",
        runs_root / session / f"{name}.jsonl",
    ]
    # pipeline run dirs are named "<utc>_par_LaneTeach_<session>_<tag>" (Khang run_parallel.py)
    for run_dir in sorted(runs_root.glob(f"*{session}*"), reverse=True):
        if run_dir.is_dir():
            candidates.extend(
                [
                    run_dir / "runtime" / "parallel" / f"{name}.jsonl.gz",
                    run_dir / "runtime" / "parallel" / f"{name}.jsonl",
                    # runs salvaged after the inverted-box runtime-contract failure keep rows in runtime.partial
                    run_dir / "runtime.partial" / "parallel" / f"{name}.jsonl.gz",
                    run_dir / "runtime.partial" / "parallel" / f"{name}.jsonl",
                ]
            )
    # also search one level of run-* dirs
    if (runs_root / session).is_dir():
        for child in sorted((runs_root / session).iterdir()):
            if child.is_dir():
                candidates.extend(
                    [
                        child / "runtime" / "parallel" / f"{name}.jsonl.gz",
                        child / "runtime" / "parallel" / f"{name}.jsonl",
                    ]
                )
    for c in candidates:
        if c.is_file():
            return c
    # glob fallback
    matches = list(runs_root.glob(f"**/{session}/**/runtime/parallel/{name}.jsonl*"))
    return matches[0] if matches else None


def _load_imu_with_speed(session_dir: Path) -> list[dict[str, Any]]:
    imu_path = session_dir / "imu.csv"
    frames_path = session_dir / "frames.csv"
    if not imu_path.is_file():
        return []
    speeds: list[tuple[int, float]] = []
    if frames_path.is_file():
        with frames_path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    t = int(float(row.get("elapsed_ns") or row.get("video_ms") or 0))
                    sp = float(row["speed_mps"])
                except (KeyError, TypeError, ValueError):
                    continue
                speeds.append((t, sp))
        speeds.sort()

    def speed_at(t_ns: int) -> float:
        if not speeds:
            return 0.0
        # nearest
        best = min(speeds, key=lambda s: abs(s[0] - t_ns))
        return float(best[1])

    rows: list[dict[str, Any]] = []
    with imu_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                t = int(float(row["elapsed_ns"]))
                item = {
                    "elapsed_ns": t,
                    "sensor": row.get("sensor", "accel"),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "speed_mps": speed_at(t),
                }
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(item)
    return rows


def _load_profile(profiles_in: Path, session: str) -> dict[str, Any]:
    for name in (f"{session}.json", f"a73_{session}.json"):
        p = profiles_in / name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    matches = list(profiles_in.glob(f"*{session}*.json"))
    matches = [m for m in matches if not m.name.endswith(".calibration.json")]
    if not matches:
        raise FileNotFoundError(f"no profile for session {session} in {profiles_in}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _plot_width_vs_distance(lane_rows: list[dict], profile: dict, out_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from adas_baselines.calib.self_calib import (
        _project_side,
        _side_points,
        _width_at,
        profile_from_dict,
    )

    prof = profile_from_dict(profile)
    xs = np.linspace(8, 40, 17)
    series: list[np.ndarray] = []
    for row in lane_rows[:200]:
        left_px = _side_points(row, "ego_left", 0.5)
        right_px = _side_points(row, "ego_right", 0.5)
        if left_px is None or right_px is None:
            continue
        left = _project_side(left_px, prof)
        right = _project_side(right_px, prof)
        ws = []
        for x in xs:
            w = _width_at(left, right, float(x))
            ws.append(w if w is not None else float("nan"))
        series.append(np.asarray(ws, dtype=np.float64))
    if not series:
        return
    arr = np.vstack(series)
    med = np.nanmedian(arr, axis=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, med, label="median ego width")
    ax.axhline(3.75, color="gray", ls="--", label="prior 3.75 m")
    ax.set_xlabel("distance x (m)")
    ax.set_ylabel("ego lane width (m)")
    ax.set_title("Width vs distance")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _plot_ln_hist(ln_ratios: list[float], out_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not ln_ratios:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(ln_ratios, bins=40, color="steelblue", edgecolor="white")
    ax.axvline(0.10, color="orange", ls="--", label="median gate 0.10")
    ax.axvline(0.30, color="red", ls="--", label="p90 gate 0.30")
    ax.set_xlabel("|ln(r_ground / r_size)|")
    ax.set_ylabel("count")
    ax.set_title("V1 range agreement")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _mount_group(session: str) -> str:
    # sidecar note: one mount until 10:20, re-mounted from 10:59
    try:
        hhmm = int(session[9:13]) if len(session) >= 13 else -1
    except ValueError:
        return "unknown"
    if hhmm <= 1020:
        return "mount_a"
    if hhmm >= 1059:
        return "mount_b"
    return "mount_transition"


def process_session(
    session: str,
    *,
    sessions_root: Path,
    runs_root: Path,
    profiles_in: Path,
    out_dir: Path,
    split: str,
    gates: dict[str, Any],
) -> dict[str, Any]:
    profile0 = _load_profile(profiles_in, session)
    lane_path = _find_run_jsonl(runs_root, session, "lane_frames")
    if lane_path is None:
        raise FileNotFoundError(f"{session}: lane_frames not found under {runs_root}")
    lane_rows = _read_jsonl(lane_path)
    session_dir = sessions_root / session
    imu_rows = _load_imu_with_speed(session_dir) if session_dir.is_dir() else []

    calibrated, report = self_calibrate(
        {
            "profile": profile0,
            "lane_rows": lane_rows,
            "imu_rows": imu_rows,
            "lane_width_prior": LANE_WIDTH_PRIOR_M,
            "source": f"self_calib session {session}",
        }
    )

    track_path = _find_run_jsonl(runs_root, session, "track_frames")
    risk_path = _find_run_jsonl(runs_root, session, "track_range_risk")
    track_rows = _read_jsonl(track_path) if track_path else []
    risk_rows = _read_jsonl(risk_path) if risk_path else []

    val = validate_calibration(
        profile=calibrated,
        lane_rows=lane_rows,
        track_rows=track_rows,
        risk_rows=risk_rows,
        gates=gates,
        split=split,
    )
    final_profile = val["profile"]

    _write_json(out_dir / f"{session}.json", final_profile)
    sidecar = {
        "schema": "camera-profile-calibration-sidecar-v2",
        "camera_id": final_profile.get("camera_id"),
        "profile_file": f"{session}.json",
        "split": split,
        "mount_group": _mount_group(session),
        "self_calib_report": report,
        "validation": {k: v for k, v in val.items() if k not in {"profile", "v1_ln_ratios"}},
        "lane_width_prior_m": LANE_WIDTH_PRIOR_M,
        "calibration_method": final_profile.get("calibration_method", SELF_CALIB_METHOD),
    }
    _write_json(out_dir / f"{session}.calibration.json", sidecar)

    plots = out_dir / "plots"
    _plot_width_vs_distance(lane_rows, final_profile, plots / f"{session}_width_vs_distance.png")
    _plot_ln_hist(list(val.get("v1_ln_ratios") or []), plots / f"{session}_ln_ratio_hist.png")

    return {
        "session": session,
        "split": split,
        "mount_group": _mount_group(session),
        "calibration_valid": final_profile.get("calibration_valid"),
        "pitch_deg": final_profile.get("camera_pitch_deg"),
        "yaw_deg": final_profile.get("camera_yaw_deg"),
        "roll_deg": final_profile.get("camera_roll_deg"),
        "height_m": final_profile.get("camera_height_m"),
        "v1_pass": val["v1"]["pass"],
        "v2_pass": val["v2"]["pass"],
        "v3_pass": val["v3"]["pass"],
        "all_pass": val["all_pass"],
        "validation": {k: v for k, v in val.items() if k not in {"profile", "v1_ln_ratios"}},
        "report": report,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="A73 camera self-calibration + independent cross-cue validation (offline)"
    )
    ap.add_argument("--sessions-root", type=Path, required=True,
                    help="A73 raw Documents/LaneTeach root (session folders with imu/frames csv)")
    ap.add_argument("--runs-root", type=Path, required=True,
                    help="Directory containing per-session run dirs with runtime/parallel jsonl")
    ap.add_argument("--profiles-in", type=Path, required=True,
                    help="camera_profiles/a73 input directory")
    ap.add_argument("--dev", type=str, required=True, help="Comma-separated dev session ids")
    ap.add_argument("--holdout", type=str, required=True, help="Comma-separated holdout session ids")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--gates", type=Path, default=None, help="Override validation gates JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gates = load_validation_gates(args.gates)
    dev = [s.strip() for s in str(args.dev).split(",") if s.strip()]
    holdout = [s.strip() for s in str(args.holdout).split(",") if s.strip()]

    results: list[dict[str, Any]] = []
    # Fit + report on each session independently (per-mount); gates decide valid on holdout only
    for sid in dev:
        results.append(
            process_session(
                sid,
                sessions_root=Path(args.sessions_root),
                runs_root=Path(args.runs_root),
                profiles_in=Path(args.profiles_in),
                out_dir=out_dir,
                split="dev",
                gates=gates,
            )
        )
    for sid in holdout:
        results.append(
            process_session(
                sid,
                sessions_root=Path(args.sessions_root),
                runs_root=Path(args.runs_root),
                profiles_in=Path(args.profiles_in),
                out_dir=out_dir,
                split="holdout",
                gates=gates,
            )
        )

    validation_doc = {
        "schema": "self-calib-run-validation-v1",
        "gates": gates,
        "method": VALIDATED_METHOD,
        "sessions": [
            {
                "session": r["session"],
                "split": r["split"],
                "mount_group": r["mount_group"],
                "calibration_valid": r["calibration_valid"],
                "v1_pass": r["v1_pass"],
                "v2_pass": r["v2_pass"],
                "v3_pass": r["v3_pass"],
                "all_pass": r["all_pass"],
                "pitch_deg": r["pitch_deg"],
                "yaw_deg": r["yaw_deg"],
                "roll_deg": r["roll_deg"],
                "height_m": r["height_m"],
                "validation": r["validation"],
            }
            for r in results
        ],
    }
    _write_json(out_dir / "validation.json", validation_doc)

    lines = [
        "# Self-calibration summary",
        "",
        f"Method: `{VALIDATED_METHOD}`",
        "",
        "| session | split | mount | pitch | yaw | roll | height | V1 | V2 | V3 | valid |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['session']} | {r['split']} | {r['mount_group']} | "
            f"{r['pitch_deg']:.3f} | {r['yaw_deg']:.3f} | {r['roll_deg']:.3f} | "
            f"{r['height_m']:.3f} | {r['v1_pass']} | {r['v2_pass']} | {r['v3_pass']} | "
            f"{r['calibration_valid']} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Fit on dev sessions; `calibration_valid=true` only if V1+V2+V3 pass on holdout.",
            "- Mount A: sessions until 10:20; Mount B: from 10:59 (phone re-mounted).",
            "- Not a surveyed calibration.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out_dir), "n_sessions": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
