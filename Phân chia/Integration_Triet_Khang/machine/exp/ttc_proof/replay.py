"""Replay warning rules over capture + runtime dirs; emit warn detail JSON."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .counterfactual import predict_outcome
from .io_util import frames_by_episode, gt_ttc, write_json
from .rules import first_warning


def map_runs_to_episodes(run_dirs: list[Path]) -> dict[str, Path]:
    """Map episode id from first track_frames frame_id prefix."""
    from .io_util import find_stem, jl

    out: dict[str, Path] = {}
    for d in run_dirs:
        p = find_stem(d, "track_frames")
        if p is None:
            continue
        rows = jl(p)
        if not rows:
            continue
        ep = rows[0]["frame_id"].rsplit("_", 1)[0]
        out[ep] = d
    return out


def replay_arm(
    arm: str,
    cap_dir: str | Path,
    run_dirs: list[Path] | dict[str, Path],
    *,
    threshold: float | None = None,
    reaction_s: float = 1.2,
    brake: float = 1.0,
    a_curve: list[float] | None = None,
) -> dict[str, Any]:
    gt = frames_by_episode(cap_dir)
    if isinstance(run_dirs, dict):
        runs = run_dirs
    else:
        runs = map_runs_to_episodes(list(run_dirs))
    detail: dict[str, Any] = {}
    sched: dict[str, Any] = {}
    outcomes: dict[str, Any] = {}
    for ep, rows in gt.items():
        run = runs.get(ep)
        tw = first_warning(arm, rows, run, threshold=threshold)
        gtw = None
        if tw is not None:
            gtw = next((gt_ttc(r) for r in rows if r["t_s"] >= tw), None)
            sched[ep] = {"t_brake_s": round(tw + reaction_s, 3), "brake": brake}
        detail[ep] = {
            "has_run": run is not None,
            "t_warn_s": tw,
            "gt_ttc_at_warn_s": gtw,
            "run_dir": str(run) if run else None,
        }
        outcomes[ep] = predict_outcome(
            rows, tw, reaction_s=reaction_s, brake=brake, a_curve=a_curve
        )
    return {
        "rule": {"arm": arm, "threshold": threshold, "reaction_s": reaction_s, "brake": brake},
        "episodes": detail,
        "sched": sched,
        "outcomes": outcomes,
    }


def write_warn_bundle(out_dir: str | Path, bundle: dict[str, Any], stem: str) -> None:
    out = Path(out_dir)
    write_json(out / f"warn_{stem}.json", {"rule": bundle["rule"], "episodes": bundle["episodes"]})
    write_json(out / f"sched_{stem}.json", bundle["sched"])
    write_json(out / f"outcomes_{stem}.json", bundle["outcomes"])
