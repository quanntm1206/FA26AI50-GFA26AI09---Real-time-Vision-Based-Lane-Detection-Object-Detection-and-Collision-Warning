"""False-alarm scoring for CARLA GT and A73 labelled onsets."""
from __future__ import annotations

import math
from typing import Any, Iterable

from .io_util import gt_ttc
from .stats import poisson_rate_ci


def is_false_onset_carla(row: dict[str, Any], *, warm_s: float = 2.0, fa_ttc: float = 4.0) -> bool:
    if row.get("t_s", 0) < warm_s:
        return False
    lead_ok = row.get("gt_gap_m") is not None and row.get("lead_speed_mps") is not None
    closing = lead_ok and float(row["gt_speed_mps"]) - float(row["lead_speed_mps"]) > 0.3
    return (not lead_ok) or (not closing) or gt_ttc(row) >= fa_ttc


def score_carla_fa(
    onsets: list[dict[str, Any]],
    gt_by_frame: dict[str, dict[str, Any]],
    *,
    n_frames: int,
    dt: float = 0.1,
) -> dict[str, Any]:
    false = 0
    for o in onsets:
        g = gt_by_frame.get(o["frame_id"])
        if g is None:
            false += 1
            continue
        if is_false_onset_carla(g):
            false += 1
    minutes = n_frames * dt / 60.0
    rate = (false / minutes * 10.0) if minutes > 0 else float("nan")
    return {
        "false_onsets": false,
        "minutes": round(minutes, 4),
        "per_10min": rate,
        "ci95_per_10min": poisson_rate_ci(false, minutes),
    }


def score_a73_fa(
    onsets: list[dict[str, Any]],
    labelled: list[dict[str, Any]],
    *,
    minutes: float,
    window_s: float = 1.0,
    unlabeled_as_false: bool = True,
) -> dict[str, Any]:
    """Match new onsets to labelled onsets within ±window_s."""
    labs = sorted(labelled, key=lambda x: x.get("t_s", 0))
    used = set()
    counts = {"TRUE_HAZARD": 0, "FALSE": 0, "UNCLEAR": 0, "UNLABELLED": 0}
    for o in onsets:
        t = float(o["t_s"])
        match = None
        for i, lab in enumerate(labs):
            if i in used:
                continue
            if abs(float(lab["t_s"]) - t) <= window_s:
                match = (i, lab)
                break
        if match is None:
            counts["UNLABELLED"] += 1
            if unlabeled_as_false:
                counts["FALSE"] += 1
        else:
            used.add(match[0])
            cat = str(match[1].get("label", "UNCLEAR")).upper()
            if cat not in counts:
                cat = "UNCLEAR"
            counts[cat] += 1
    false = counts["FALSE"]
    rate = false / minutes * 10.0 if minutes > 0 else float("nan")
    return {
        **counts,
        "false_onsets": false,
        "minutes": minutes,
        "per_10min": rate,
        "ci95_per_10min": poisson_rate_ci(false, minutes),
        "unlabeled_as_false": unlabeled_as_false,
    }
