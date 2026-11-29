"""amendment 56b (exploratory): onset extraction, onset matching and the labelled readout of the dev FCW replay.

Onset = rising edge of the lead level: per video_ms the max `level` over the is_lead rows (0 without a lead row), 0 -> >= 1.
Used by scripts/phone/dev_fcw_replay.py-style drivers (E:/week_runs/a56b); no model code here.
"""
from __future__ import annotations

import pandas as pd


def onsets_of(tracks: pd.DataFrame) -> list[dict]:
    """Rising edges of the lead level. Each: t_s (video_ms / 1000), track (lead track id), cls, range_m."""
    lead = tracks[tracks["is_lead"] == 1]
    lv = lead.groupby("video_ms")["level"].max()
    allv = pd.Series(0, index=sorted(tracks["video_ms"].unique()))
    allv.loc[lv.index] = lv.values
    out, prev = [], 0
    for vm, level in allv.items():
        if prev == 0 and level >= 1:
            rows = lead[(lead["video_ms"] == vm) & (lead["level"] >= 1)]
            r = rows.iloc[0]
            rng = r["range_m"]
            out.append({"t_s": vm / 1000.0, "track": int(r["track_id"]), "cls": r["cls"],
                        "range_m": None if pd.isna(rng) else float(rng)})
        prev = level
    return out


def match_onsets(left: list[dict], right: list[dict], max_dt: float, same_track: bool = False) -> list[tuple[int, int | None]]:
    """Greedy one-to-one matching (closest |dt| first) of `left` to `right` items (dicts with t_s, optional track).

    Returns [(i, j or None)] for every left item i; a right item is used once. same_track also requires equal `track`.
    """
    cands = sorted(((abs(a["t_s"] - b["t_s"]), i, j) for i, a in enumerate(left) for j, b in enumerate(right)
                    if abs(a["t_s"] - b["t_s"]) <= max_dt and (not same_track or a.get("track") == b.get("track"))))
    used_l, used_r, pair = set(), set(), {}
    for _, i, j in cands:
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        pair[i] = j
    return [(i, pair.get(i)) for i in range(len(left))]


def group_of(label: str, threat: str, error_group) -> str:
    """Readout class of a labelled onset: invalid_a / invalid_b / invalid_other / valid_threat / valid_nothreat."""
    if label == "invalid":
        g = error_group if isinstance(error_group, str) else ""
        return "invalid_" + (g if g in ("a", "b") else "other")
    if label == "valid":
        return "valid_threat" if threat == "y" else "valid_nothreat"
    return "other_label"


def readout(labels: pd.DataFrame, onsets_by_seg: dict[str, list[dict]], max_dt: float = 1.0) -> dict:
    """Kept / total per group for one model and the unlabelled (new) onsets.

    labels: columns onset_id, segment, t_s, label, threat_developed, [error_group]. A labelled onset is kept when a model onset of
    the same segment lies within max_dt. New onsets = model onsets with no labelled onset of the segment within max_dt.
    """
    groups: dict[str, list[int]] = {}
    for r in labels.itertuples():
        g = group_of(r.label, r.threat_developed, getattr(r, "error_group", None))
        segs = onsets_by_seg.get(str(r.segment), [])
        kept = any(abs(o["t_s"] - r.t_s) <= max_dt for o in segs)
        k = groups.setdefault(g, [0, 0])
        k[0] += int(kept)
        k[1] += 1
    new = []
    for seg, ons in onsets_by_seg.items():
        lt = [t for t in labels[labels["segment"].astype(str) == seg]["t_s"]]
        for o in ons:
            if not any(abs(o["t_s"] - t) <= max_dt for t in lt):
                new.append({"segment": seg, **o})
    return {"groups": {g: {"kept": k, "total": n} for g, (k, n) in sorted(groups.items())}, "new": new}
