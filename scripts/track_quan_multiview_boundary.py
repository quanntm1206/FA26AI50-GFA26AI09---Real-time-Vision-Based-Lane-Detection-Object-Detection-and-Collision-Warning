"""Causal identity tracking of multiview paint candidates (not crossing labels)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


MAX_AGE_FRAMES = 5
MAX_MATCH_DELTA_M = 0.30
DRIFT_ALLOWANCE_M_PER_FRAME = 0.08
MAX_SLOPE_DELTA = 0.25


def cluster_candidates(items: list[dict]) -> list[dict]:
    clusters: list[list[dict]] = []
    for item in sorted(items, key=lambda value: value["y_at_vehicle_center_m"]):
        for group in clusters:
            y = sum(part["y_at_vehicle_center_m"] for part in group) / len(group)
            slope = sum(part["slope"] for part in group) / len(group)
            if abs(item["y_at_vehicle_center_m"] - y) <= 0.20 and abs(item["slope"] - slope) <= 0.20:
                group.append(item)
                break
        else:
            clusters.append([item])
    result = []
    for group in clusters:
        result.append({"y_m": sum(part["y_at_vehicle_center_m"] for part in group) / len(group),
                       "slope": sum(part["slope"] for part in group) / len(group),
                       "views": sorted({part["view"] for part in group}),
                       "components": len(group),
                       "spread_m": max(part["y_at_vehicle_center_m"] for part in group)
                                   - min(part["y_at_vehicle_center_m"] for part in group)})
    return result


def track_episode(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    side = rows[0]["side"]
    wheel_y = -0.79 if side == "left" else 0.79
    anchor = None
    previous_index = None
    result = []
    for row in sorted(rows, key=lambda value: value["frame_index"]):
        index = row["frame_index"]
        if previous_index is not None and index != previous_index + 1:
            anchor = None
        previous_index = index
        clusters = cluster_candidates(row["candidates"])
        status = "unknown_no_anchor"
        chosen = None
        if anchor is None:
            plausible = [item for item in clusters if len(item["views"]) >= 2
                         and abs(item["y_m"] - wheel_y) <= 2.5
                         and (item["y_m"] < wheel_y + 0.35 if side == "left"
                              else item["y_m"] > wheel_y - 0.35)]
            if plausible:
                nearest = sorted(plausible, key=lambda item: abs(item["y_m"] - wheel_y))
                if len(nearest) == 1 or abs(abs(nearest[1]["y_m"] - wheel_y)
                                            - abs(nearest[0]["y_m"] - wheel_y)) > 0.35:
                    chosen = nearest[0]
                    status = "anchor_two_view"
        else:
            age = index - anchor["frame_index"]
            if age > MAX_AGE_FRAMES:
                anchor = None
                status = "unknown_stale"
            else:
                expected = anchor["y_m"]
                plausible = [item for item in clusters
                             if abs(item["y_m"] - expected) <= MAX_MATCH_DELTA_M + age * DRIFT_ALLOWANCE_M_PER_FRAME
                             and abs(item["slope"] - anchor["slope"]) <= MAX_SLOPE_DELTA]
                if len(plausible) == 1:
                    chosen = plausible[0]
                    status = "tracked_two_view" if len(chosen["views"]) >= 2 else "tracked_single_view"
                elif len(plausible) > 1:
                    status = "unknown_ambiguous_identity"
                else:
                    status = "unknown_no_match"
        if chosen is not None:
            anchor = {"frame_index": index, "y_m": chosen["y_m"], "slope": chosen["slope"]}
        result.append({"sample_id": row["sample_id"], "episode_id": row["episode_id"],
                       "frame_index": index, "side_label": row["side_label"],
                       "status": status, "identity_observed": chosen is not None,
                       "y_at_vehicle_center_m": None if chosen is None else chosen["y_m"],
                       "candidate_clusters": len(clusters),
                       "matched_views": [] if chosen is None else chosen["views"],
                       "candidate_spread_m": None if chosen is None else chosen["spread_m"]})
    return result


def track(rows: list[dict]) -> dict:
    episodes = defaultdict(list)
    for row in rows:
        episodes[row["episode_id"]].append(row)
    output = []
    for group in episodes.values():
        output.extend(track_episode(group))
    output.sort(key=lambda row: row["sample_id"])
    unknown = [row for row in output if row["side_label"] == "unknown"]
    return {"schema": "quan-causal-multiview-identity-v1", "status": "identity_probe_only",
            "claim_scope": "Causal paint identity hypotheses, not wheel crossing labels",
            "max_age_frames": MAX_AGE_FRAMES, "warnings_enabled": False,
            "side_unknown_total": len(unknown),
            "side_unknown_identity_observed": sum(row["identity_observed"] for row in unknown),
            "side_unknown_statuses": dict(Counter(row["status"] for row in unknown)),
            "rows": output}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if source["schema"] != "quan-multiview-ground-association-v1":
        raise ValueError("unexpected source schema")
    report = track(source["rows"])
    report["source_sha256"] = hashlib.sha256(args.source.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "side_unknown_identity_observed": report["side_unknown_identity_observed"],
                      "side_unknown_total": report["side_unknown_total"]}))


if __name__ == "__main__":
    main()
