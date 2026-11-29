"""Causal observation audit for frozen UFLD target-side slots on CARLA curves.

Observation/memory availability only; never fill labels or issue crossing alerts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnose(features: list[dict], predictions: list[dict], *, max_age_frames: int = 5) -> dict:
    if max_age_frames != 5:
        raise ValueError("locked 0.5-second memory limit changed")
    if len(features) != len(predictions):
        raise ValueError("feature/prediction count mismatch")
    pred_by_id = {row["sample_id"]: row for row in predictions}
    if len(pred_by_id) != len(predictions) or set(pred_by_id) != {r["sample_id"] for r in features}:
        raise ValueError("feature/prediction sample mismatch")
    episodes = defaultdict(list)
    for feature in features:
        episodes[feature["episode_id"]].append(feature)
    rows = []
    for episode, sequence in sorted(episodes.items()):
        sequence.sort(key=lambda row: row["frame_index"])
        if [r["frame_index"] for r in sequence] != list(range(len(sequence))):
            raise ValueError("episode frame sequence mismatch")
        if any(b["timestamp_ns"] <= a["timestamp_ns"] for a, b in zip(sequence, sequence[1:])):
            raise ValueError("nonmonotonic episode timestamps")
        last_seen = None
        for feature in sequence:
            slot = "1" if feature["side"] == "left" else "2"
            direct = feature["slots"][slot] is not None
            if direct:
                last_seen = feature["frame_index"]
            age = feature["frame_index"] - last_seen if last_seen is not None else None
            pred = pred_by_id[feature["sample_id"]]
            rows.append({"sample_id": feature["sample_id"], "episode_id": episode,
                         "scenario": feature["scenario"], "side": feature["side"],
                         "frame_index": feature["frame_index"],
                         "truth_state": pred["truth_state"], "prediction": pred["prediction"],
                         "direct_target_slot": direct, "last_seen_age_frames": age,
                         "recent_causal_slot": age is not None and age <= max_age_frames})
    groups = defaultdict(list)
    for row in rows:
        if row["scenario"] == "curve":
            groups[f"curve:{row['side']}:{row['truth_state']}"].append(row)
    grouped = {}
    for key, subset in sorted(groups.items()):
        grouped[key] = {"frames": len(subset),
                        "direct_slot": sum(r["direct_target_slot"] for r in subset),
                        "missing_with_recent_causal_slot": sum(not r["direct_target_slot"] and
                                                               r["recent_causal_slot"] for r in subset),
                        "missing_without_recent_slot": sum(not r["recent_causal_slot"] for r in subset),
                        "false_positive_known": sum(r["truth_state"] == "not_crossed" and
                                                    r["prediction"] == "crossed" for r in subset)}
    return {"schema": "quan-carla-curve-slot-loss-diagnostic-v1", "status": "diagnostic_only",
            "claim_scope": "Frozen UFLD target-side slot availability, not stripe contact or crossing accuracy",
            "max_age_frames": max_age_frames, "warnings_enabled": False,
            "groups": grouped, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    features = [json.loads(line) for line in args.features.read_text(encoding="utf-8").splitlines()]
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines()]
    report = diagnose(features, predictions)
    report["features_sha256"] = sha256(args.features)
    report["predictions_sha256"] = sha256(args.predictions)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["groups"]))


if __name__ == "__main__":
    main()
