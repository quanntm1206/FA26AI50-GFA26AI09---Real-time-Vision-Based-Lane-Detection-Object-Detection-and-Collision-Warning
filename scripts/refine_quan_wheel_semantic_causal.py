"""Conservative causal fill of temporary third-view labels; never reads oracle."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

MAX_AGE_FRAMES = 5  # 0.5 s at the locked 10 Hz CARLA capture rate.
MAX_UNOBSERVED_DRIFT_PX_PER_FRAME = 40.0


def refine(rows: list[dict]) -> list[dict]:
    episodes: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        episodes[row["episode_id"]].append(row)
    result = []
    for episode, group in sorted(episodes.items()):
        last: dict[str, tuple[int, dict]] = {}
        previous_index = None
        for source in sorted(group, key=lambda row: row["frame_index"]):
            row = {**source, "wheels": [dict(wheel) for wheel in source["wheels"]]}
            index = row["frame_index"]
            if previous_index is not None and index != previous_index + 1:
                last.clear()
            previous_index = index
            if len(row["wheels"]) != 2:
                last.clear()
                result.append(row)
                continue
            for wheel in row["wheels"]:
                name = wheel["wheel"]
                if "signed_image_delta_px" in wheel and wheel["label"] != "unknown":
                    last[name] = (index, dict(wheel))
                    continue
                if wheel.get("reason") == "NEAR_CROSSING_BOUNDARY":
                    last.pop(name, None)
                    continue
                anchor = last.get(name)
                if anchor is None:
                    continue
                age = index - anchor[0]
                if not 0 < age <= MAX_AGE_FRAMES:
                    continue
                prior = anchor[1]
                distance = abs(prior["signed_image_delta_px"])
                bound = prior["uncertainty_px"] + age * MAX_UNOBSERVED_DRIFT_PX_PER_FRAME
                if distance <= bound:
                    continue
                wheel.update(label=prior["label"], reason="CAUSAL_BOUNDED_HOLD",
                             source_frame_index=anchor[0], age_frames=age,
                             uncertainty_bound_px=round(bound, 2))
            row["label"] = ("crossed" if any(w["label"] == "crossed" for w in row["wheels"]) else
                            "not_crossed" if all(w["label"] == "not_crossed" for w in row["wheels"]) else "unknown")
            row["reason_codes"] = sorted({w["reason"] for w in row["wheels"] if w["label"] == "unknown"})
            row["causal_filled"] = any(w.get("reason") == "CAUSAL_BOUNDED_HOLD" for w in row["wheels"])
            result.append(row)
    return sorted(result, key=lambda row: row["sample_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if source["schema"] != "carla-wheel-semantic-draft-v1":
        raise ValueError("unexpected source schema")
    rows = refine(source["rows"])
    counts = {state: sum(row["label"] == state for row in rows)
              for state in ("crossed", "not_crossed", "unknown")}
    report = {**source, "schema": "carla-wheel-semantic-causal-draft-v1",
              "claim_scope": source["claim_scope"] + "; causal 0.5s bounded hold",
              "causal_policy": {"max_age_frames": MAX_AGE_FRAMES,
                                "max_unobserved_drift_px_per_frame": MAX_UNOBSERVED_DRIFT_PX_PER_FRAME},
              "counts": counts, "rows": rows}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "counts": counts}))


if __name__ == "__main__":
    main()
