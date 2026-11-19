"""R1b: causal RGB-only association of frozen Town04 classical proposals.

Research sidecar only. Track IDs are anchor-order seeds, not CARLA lane IDs;
unobserved or stale tracks never emit a boundary or numeric distance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

from scripts.infer_quan_rgb_dynamic import select_rgb_records
from scripts.prune_quan_rgb_proposals import select_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


class CausalRgbSelector:
    def __init__(self, *, max_anchor_velocity_px_per_s: float = 1600,
                 max_track_age_ns: int = 250_000_000) -> None:
        if max_anchor_velocity_px_per_s <= 0 or max_track_age_ns <= 0:
            raise ValueError("invalid association limits")
        self.velocity = max_anchor_velocity_px_per_s
        self.max_age_ns = max_track_age_ns
        self.last_timestamp_ns: int | None = None
        self.tracks: dict[str, tuple[float, int]] = {}

    def select(self, candidates: list[dict], *, timestamp_ns: int,
               image_width: int) -> dict:
        if (not isinstance(timestamp_ns, int) or isinstance(timestamp_ns, bool)
                or timestamp_ns < 0 or (self.last_timestamp_ns is not None
                                         and timestamp_ns <= self.last_timestamp_ns)):
            raise ValueError("timestamp must be nonnegative and strictly increasing")
        # Reuse the original RGB-only candidate contract, including finite anchors.
        seed = select_candidates(candidates, image_width=image_width)
        if self.last_timestamp_ns is None:
            by_anchor = sorted(seed["selected_indices"],
                               key=lambda index: (candidates[index]["anchor_x_px"], index))
            assignment = {f"track_{track}": index for track, index in enumerate(by_anchor)}
        else:
            active = [(track, anchor, observed_at)
                      for track, (anchor, observed_at) in self.tracks.items()
                      if timestamp_ns - observed_at <= self.max_age_ns]
            options = []
            for track, anchor, observed_at in active:
                dt = (timestamp_ns - observed_at) / 1_000_000_000
                reachable = [index for index, candidate in enumerate(candidates)
                             if abs(candidate["anchor_x_px"] - anchor)
                             <= self.velocity * dt]
                options.append([None, *reachable])
            best_key = None
            assignment = {}
            for choices in itertools.product(*options):
                selected = [index for index in choices if index is not None]
                if len(selected) != len(set(selected)):
                    continue
                matches = sum(index is not None for index in choices)
                displacement = sum(abs(candidates[index]["anchor_x_px"] - active[pos][1])
                                   for pos, index in enumerate(choices) if index is not None)
                tie = tuple(len(candidates) if index is None else index for index in choices)
                key = (-matches, displacement, tie)
                if best_key is None or key < best_key:
                    best_key = key
                    assignment = {active[pos][0]: index for pos, index in enumerate(choices)
                                  if index is not None}
        for track, index in assignment.items():
            self.tracks[track] = (candidates[index]["anchor_x_px"], timestamp_ns)
        self.last_timestamp_ns = timestamp_ns
        selected = sorted(assignment.values())
        count = len(selected)
        reasons = ([] if count == 2 else
                   ["ONE_BOUNDARY_ONLY", "IDENTITY_UNKNOWN"] if count == 1 else
                   ["NO_BOUNDARY", "IDENTITY_UNKNOWN"])
        return {"selected_indices": selected,
                "rejected_indices": sorted(set(range(len(candidates))) - set(selected)),
                "track_to_candidate": assignment, "reason_codes": reasons,
                "lane_identity": "unknown", "numeric_ready": False}


def associate(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-lane-r1b-causal-rgb-protocol-v1"
            or protocol.get("status") != "SOURCE_AND_METHOD_LOCKED"
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("R1b protocol invalid")
    r0_path = Path(protocol["sources"]["r0"]["path"])
    classical_path = Path(protocol["sources"]["classical"]["path"])
    for key, path in (("r0", r0_path), ("classical", classical_path)):
        if sha(path) != protocol["sources"][key]["sha256"]:
            raise RuntimeError(f"R1b source hash mismatch: {key}")
    r0 = json.loads(r0_path.read_text(encoding="utf-8-sig"))
    if r0.get("schema") != "quan-lane-r0-rgb-proposal-pruning-lock-v1":
        raise RuntimeError("R0 scope mismatch")
    capture_path = Path(r0["sources"]["capture"]["path"])
    if sha(capture_path) != r0["sources"]["capture"]["sha256"]:
        raise RuntimeError("capture hash mismatch")
    classical = json.loads(classical_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (classical.get("schema") != "quan-rgb-only-paint-inference-manifest-v1"
            or classical.get("status") != "PREDICTION_COMPLETE"
            or classical.get("capture_report_sha256") != sha(capture_path)
            or classical.get("warning_enabled") is not False):
        raise RuntimeError("classical source scope mismatch")
    frames = select_rgb_records(capture, capture_path.parent)
    if len(frames) != 30:
        raise RuntimeError("frame count mismatch")
    source_dir = classical_path.parent / "predictions"
    source_paths = sorted(source_dir.glob("*.json"))
    if {path.name for path in source_paths} != {row["sample_id"] + ".json" for row in frames}:
        raise RuntimeError("source prediction coverage mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in source_paths
    ).encode()).hexdigest()
    if listing != classical["prediction_listing_sha256"]:
        raise RuntimeError("source prediction hash mismatch")
    by_id = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in source_paths}
    method = protocol["method"]
    selector = CausalRgbSelector(
        max_anchor_velocity_px_per_s=method["max_anchor_velocity_px_per_s"],
        max_track_age_ns=method["max_track_age_ns"])
    output_dir.mkdir(parents=True)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir()
    paths = []
    try:
        for frame in frames:
            sample = frame["sample_id"]
            source = by_id[sample]
            if (source.get("sample_id") != sample
                    or source.get("frame_index") != frame["frame_index"]
                    or source.get("timestamp_ns") != frame["timestamp_ns"]
                    or source.get("image_sha256") != frame["image_sha256"]
                    or source.get("warning_enabled") is not False):
                raise RuntimeError(f"classical frame/source mismatch: {sample}")
            candidates = source["candidates"]
            selected = selector.select(candidates, timestamp_ns=frame["timestamp_ns"],
                                       image_width=capture["camera"]["width"])
            record = {"schema": "quan-rgb-only-causal-paint-candidates-v1",
                      "sample_id": sample, "frame_index": frame["frame_index"],
                      "timestamp_ns": frame["timestamp_ns"],
                      "image_sha256": frame["image_sha256"],
                      "source_prediction_sha256": sha(source_dir / (sample + ".json")),
                      "original_candidate_count": len(candidates),
                      "selected_candidate_count": len(selected["selected_indices"]),
                      "selected_original_indices": selected["selected_indices"],
                      "rejected_original_indices": selected["rejected_indices"],
                      "track_to_candidate": selected["track_to_candidate"],
                      "candidates": [candidates[index] for index in selected["selected_indices"]],
                      "reason_codes": selected["reason_codes"],
                      "lane_identity": "unknown", "numeric_ready": False,
                      "warning_enabled": False}
            path = predictions_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        output_listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-rgb-only-pruned-paint-inference-manifest-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "method": "R1b causal RGB anchor association",
                   "claim_scope": "Town04 RGB-only temporal diagnostic; no physical/legal ground truth",
                   "r0_manifest_sha256": sha(r0_path),
                   "r1b_protocol_sha256": sha(protocol_path),
                   "capture_report_sha256": sha(capture_path),
                   "source_classical_manifest_sha256": sha(classical_path),
                   "source_prediction_listing_sha256": listing,
                   "prediction_listing_sha256": output_listing,
                   "script_sha256": sha(Path(__file__)), "frame_count": len(paths),
                   "selected_candidate_total": sum(
                       len(json.loads(path.read_text(encoding="utf-8"))["candidates"])
                       for path in paths),
                   "predictor_inputs": ["RGB-only frozen proposal anchors", "causal timestamps"],
                   "predictor_excluded_inputs": protocol["predictor_excluded_inputs"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error),
             "predictions_saved": len(paths)}, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = associate(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "selected_candidate_total": result["selected_candidate_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
