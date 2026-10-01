"""Repackage audited CARLA pose/OpenDRIVE geometry as explicitly simulator-only truth.

This does not turn geometry into visual wheel/paint contact ground truth. The
result is an evaluator sidecar; a camera-only predictor must never read it.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


AUDIT_SCHEMA = "carla-wheel-visual-oracle-audit-v1"
AUDIT_SCOPE = ("CARLA geometry of wheel centers vs OpenDRIVE lane boundary; "
               "not painted-stripe-center or road-real truth")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(audit_path: Path, capture_root: Path, *, expected_frames: int = 1440) -> dict:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("schema") != AUDIT_SCHEMA or audit.get("claim_scope") != AUDIT_SCOPE:
        raise ValueError("oracle audit contract mismatch")
    source_rows = audit.get("rows")
    if not isinstance(source_rows, list) or len(source_rows) != expected_frames:
        raise ValueError("oracle audit coverage mismatch")
    ids = [row["sample_id"] for row in source_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate oracle sample ID")
    rows = []
    episodes = Counter()
    visual_unknown = 0
    for row in source_rows:
        clearance = row.get("oracle_signed_clearance_m")
        oracle = row.get("oracle")
        if (not isinstance(clearance, (int, float)) or isinstance(clearance, bool)
                or not math.isfinite(clearance) or not isinstance(oracle, bool)):
            raise ValueError("missing or invalid oracle geometry")
        if oracle != (clearance < 0.0):
            raise ValueError("oracle sign mismatch")
        if row.get("oracle_reason") is not None:
            raise ValueError("oracle reason on known geometry")
        sample = row["sample_id"]
        episode = row["episode_id"]
        if not sample.startswith(episode + "__f") or row["frame_index"] < 0:
            raise ValueError("sample/episode/frame mismatch")
        sealed = capture_root / "sealed_oracle" / f"{sample}.json"
        raw = json.loads(sealed.read_text(encoding="utf-8"))
        if raw.get("sample_id") != sample:
            raise ValueError("sealed oracle sample mismatch")
        visual_unknown += row["visual_label"] == "unknown"
        episodes[episode] += 1
        rows.append({"sample_id": sample, "episode_id": episode,
                     "scenario": row["scenario"], "side": row["side"],
                     "maneuver": row["maneuver"], "frame_index": row["frame_index"],
                     "state": "crossed" if oracle else "not_crossed",
                     "signed_clearance_m": clearance,
                     "sealed_oracle_sha256": sha256(sealed)})
    if expected_frames == 1440 and (len(episodes) != 18 or any(count != 80 for count in episodes.values())):
        raise ValueError("expected 18 complete 80-frame episodes")
    return {"schema": "quan-carla-geometry-truth-sidecar-v1",
            "status": "simulator_geometry_only",
            "claim_scope": AUDIT_SCOPE,
            "source_kind": "CARLA_pose_and_OpenDRIVE_boundary",
            "source_audit": str(audit_path), "source_audit_sha256": sha256(audit_path),
            "source_capture": str(capture_root),
            "geometry_known": len(rows), "visual_unknown": visual_unknown,
            "episodes": dict(sorted(episodes.items())),
            "painted_stripe_contact": False, "human_verified": False,
            "predictor_oracle_access_allowed": False, "warnings_enabled": False,
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = prepare(args.audit, args.capture_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "geometry_known": result["geometry_known"],
                      "visual_unknown": result["visual_unknown"]}))


if __name__ == "__main__":
    main()
