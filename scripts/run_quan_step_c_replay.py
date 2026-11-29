from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from adas_baselines.contracts_v2 import FrameRecordV2
from adas_baselines.lane.intrusion import VehicleProfile
from adas_baselines.lane.position import LaneWarningStateMachine, build_lane_alert, estimate_lane_position
from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "quan-step-c-replay-fixture-v1":
        raise ValueError("unsupported replay fixture")
    if payload.get("evidence_domain") not in {"recorded_replay", "synthetic_contract_fixture"}:
        raise ValueError("replay evidence_domain must be explicit")
    if payload.get("evidence_domain") == "recorded_replay":
        _validate_recorded_provenance(payload.get("provenance"))
    return payload


def _validate_recorded_provenance(provenance: Any) -> None:
    if not isinstance(provenance, dict):
        raise ValueError("recorded replay provenance is required")
    for field in ("source_frames", "lane_predictions"):
        entries = provenance.get(field)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"recorded replay provenance {field} must be a non-empty list")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError(f"recorded replay provenance {field} entry is invalid")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", str(entry.get("sha256", ""))):
                raise ValueError(f"recorded replay provenance {field} SHA-256 is invalid")
    projection = provenance.get("projection_profile")
    if not isinstance(projection, dict) or projection.get("kind") not in {
        "software_fixture",
        "dataset_calibration",
        "measured_device_calibration",
    }:
        raise ValueError("recorded replay provenance projection profile is invalid")
    if not isinstance(projection.get("path"), str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}", str(projection.get("sha256", ""))
    ):
        raise ValueError("recorded replay provenance projection profile hash is invalid")
    if not isinstance(provenance.get("claim_scope"), str) or not provenance["claim_scope"]:
        raise ValueError("recorded replay provenance claim_scope is required")


def run_replay(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fixture = _load(path)
    vehicle = VehicleProfile(**fixture["vehicle_profile"])
    machine = LaneWarningStateMachine()
    records = []
    mismatches = []
    last_timestamp = -1
    for frame in fixture.get("frames", []):
        timestamp = int(frame["timestamp_ns"])
        if timestamp <= last_timestamp:
            raise ValueError("replay timestamps must be strictly increasing")
        last_timestamp = timestamp
        estimate = estimate_lane_position(
            left_boundary_ground_points_m=frame.get("left_boundary_ground_points_m", []),
            right_boundary_ground_points_m=frame.get("right_boundary_ground_points_m", []),
            vehicle_profile=vehicle,
            calibration_valid=frame["calibration_valid"],
            road_plane_confidence=float(frame["road_plane_confidence"]),
            uncertainty_m=frame.get("uncertainty_m"),
            lateral_velocity_mps=frame.get("lateral_velocity_mps"),
            timestamp_ns=timestamp,
        )
        estimate = machine.update(estimate, legal_severity=str(frame.get("legal_severity", "none")))
        alert = build_lane_alert(
            estimate,
            legal_severity=str(frame.get("legal_severity", "none")),
            speed_mps=frame.get("speed_mps"),
            speed_reliable=bool(frame.get("speed_reliable", False)),
        )
        expected_state = frame.get("expected_state")
        if expected_state is not None and estimate.state != expected_state:
            mismatches.append(
                {"frame_id": frame["frame_id"], "field": "lane_state", "expected": expected_state, "observed": estimate.state}
            )

        relations = []
        for item in frame.get("tracks", []):
            track = TrackFootprint(
                track_id=item["track_id"],
                longitudinal_m=item["longitudinal_m"],
                lateral_m=item["lateral_m"],
                half_width_m=item["half_width_m"],
                lateral_velocity_mps=item["lateral_velocity_mps"],
                uncertainty_m=item["uncertainty_m"],
                timestamp_ns=item["timestamp_ns"],
            )
            relation = classify_track_lane_relation(
                track=track,
                left_boundary_ground_points_m=frame.get("left_boundary_ground_points_m", []),
                right_boundary_ground_points_m=frame.get("right_boundary_ground_points_m", []),
                lane_timestamp_ns=timestamp,
                range_timestamp_ns=item["range_timestamp_ns"],
                now_ns=timestamp,
                calibration_valid=frame["calibration_valid"],
            )
            expected_relation = item.get("expected_relation")
            if expected_relation is not None and relation.relation != expected_relation:
                mismatches.append(
                    {
                        "frame_id": frame["frame_id"],
                        "track_id": track.track_id,
                        "field": "relation",
                        "expected": expected_relation,
                        "observed": relation.relation,
                    }
                )
            relations.append(relation)
        record = FrameRecordV2(
            frame_id=frame["frame_id"],
            timestamp_ns=timestamp,
            lane_position=estimate,
            lane_alert=alert,
            track_lane_relations=tuple(relations),
        )
        records.append(record.to_dict())

    domain = fixture["evidence_domain"]
    provenance = fixture.get("provenance")
    status = "software_replay_pass" if not mismatches else "replay_failed"
    if domain == "recorded_replay" and not mismatches:
        status = "recorded_replay_pass"
    state_counts = Counter(record["lane_position"]["state"] for record in records)
    reason_counts = Counter(
        reason
        for record in records
        for reason in record["lane_position"]["reason_codes"]
    )
    relation_counts = Counter(
        relation["relation"]
        for record in records
        for relation in record["track_lane_relations"]
    )
    metric_valid_frame_count = sum(
        record["lane_position"]["left_clearance_m"] is not None
        or record["lane_position"]["right_clearance_m"] is not None
        for record in records
    )
    report = {
        "schema": "quan-step-c-replay-report-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "evidence_domain": domain,
        "source_fixture": str(path.resolve()),
        "source_fixture_sha256": _sha256(path),
        "frame_count": len(records),
        "metric_valid_frame_count": metric_valid_frame_count,
        "state_counts": dict(sorted(state_counts.items())),
        "reason_code_counts": dict(sorted(reason_counts.items())),
        "relation_counts": dict(sorted(relation_counts.items())),
        "mismatches": mismatches,
        "provenance_validated": domain != "recorded_replay" or provenance is not None,
        "projection_profile_kind": (
            provenance["projection_profile"]["kind"] if domain == "recorded_replay" else None
        ),
        "live_path_status": "pending",
        "claim_scope": (
            "contract_and_geometry_behavior_only"
            if domain == "synthetic_contract_fixture"
            else provenance["claim_scope"]
        ),
    }
    return report, records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic Quân Step C lane/track replay.")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report, records = run_replay(args.fixture)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "replay_records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    (args.output_root / "replay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "output_root": str(args.output_root)}, indent=2))
    return 0 if not report["mismatches"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
