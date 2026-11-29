"""Replay frozen CARLA lane observations as qualitative-only contract v2 records.

Uses actual sample IDs/timestamps and frozen predictions; injected faults are
explicitly labelled synthetic and never counted as model observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.contracts_v2 import FrameRecordV2, LaneAlert, LanePositionEstimate


NUMERIC_FIELDS = (
    "lane_width_m", "center_offset_m", "left_clearance_m", "right_clearance_m",
    "left_intrusion_m", "right_intrusion_m", "correction_to_center_m",
    "heading_error_deg", "lateral_velocity_mps", "time_to_lane_crossing_s",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapt(sample_id: str, timestamp_ns: int, lane_count: int, *, calibration_valid: bool,
          fresh: bool, uncertainty_m: float | None = None) -> tuple[dict, dict]:
    if lane_count < 0 or timestamp_ns < 0:
        raise ValueError("invalid lane count or timestamp")
    reasons = ["NUMERIC_LANE_MODE_DISABLED", "NEAR_FIELD_COVERAGE_UNVERIFIED"]
    if not calibration_valid:
        reasons.append("CALIBRATION_INVALID")
    if not fresh:
        reasons.append("LANE_STALE")
    if lane_count == 0:
        reasons.append("NO_LANE_OBSERVED")
    if lane_count == 1:
        reasons.append("ONE_BOUNDARY_NO_CENTER")
    if uncertainty_m is not None and uncertainty_m > 0.10:
        reasons.append("UNCERTAINTY_ABOVE_10CM")
    observation_available = calibration_valid and fresh and lane_count > 0
    position = LanePositionEstimate(
        **{name: None for name in NUMERIC_FIELDS}, uncertainty_m=uncertainty_m,
        state="UNKNOWN", reason_codes=tuple(reasons), timestamp_ns=timestamp_ns,
    )
    alert = LaneAlert(side=None, position_severity="unknown", legal_severity="none",
        intrusion_cm=None, correction_direction=None, correction_cm_rounded=None,
        audio_allowed=False, haptic_allowed=False, reason_codes=tuple(reasons))
    frame = FrameRecordV2(frame_id=sample_id, timestamp_ns=timestamp_ns,
        lane_position=position, lane_alert=alert)
    record = json.loads(json.dumps(frame.to_dict(), allow_nan=False))
    if FrameRecordV2.from_dict(record) != frame:
        raise RuntimeError("contract v2 roundtrip failed")
    sidecar = {"frame_id": sample_id,
        "software_state": "READY_QUALITATIVE_ONLY" if observation_available else "DEGRADED_UNKNOWN",
        "observation_code": "LOOKAHEAD_OBSERVED_UNVERIFIED" if observation_available else "UNKNOWN",
        "metric_warning_allowed": False, "reason_codes": reasons}
    return record, sidecar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output_root.resolve()
    if output.exists():
        raise RuntimeError("output already exists; use new replay run ID")
    manifest = read(source / "manifest.json")
    if manifest.get("split_role") != "development":
        raise RuntimeError("only development source may be replayed")
    records, sidecars = [], []
    for model in ("clrnet", "laneatt"):
        paths = sorted((source / "predictions" / model).glob("*.json"))
        if len(paths) != 378:
            raise RuntimeError(f"{model} source coverage mismatch")
        for path in paths:
            pred = read(path)
            gt = read(source / "ground_truth/records" / path.name)
            if pred["sample_id"] != gt["sample_id"] or pred["image_sha256"] != gt["image_sha256"]:
                raise RuntimeError(f"frame identity/hash mismatch: {path.name}")
            identity = model + "__" + pred["sample_id"]
            record, sidecar = adapt(identity, round(gt["timestamp_seconds"] * 1e9), len(pred["pixel_lanes"]),
                                    calibration_valid=True, fresh=True)
            sidecar.update({"model": model, "source_prediction": str(path), "source_prediction_sha256": sha(path),
                            "image_sha256": pred["image_sha256"], "source_domain": "CARLA_DEVELOPMENT_SOFTWARE_ONLY"})
            records.append(record)
            sidecars.append(sidecar)
    output.mkdir(parents=True)
    (output / "frame_records.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records), encoding="utf-8")
    (output / "observation_sidecars.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in sidecars), encoding="utf-8")
    # Fault fixtures are separate from recorded model observations.
    sample = records[0]
    faults = {}
    for label, kwargs in {
        "invalid_calibration": {"calibration_valid": False, "fresh": True, "lane_count": 2},
        "stale_lane": {"calibration_valid": True, "fresh": False, "lane_count": 2},
        "one_boundary": {"calibration_valid": True, "fresh": True, "lane_count": 1},
        "high_uncertainty": {"calibration_valid": True, "fresh": True, "lane_count": 2, "uncertainty_m": 0.11},
    }.items():
        record, sidecar = adapt(sample["frame_id"] + "__fault_" + label, sample["timestamp_ns"], **kwargs)
        faults[label] = {"fixture_origin": "INJECTED_SOFTWARE_FAULT_NOT_MODEL_METRIC", "frame": record, "sidecar": sidecar}
    (output / "fault_fixtures.json").write_text(json.dumps(faults, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {"schema": "lane-phase-e-qualitative-replay-v1", "status": "DESKTOP_SOFTWARE_PASS",
        "source_run": str(source), "source_manifest_sha256": sha(source / "manifest.json"),
        "recorded_frames": len(records), "per_model": {model: 378 for model in ("clrnet", "laneatt")},
        "ready_qualitative_only": sum(s["software_state"] == "READY_QUALITATIVE_ONLY" for s in sidecars),
        "degraded_unknown": sum(s["software_state"] == "DEGRADED_UNKNOWN" for s in sidecars),
        "numeric_metric_fields_non_null": 0, "lane_audio_or_haptic_enabled": False,
        "risk_score_generated": False, "android_device_tested": False,
        "files": {name: {"path": str(output / name), "sha256": sha(output / name)} for name in
                  ("frame_records.jsonl", "observation_sidecars.jsonl", "fault_fixtures.json")}}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "frames": len(records), "output": str(output)}))


if __name__ == "__main__":
    main()
