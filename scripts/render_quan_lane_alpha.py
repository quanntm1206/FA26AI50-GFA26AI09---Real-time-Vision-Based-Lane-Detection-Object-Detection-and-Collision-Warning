"""Render a qualitative Desktop Lane Alpha from frozen ONNX replay records.

This is a viewer, not a new inference/evaluation run. Software-fixture ground
projection is never presented as measured centimetres or a risk warning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"object required: {path}")
    return result


def parse_lanes(path: Path, width: int, height: int) -> list[list[tuple[float, float]]]:
    lanes: list[list[tuple[float, float]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(part) for part in line.split()]
        if not values:
            continue
        if len(values) % 2:
            raise ValueError(f"odd lane coordinate count: {path}")
        points = list(zip(values[::2], values[1::2], strict=True))
        if not all(0 <= x < width and 0 <= y < height for x, y in points):
            raise ValueError(f"lane points leave original-image coordinate space: {path}")
        if len(points) >= 2:
            lanes.append(points)
    return lanes


def validate_sources(fixture: dict[str, Any], records: list[dict[str, Any]], report: dict[str, Any],
                     fixture_path: Path, report_path: Path, deployment_path: Path) -> dict[str, Any]:
    if fixture.get("schema") != "quan-step-c-replay-fixture-v1" or fixture.get("evidence_domain") != "recorded_replay":
        raise ValueError("frozen recorded replay fixture required")
    provenance = fixture.get("provenance", {})
    if provenance.get("projection_profile", {}).get("kind") != "software_fixture":
        raise ValueError("this viewer only accepts the labelled software projection fixture")
    if report.get("status") != "recorded_replay_pass" or report.get("source_fixture_sha256") != sha256(fixture_path):
        raise ValueError("frozen replay report/fixture mismatch")
    frames = fixture.get("frames", [])
    if len(frames) != len(records) or report.get("frame_count") != len(frames) or not frames:
        raise ValueError("replay frame/record coverage mismatch")
    validation_ref = provenance.get("validation_report", {})
    validation_path = Path(validation_ref.get("path", ""))
    if not validation_path.is_file() or sha256(validation_path) != validation_ref.get("sha256"):
        raise ValueError("frozen ONNX validation report hash mismatch")
    validation = read_json(validation_path)
    if validation.get("status") != "pass" or validation.get("coverage", {}).get("observed") != 9675 or \
            validation.get("onnx_sha256") != provenance.get("onnx_sha256") or \
            validation.get("selection_split") != "validation" or validation.get("test_used_for_selection") is not False:
        raise ValueError("ONNX validation provenance is not accepted")
    projection_ref = provenance["projection_profile"]
    projection_path = Path(projection_ref.get("path", ""))
    if not projection_path.is_file() or sha256(projection_path) != projection_ref.get("sha256"):
        raise ValueError("projection software-fixture hash mismatch")
    deployment = read_json(deployment_path)
    role = deployment.get("roles", {}).get("desktop_accuracy", {})
    if role.get("model_id") != validation.get("model_id") or role.get("onnx_sha256") != provenance.get("onnx_sha256") or \
            role.get("decision") != "frozen" or not role.get("config_sha256") or not role.get("source_revision"):
        raise ValueError("desktop deployment model/config provenance mismatch")
    source_frames = provenance.get("source_frames", [])
    lane_predictions = provenance.get("lane_predictions", [])
    if len(source_frames) != len(frames) or len(lane_predictions) != len(frames):
        raise ValueError("source image/prediction provenance coverage mismatch")
    last_timestamp = -1
    for index, (frame, record) in enumerate(zip(frames, records, strict=True)):
        if record.get("contract_version") != "2.0" or record.get("frame_id") != frame.get("frame_id") or \
                record.get("timestamp_ns") != frame.get("timestamp_ns"):
            raise ValueError(f"frame/contract mismatch at {index}")
        timestamp = frame["timestamp_ns"]
        if type(timestamp) is not int or timestamp <= last_timestamp:
            raise ValueError("recorded replay timestamps must be strictly monotonic")
        last_timestamp = timestamp
        for source, key in ((source_frames[index], "source_image"), (lane_predictions[index], "lane_prediction")):
            if source != frame.get(key):
                raise ValueError(f"source reference mismatch at {index}: {key}")
            path = Path(source.get("path", ""))
            if not path.is_file() or sha256(path) != source.get("sha256"):
                raise ValueError(f"source hash mismatch at {index}: {key}")
    return {"validation_report": str(validation_path), "validation_report_sha256": sha256(validation_path),
            "onnx_sha256": provenance["onnx_sha256"], "projection_profile_sha256": provenance["projection_profile"]["sha256"],
            "source_revision": role["source_revision"], "config_sha256": role["config_sha256"],
            "model_id": validation.get("model_id"), "deployment_manifest": str(deployment_path),
            "deployment_manifest_sha256": sha256(deployment_path),
            "replay_report_sha256": sha256(report_path)}


def render_frame(image: Image.Image, lanes: list[list[tuple[float, float]]], record: dict[str, Any],
                 projection_kind: str) -> Image.Image:
    image = image.convert("RGB")
    header_px = 96
    canvas = Image.new("RGB", (image.width, image.height + header_px), (12, 18, 24))
    canvas.paste(image, (0, header_px))
    draw = ImageDraw.Draw(canvas)
    for lane in lanes:
        draw.line([(x, y + header_px) for x, y in lane], fill=(25, 230, 130), width=5)
    state = record["lane_position"]["state"]
    reasons = ",".join(record["lane_position"].get("reason_codes", [])) or "none"
    font = ImageFont.load_default(size=20)
    draw.text((16, 8), f"LANE {state} | {record['frame_id']}", fill=(255, 255, 255), font=font)
    draw.text((16, 38), f"{projection_kind}: NUMERIC OFF | RISK UNAVAILABLE", fill=(255, 210, 90), font=font)
    draw.text((16, 68), f"Reason codes: {reasons}", fill=(205, 215, 225), font=font)
    return canvas


def build_alpha(fixture_path: Path, records_path: Path, report_path: Path,
                deployment_path: Path, output_root: Path) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"new run_id required: {output_root}")
    fixture = read_json(fixture_path)
    report = read_json(report_path)
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("replay records must be JSON objects")
    sources = validate_sources(fixture, records, report, fixture_path, report_path, deployment_path)
    output_root.mkdir(parents=True)
    frames_root = output_root / "hud_frames"
    frames_root.mkdir()
    outputs = []
    gif_frames = []
    for index, (frame, record) in enumerate(zip(fixture["frames"], records, strict=True)):
        image_path = Path(frame["source_image"]["path"])
        prediction_path = Path(frame["lane_prediction"]["path"])
        with Image.open(image_path) as image:
            lanes = parse_lanes(prediction_path, image.width, image.height)
            rendered = render_frame(image, lanes, record, "software_fixture")
        path = frames_root / f"{index:03d}.jpg"
        rendered.save(path, format="JPEG", quality=88)
        gif_frames.append(rendered.resize((820, 343)).convert("P", palette=Image.Palette.ADAPTIVE))
        outputs.append({"index": index, "frame_id": frame["frame_id"], "timestamp_ns": frame["timestamp_ns"],
                        "source_image_sha256": frame["source_image"]["sha256"],
                        "frozen_prediction_sha256": frame["lane_prediction"]["sha256"],
                        "hud_frame": str(path), "hud_frame_sha256": sha256(path),
                        "lane_state": record["lane_position"]["state"],
                        "reason_codes": record["lane_position"].get("reason_codes", [])})
    gif_path = output_root / "lane_alpha.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
    summary = {
        "schema": "quan-desktop-lane-alpha-v1", "status": "qualitative_recorded_replay_pass",
        "frame_count": len(outputs), "source_fixture": str(fixture_path), "source_fixture_sha256": sha256(fixture_path),
        "source_records": str(records_path), "source_records_sha256": sha256(records_path),
        "source_report": str(report_path), **sources,
        "claim_scope": "frozen_onnx_predictions_with_software_projection_qualitative_only",
        "evidence_domain": "recorded_replay", "ground_truth_type": "none_for_metric_position",
        "numeric_lane_warning_allowed": False, "risk_warning_allowed": False,
        "live_object_range_dependency": "BLOCKED_DEPENDENCY", "device_evidence": "BLOCKED_DEVICE",
        "timestamp_source": "synthetic_monotonic_10hz_for_replay_only",
        "gif": str(gif_path), "gif_sha256": sha256(gif_path), "frames": outputs,
    }
    manifest = {
        "schema": "quan-lane-run-manifest-v1", "evidence_domain": summary["evidence_domain"],
        "ground_truth_type": summary["ground_truth_type"], "claim_scope": summary["claim_scope"],
        "model_hash": sources["onnx_sha256"], "calibration_hash": sources["projection_profile_sha256"],
        "protocol_version": "quan-step-c-replay-fixture-v1/contract-2.0",
        "source_revision": sources["source_revision"], "config_hash": sources["config_sha256"],
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_root / "run_request.json").write_text(json.dumps({"fixture": str(fixture_path),
        "records": str(records_path), "report": str(report_path), "output_root": str(output_root)}, indent=2) + "\n", encoding="utf-8")
    (output_root / "environment.json").write_text(json.dumps({"python": platform.python_version(),
        "pillow": pillow_version, "platform": platform.platform()}, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = build_alpha(args.fixture, args.records, args.report, args.deployment_manifest, args.output_root)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "output_root": str(args.output_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
