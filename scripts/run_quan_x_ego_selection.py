"""X2 image-only ego-side selection on frozen CLRNet predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from scripts.quan_x_ego_selector import CausalNearestCenter, select_nearest_center
from scripts.validate_quan_carla_roadline_dynamic import sha


def run(protocol_path: Path, inference_path: Path, capture_path: Path,
        output_dir: Path, *, selected_variant: str | None = None) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    inference = json.loads(inference_path.read_text(encoding="utf-8-sig"))
    capture = json.loads(capture_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-x0-clrnet-ego-selector-protocol-v1"
            or protocol.get("status") != "PRE_REGISTERED_CLARIFIED_BEFORE_X_INFERENCE"
            or protocol.get("warning_enabled") is not False
            or inference.get("model") != "clrnet"
            or inference.get("record_total", inference.get("prediction_record_total")) != 30
            or inference.get("capture_sha256") != sha(capture_path)
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("frame_count") != 30):
        raise RuntimeError("X selector source/protocol mismatch")
    development = selected_variant is None
    if development:
        if (capture["map"] != "Carla/Maps/Town04_Opt"
                or capture["route"]["road_id"] != 5):
            raise RuntimeError("X development capture mismatch")
        variants = ("nearest_center", "causal_nearest_center")
    else:
        plan = protocol["unseen_confirmation"]
        if (selected_variant not in ("nearest_center", "causal_nearest_center")
                or capture["map"] != "Carla/Maps/" + plan["map"]
                or capture["route"]["road_id"] != plan["road_id"]
                or capture["seed"] != plan["seed"]
                or capture["weather"] != plan["weather"]):
            raise RuntimeError("X confirmation scope mismatch")
        variants = (selected_variant,)
    paths = sorted(p for p in inference_path.parent.glob("*.json")
                   if p.name not in ("inference_manifest.json", "inference_incomplete.json"))
    listing = hashlib.sha256("".join(p.name + ":" + sha(p) + "\n" for p in paths).encode()).hexdigest()
    if len(paths) != 30 or listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("X frozen prediction listing mismatch")
    output_dir.mkdir(parents=True)
    all_paths = []
    combinations = []
    try:
        for variant in variants:
            directory = output_dir / variant
            directory.mkdir()
            tracker = CausalNearestCenter(max_jump_px=120, max_age_ns=300_000_000)
            variant_paths = []
            for frame in capture["rows"]:
                sample = frame["sample_id"]
                pred_path = inference_path.parent / (sample + ".json")
                pred = json.loads(pred_path.read_text(encoding="utf-8"))
                rgb_path = capture_path.parent / (sample + "_rgb.png")
                if (sha(rgb_path) != frame["files"][rgb_path.name]
                        or pred["sample_id"] != sample
                        or pred["timestamp_ns"] != frame["timestamp_ns"]
                        or pred["source_rgb_sha256"] != sha(rgb_path)
                        or pred["coordinates_status"] != "VALID"
                        or pred["invalid_lanes"]
                        or pred["warning_enabled"] is not False):
                    raise RuntimeError("X model output/RGB binding mismatch")
                result = (select_nearest_center(pred["candidates"], width=1640,
                                                height=590, ambiguity_margin_px=20)
                          if variant == "nearest_center" else
                          tracker.select(pred["candidates"],
                                         timestamp_ns=frame["timestamp_ns"],
                                         width=1640, height=590))
                record = {"schema": "quan-x2-ego-selector-record-v1",
                          "variant": variant, "sample_id": sample,
                          "frame_index": frame["frame_index"],
                          "timestamp_ns": frame["timestamp_ns"],
                          "model_prediction_sha256": sha(pred_path),
                          "source_rgb_sha256": sha(rgb_path),
                          "candidate_count": pred["candidate_count"],
                          "selected_indices": result["selected_indices"],
                          "anchor_x_px": result["anchor_x_px"],
                          "reason_codes": result["reason_codes"],
                          "numeric_ready": False, "warning_enabled": False}
                path = directory / (sample + ".json")
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(record, stream, allow_nan=False)
                    stream.write("\n")
                variant_paths.append(path)
                all_paths.append(path)
            combinations.append({"variant": variant, "frame_count": len(variant_paths),
                                 "prediction_listing_sha256": hashlib.sha256("".join(
                                     p.name + ":" + sha(p) + "\n" for p in variant_paths
                                 ).encode()).hexdigest()})
        report = {"schema": "quan-x2-ego-selector-inference-v1",
                  "status": "DEVELOPMENT_SELECTION_COMPLETE" if development else
                            "CONFIRMATION_SELECTION_COMPLETE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "Town04 development" if development else
                                 "one CARLA Town05 road9 confirmation episode",
                  "protocol_sha256": sha(protocol_path),
                  "model_inference_sha256": sha(inference_path),
                  "capture_sha256": sha(capture_path), "script_sha256": sha(Path(__file__)),
                  "record_total": len(all_paths), "combinations": combinations,
                  "predictor_inputs": ["model output", "causal timestamp"],
                  "predictor_excluded_inputs": ["CARLA map", "semantic", "pose", "depth", "legal labels"],
                  "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(json.dumps(
            report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(exc), "records_saved": len(all_paths)},
            indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "inference", "capture", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--selected-variant", choices=("nearest_center", "causal_nearest_center"))
    args = parser.parse_args()
    result = run(args.protocol, args.inference, args.capture, args.output_dir,
                 selected_variant=args.selected_variant)
    print(json.dumps({"status": result["status"], "record_total": result["record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
