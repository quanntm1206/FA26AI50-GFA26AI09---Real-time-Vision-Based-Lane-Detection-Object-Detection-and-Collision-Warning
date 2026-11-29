"""Run frozen CLRNet ONNX on continuous CARLA pilot frames (WSL lane env).

Writes a new prediction directory; never reads CARLA ground truth as model input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.intrusion import CameraProfile
from scripts.evaluate_quan_carla_metric import choose_ego_boundaries, windows_to_wsl


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_new(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    import onnxruntime as ort
    from scripts.export_quan_lane_onnx import _load_clrnet, _preprocess_image

    run = args.run_root.resolve()
    cap = read(run / "capture_report.json")
    source = read(args.source_manifest)
    model = source["models"]["clrnet-r18"]
    deployment = read(args.deployment_manifest)
    export = read(windows_to_wsl(deployment["roles"]["desktop_accuracy"]["export_report"]))
    checkpoint, config = Path(export["checkpoint"]), Path(export["config"])
    onnx = windows_to_wsl(model["onnx"])
    for path, expected in ((checkpoint, model["checkpoint_sha256"]),
                           (config, model["config_sha256"]), (onnx, model["onnx_sha256"])):
        if sha(path) != expected:
            raise RuntimeError(f"frozen model hash mismatch: {path}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable; no silent CPU fallback")
    loaded, _, _, decode, metadata = _load_clrnet(ROOT, args.data_root, checkpoint, config)
    del loaded
    session = ort.InferenceSession(str(onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX provider fell back")
    camera = cap["camera"]
    f = camera["width"] / (2 * __import__("math").tan(__import__("math").radians(camera["fov_deg"]) / 2))
    profile = CameraProfile("carla-continuous", camera["width"], camera["height"], f, f,
        camera["width"] / 2, camera["height"] / 2, (0, 0, 0, 0, 0), camera["mount_z_m"],
        -camera["mount_pitch_deg"], 0.0, 0.0, camera["mount_x_m"], "CARLA_frozen", 0.0)
    records = sorted((run / "records").glob("*.json"))
    if len(records) != cap["frame_count"]:
        raise RuntimeError("capture coverage mismatch")
    if args.max_frames:
        records = records[:args.max_frames]
    count = 0
    for path in records:
        row = read(path)
        image = windows_to_wsl(row["image_path"])
        if sha(image) != row["image_sha256"]:
            raise RuntimeError(f"image hash mismatch: {row['sample_id']}")
        destination = run / "predictions" / "clrnet" / path.name
        if destination.exists():
            old = read(destination)
            if old.get("image_sha256") != row["image_sha256"] or old.get("model_sha256") != model["onnx_sha256"]:
                raise RuntimeError(f"prediction identity mismatch: {destination}")
            continue
        started = time.perf_counter()
        tensor = _preprocess_image("clrnet", image, metadata)
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        pixel_lanes = decode(outputs)
        left, right = choose_ego_boundaries(pixel_lanes, profile, 2.0, 5.0, 30.0)
        dump_new(destination, {"sample_id": row["sample_id"], "episode_id": row["episode_id"],
            "frame_index": row["frame_index"], "timestamp_ns": row["timestamp_ns"],
            "image_sha256": row["image_sha256"], "model_sha256": model["onnx_sha256"],
            "pixel_lanes": [[[float(v) for v in p[:2]] for p in lane] for lane in pixel_lanes],
            "left_ground_points_m": left, "right_ground_points_m": right,
            "inference_total_ms": (time.perf_counter() - started) * 1000})
        count += 1
        if count % 100 == 0:
            print(f"clrnet: {count}/{len(records)} new frames", flush=True)
    print(json.dumps({"status": "INFERENCE_COMPLETE", "processed": len(records), "new": count,
        "model_sha256": model["onnx_sha256"], "claim_scope": "CARLA pilot only"}))
    if len(records) == cap["frame_count"]:
        prediction_paths = sorted(path for path in (run / "predictions/clrnet").glob("*.json")
                                  if path.name != "inference_manifest.json")
        if len(prediction_paths) != len(records):
            raise RuntimeError("full-run prediction coverage mismatch")
        camera_digest = hashlib.sha256(json.dumps(camera, sort_keys=True).encode("utf-8")).hexdigest()
        listing_digest = hashlib.sha256("".join(path.name + ":" + sha(path) + "\n" for path in prediction_paths).encode("utf-8")).hexdigest()
        evidence = {"schema": "carla-continuous-clrnet-inference-v1",
            "capture_report_sha256": sha(run / "capture_report.json"),
            "camera_config_sha256": camera_digest,
            "source_manifest_sha256": sha(args.source_manifest),
            "model_sha256": model["onnx_sha256"],
            "prediction_count": len(prediction_paths),
            "prediction_listing_sha256": listing_digest,
            "provider": session.get_providers()[0], "checkpoint_downloaded": False}
        manifest_path = run / "predictions/clrnet/inference_manifest.json"
        if manifest_path.exists():
            if read(manifest_path) != evidence:
                raise RuntimeError("existing inference manifest mismatch")
        else:
            dump_new(manifest_path, evidence)


if __name__ == "__main__":
    main()
