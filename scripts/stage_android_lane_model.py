from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adas_baselines.manifests import load_manifest, validate_manifest_files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _copy_verified(source: Path, expected_hash: str, target: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    actual = sha256(source)
    if actual != expected_hash:
        raise ValueError(f"source hash mismatch: {source}")
    if target.is_file() and sha256(target) == actual:
        return actual
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    shutil.copy2(source, temporary)
    if sha256(temporary) != actual:
        temporary.unlink(missing_ok=True)
        raise IOError(f"staged copy hash mismatch: {target}")
    temporary.replace(target)
    return actual


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact_path(manifest_path: Path, relative_path: str) -> Path:
    root = manifest_path.parent.resolve()
    artifact = (root / relative_path).resolve()
    if not artifact.is_relative_to(root):
        raise ValueError(f"detector artifact escapes run root: {relative_path}")
    return artifact


def _validate_decoder_spec(path: Path) -> dict[str, Any]:
    decoder = _read(path)
    required = {"schema", "output_names", "box_format", "coordinate_space", "class_order"}
    missing = sorted(required - set(decoder))
    if missing:
        raise ValueError(f"detector decoder spec misses fields: {', '.join(missing)}")
    if decoder["schema"] != "detection-decoder-v1":
        raise ValueError("unsupported detector decoder schema")
    output_names = decoder["output_names"]
    if not isinstance(output_names, list) or not output_names or any(
        not isinstance(name, str) or not name.strip() for name in output_names
    ):
        raise ValueError("detector decoder output_names must be non-empty strings")
    if decoder["box_format"] != "xyxy":
        raise ValueError("detector decoder must emit xyxy boxes")
    if decoder["coordinate_space"] != "original_image_pixels":
        raise ValueError("detector decoder must restore boxes to original_image_pixels")
    class_order = decoder["class_order"]
    if not isinstance(class_order, list) or not class_order or any(
        not isinstance(label, str) or not label.strip() for label in class_order
    ):
        raise ValueError("detector decoder class_order must contain non-empty strings")
    if len(set(class_order)) != len(class_order):
        raise ValueError("detector decoder class_order must not contain duplicates")
    for field in ("confidence_threshold", "nms_iou_threshold"):
        value = decoder.get(field)
        if value is not None and (
            type(value) not in (int, float)
            or not math.isfinite(float(value))
            or not 0 <= float(value) <= 1
        ):
            raise ValueError(f"detector decoder {field} must be within [0, 1]")
    return decoder


def _validate_detector_handoff(
    manifest_path: Path,
    detector_onnx: Path | None,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    errors = validate_manifest_files(manifest_path)
    if errors:
        raise ValueError("invalid detector run manifest: " + "; ".join(errors))
    manifest = load_manifest(manifest_path)
    deployment = manifest.metadata.get("deployment")
    if not isinstance(deployment, dict):
        raise ValueError("detector run manifest misses metadata.deployment")
    if deployment.get("status") != "frozen":
        raise ValueError("detector handoff is not frozen")
    if deployment.get("selection_split") != "validation":
        raise ValueError("detector handoff must declare validation selection")
    if deployment.get("test_used_for_selection") is not False:
        raise ValueError("detector handoff must declare test_used_for_selection=false")

    required_artifacts = ("model", "config", "decoder_spec")
    missing = [name for name in required_artifacts if name not in manifest.artifacts]
    if missing:
        raise ValueError(f"detector run manifest misses artifacts: {', '.join(missing)}")
    model_relative = manifest.artifacts["model"]
    config_relative = manifest.artifacts["config"]
    decoder_relative = manifest.artifacts["decoder_spec"]
    model_path = _artifact_path(manifest_path, model_relative)
    config_path = _artifact_path(manifest_path, config_relative)
    decoder_path = _artifact_path(manifest_path, decoder_relative)
    if model_path.suffix.lower() != ".onnx":
        raise ValueError("detector model artifact must be ONNX")
    model_hash = manifest.file_hashes[model_relative]
    if detector_onnx is not None and sha256(detector_onnx) != model_hash:
        raise ValueError("detector ONNX does not match the frozen run manifest")
    config_hash = manifest.file_hashes[config_relative]
    if config_hash != manifest.experiment.config_sha256:
        raise ValueError("detector config artifact does not match experiment.config_sha256")
    decoder = _validate_decoder_spec(decoder_path)
    return {
        "model_path": model_path,
        "model_hash": model_hash,
        "model_type": manifest.experiment.model_variant,
        "run_manifest": str(manifest_path.resolve()),
        "run_manifest_sha256": sha256(manifest_path),
        "run_id": manifest.run_id,
        "contract_version": manifest.contract_version,
        "source_revision": manifest.experiment.git_revision,
        "config": str(config_path),
        "config_sha256": config_hash,
        "preprocessing": manifest.experiment.preprocessing,
        "preprocessing_sha256": _json_sha256(manifest.experiment.preprocessing),
        "decoder_spec": str(decoder_path),
        "decoder_sha256": manifest.file_hashes[decoder_relative],
        "coordinate_space": decoder["coordinate_space"],
        "box_format": decoder["box_format"],
        "class_order": decoder["class_order"],
    }


def stage(
    *,
    deployment_manifest: Path,
    role: str,
    assets_root: Path,
    detector_onnx: Path | None,
    detector_run_manifest: Path | None = None,
) -> dict[str, Any]:
    deployment = _read(deployment_manifest)
    roles = deployment.get("roles")
    if not isinstance(roles, dict) or role not in roles:
        raise ValueError(f"unknown deployment role: {role}")
    selected = roles[role]
    if selected.get("decision") != "frozen":
        raise ValueError(f"role is not frozen: {role}")
    model_id = str(selected["model_id"])
    if model_id != "ufld-r18":
        raise ValueError("current Android lane runtime supports only the frozen UFLD-R18 fallback")
    lane_source = Path(str(selected["onnx"]))
    lane_target = assets_root / "lane_detector.onnx"
    lane_hash = _copy_verified(lane_source, str(selected["onnx_sha256"]), lane_target)
    models: dict[str, Any] = {
        "lane": {
            "path": "models/lane_detector.onnx",
            "sha256": lane_hash,
            "model_type": model_id,
        }
    }
    if detector_onnx is not None and detector_run_manifest is None:
        raise ValueError("detector run manifest is required before staging an external detector")
    if detector_run_manifest is None:
        detector_handoff = None
    else:
        detector_handoff = _validate_detector_handoff(detector_run_manifest, detector_onnx)
    detector_evidence = None
    if detector_handoff is not None:
        detector_target = assets_root / "object_detector.onnx"
        detector_hash = _copy_verified(
            detector_handoff["model_path"],
            detector_handoff["model_hash"],
            detector_target,
        )
        models["detector"] = {
            "path": "models/object_detector.onnx",
            "sha256": detector_hash,
            "model_type": detector_handoff["model_type"],
        }
        detector_evidence = {
            **detector_handoff,
            "source": str(detector_handoff["model_path"]),
            "asset": str(detector_target.resolve()),
            "sha256": detector_hash,
        }
        detector_evidence.pop("model_path")
        detector_evidence.pop("model_hash")
    manifest = {"protocol_version": "1.0", "models": models}
    manifest_path = assets_root / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "schema": "quan-android-model-staging-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ready_for_full_apk_build" if detector_evidence is not None else "ready_for_lane_only_apk_build",
        "deployment_manifest": str(deployment_manifest.resolve()),
        "deployment_manifest_sha256": sha256(deployment_manifest),
        "role": role,
        "lane": {
            "model_id": model_id,
            "source": str(lane_source.resolve()),
            "asset": str(lane_target.resolve()),
            "sha256": lane_hash,
        },
        "detector": detector_evidence,
        "models_manifest": str(manifest_path.resolve()),
        "models_manifest_sha256": sha256(manifest_path),
        "ready_state_allowed": detector_evidence is not None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage frozen lane assets for the Android APK.")
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--role", choices=("android_balanced", "fallback"), default="fallback")
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--detector-onnx", type=Path)
    parser.add_argument("--detector-run-manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = stage(
        deployment_manifest=args.deployment_manifest,
        role=args.role,
        assets_root=args.assets_root,
        detector_onnx=args.detector_onnx,
        detector_run_manifest=args.detector_run_manifest,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(args.report)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
