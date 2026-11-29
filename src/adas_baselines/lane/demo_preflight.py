"""Read-only preflight for the local qualitative Lane demo."""

from __future__ import annotations

import importlib
from pathlib import Path
import shutil
import sys
from typing import Any

REQUIRED_MODULES = ("cv2", "flask", "numpy", "onnxruntime", "PIL")


def _check_model_runtime(model: Path) -> dict[str, Any]:
    """Open and shape-check the frozen ONNX, without running an image inference."""
    from .demo_video import UfldOnnxPredictor

    predictor = UfldOnnxPredictor(model)
    providers = predictor.session.get_providers()
    if "CPUExecutionProvider" not in providers:
        raise ValueError("CPUExecutionProvider unavailable")
    return {"provider": "CPUExecutionProvider", "input": "images", "output": "logits"}


def _check_model_inference(model: Path) -> dict[str, Any]:
    """Run a synthetic black frame; this checks execution, never accuracy."""
    import numpy as np

    from .demo_video import UfldOnnxPredictor, qualitative_record

    predictor = UfldOnnxPredictor(model)
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    lanes, timing = predictor.infer(frame)
    qualitative_record(lanes, frame_id="preflight-synthetic", timestamp_ns=0,
                       width=160, height=90)
    if (not isinstance(timing, dict)
            or any(key not in timing or not np.isfinite(timing[key]) or timing[key] < 0
                   for key in ("preprocess_ms", "inference_ms", "postprocess_ms"))):
        raise ValueError("invalid synthetic inference timing")
    return {"synthetic_frame": "black_160x90_uint8",
            "claim_scope": "runtime_smoke_not_accuracy"}


def preflight_demo(
    manifest: Path, artifact_root: Path, *, min_free_bytes: int = 2 * 1024 ** 3,
) -> dict[str, Any]:
    """Report blockers without installing packages or changing model/data."""
    blockers: list[str] = []
    report: dict[str, Any] = {
        "schema": "quan-lane-demo-preflight-v1", "status": "blocked",
        "python": sys.version.split()[0], "manifest": str(manifest),
        "artifact_root": str(artifact_root), "minimum_free_bytes": min_free_bytes,
    }
    missing = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    if missing:
        blockers.append("PYTHON_DEPENDENCY_MISSING")
    report["missing_modules"] = missing
    model: Path | None = None
    if not missing:
        from .demo_video import verify_model_manifest

        try:
            model, digest = verify_model_manifest(manifest)
            report["model_path"] = str(model)
            report["model_sha256"] = digest
        except (OSError, ValueError, KeyError, TypeError) as exc:
            blockers.append("MODEL_MANIFEST_INVALID")
            report["model_error"] = type(exc).__name__ + ": " + str(exc)
    if model is not None and not missing:
        try:
            report["model_runtime"] = _check_model_runtime(model)
        except Exception as exc:
            blockers.append("MODEL_RUNTIME_INVALID")
            report["model_runtime_error"] = type(exc).__name__ + ": " + str(exc)
        else:
            try:
                report["model_inference"] = _check_model_inference(model)
            except Exception as exc:
                blockers.append("MODEL_INFERENCE_INVALID")
                report["model_inference_error"] = type(exc).__name__ + ": " + str(exc)
    root = Path(artifact_root).resolve()
    anchor = next((path for path in (root, *root.parents) if path.exists()), None)
    if anchor is None:
        blockers.append("ARTIFACT_ROOT_UNAVAILABLE")
    else:
        if not anchor.is_dir():
            blockers.append("ARTIFACT_ROOT_UNAVAILABLE")
        else:
            free = shutil.disk_usage(anchor).free
            report["free_bytes"] = free
            if free < min_free_bytes:
                blockers.append("DISK_SPACE_LOW")
    report["blockers"] = blockers
    report["status"] = "ready" if not blockers else "blocked"
    return report
