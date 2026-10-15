"""INT-01/INT-02 report fields: mask_attach on parallel detect tracks + report helpers."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import make_fixtures  # noqa: E402
import parallel_perception as PP  # noqa: E402
from checks import int_02  # noqa: E402


def _detect_rows_with_attached_mask(frames: int = 8) -> list[dict]:
    """Detect-task rows carrying seg masks (mask_attach), matching out03_mask_attach shape."""
    rows = make_fixtures._track_rows("yolov8s", "segment", frames=frames)
    for row in rows:
        row["model"]["model_id"] = "yolov8s"
        row["model"]["task"] = "detect"
    return rows


def _write_int02_sub(tmp: Path, *, with_mask_meta: bool) -> Path:
    sub = tmp / ("with_mask" if with_mask_meta else "no_mask")
    parallel = sub / "parallel"
    parallel.mkdir(parents=True)
    make_fixtures._w(parallel / "track_frames.jsonl", _detect_rows_with_attached_mask())
    make_fixtures._w(parallel / "track_range_risk.jsonl", make_fixtures._range_rows())
    if with_mask_meta:
        make_fixtures._w(
            parallel / "parallel_D.json",
            {
                "schema": "object-rv2-parallel-v3",
                "dummy": False,
                "models_meta": {
                    "mask": {
                        "model_id": "yolov8s-seg",
                        "weights_sha256": make_fixtures.H64,
                    }
                },
            },
        )
    return sub


def test_int02_detect_mask_attach_fails_without_models_meta(tmp_path: Path):
    sub = _write_int02_sub(tmp_path, with_mask_meta=False)
    r = int_02(sub, "integration")
    assert r.status == "FAIL", r.details
    assert any("detect model must emit mask" in d for d in r.details)


def test_int02_detect_mask_attach_passes_with_parallel_d_mask_meta(tmp_path: Path):
    sub = _write_int02_sub(tmp_path, with_mask_meta=True)
    r = int_02(sub, "integration")
    assert r.status == "PASS", r.details


def test_report_field_helpers_without_gpu():
    """Factor-out helpers for report keys; no real ONNX session / GPU required."""
    peak = PP._gpu_peak_allocated_mb_torch()
    assert peak is None or isinstance(peak, float)

    empty = SimpleNamespace(backend=None)
    assert PP._lane_onnx_providers_active(empty) == []

    no_session = SimpleNamespace(backend=SimpleNamespace())
    assert PP._lane_onnx_providers_active(no_session) == []

    class _Sess:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    with_sess = SimpleNamespace(backend=SimpleNamespace(session=_Sess()))
    assert PP._lane_onnx_providers_active(with_sess) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
