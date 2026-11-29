"""Acceptance: all validation scripts expose --help."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = [
    "eval_yolo_onnx_bdd.py",
    "eval_pc_detectors_bdd.py",
    "eval_kitti_cross_domain.py",
    "object_report.py",
    "phone_parity.py",
    "export_vehicle_type_onnx.py",
    "eval_phone_type_range.py",
    "int8_accuracy_parity.py",
    "lane_events_a73.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_help(script: str):
    path = REPO / "scripts" / "validation" / script
    env = {**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.run(
        [sys.executable, str(path), "--help"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage" in proc.stdout.lower() or "usage" in proc.stderr.lower()


@pytest.mark.parametrize("script", SCRIPTS)
def test_build_parser_importable(script: str):
    path = REPO / "scripts" / "validation" / script
    spec = importlib.util.spec_from_file_location(script.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert hasattr(mod, "build_parser")
    help_text = mod.build_parser().format_help()
    assert "--help" in help_text or "usage" in help_text.lower()
