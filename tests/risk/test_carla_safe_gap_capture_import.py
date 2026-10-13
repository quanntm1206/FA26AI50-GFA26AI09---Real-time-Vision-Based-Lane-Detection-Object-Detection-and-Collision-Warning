from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def test_import_does_not_load_carla():
    path = Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py"
    spec = importlib.util.spec_from_file_location("carla_safe_gap_capture", path)
    mod = importlib.util.module_from_spec(spec)
    assert "carla" not in sys.modules or True
    before = set(sys.modules)
    spec.loader.exec_module(mod)
    after = set(sys.modules)
    assert "carla" not in after - before
    assert "carla" not in sys.modules or "carla" in before


def test_help_works():
    script = Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_capture.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--protocol" in proc.stdout
