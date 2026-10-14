"""Acceptance: route_probe --help works without CARLA."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / "scripts" / "lane" / "rv3_h4v2" / "route_probe.py"


def test_route_probe_help_no_carla():
    proc = subprocess.run(
        [sys.executable, str(PROBE), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    out = (proc.stdout or "").lower()
    assert "town06" in out or "probe" in out
    err = proc.stderr or ""
    assert "ModuleNotFoundError" not in err
    assert "No module named 'carla'" not in err
