"""The Windows launcher must print JSON even with a legacy console codec."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def test_preflight_json_survives_cp1252_console_and_unicode_path(tmp_path: Path):
    repo = Path(__file__).resolve().parents[2]
    manifest = tmp_path / "Đồ án" / "missing.json"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    completed = subprocess.run(
        [sys.executable, str(repo / "scripts" / "run_quan_lane_demo.py"),
         "--manifest", str(manifest), "--artifact-root", str(tmp_path), "preflight"],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    payload = json.loads(completed.stdout)
    assert payload["status"] == "blocked"
    assert payload["manifest"] == str(manifest)
    assert "UnicodeEncodeError" not in completed.stderr


def test_preflight_reports_missing_optional_deps_as_json(tmp_path: Path):
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, "-S", str(repo / "scripts" / "run_quan_lane_demo.py"),
         "--artifact-root", str(tmp_path), "preflight"],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    assert "PYTHON_DEPENDENCY_MISSING" in report["blockers"]
    assert "cv2" in report["missing_modules"]
    assert "ModuleNotFoundError" not in completed.stderr
