"""carla_determinism prefix compare on synthetic capture dirs (no CARLA)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_DET = _REPO / "scripts/risk/carla_determinism.py"


def _load_det():
    spec = importlib.util.spec_from_file_location("carla_determinism", _DET)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_capture(root: Path, rows: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "frames.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return root


def _base_rows():
    return [
        {
            "episode": "ep000",
            "frame_id": "ep000_000000",
            "t_s": 0.0,
            "gt_gap_m": 40.0,
            "gt_speed_mps": 10.0,
            "lead_speed_mps": 10.0,
            "ped_lateral_m": None,
            "ego_braking": False,
        },
        {
            "episode": "ep000",
            "frame_id": "ep000_000001",
            "t_s": 0.1,
            "gt_gap_m": 39.0,
            "gt_speed_mps": 10.0,
            "lead_speed_mps": 10.0,
            "ped_lateral_m": None,
            "ego_braking": False,
        },
        {
            "episode": "ep000",
            "frame_id": "ep000_000002",
            "t_s": 0.2,
            "gt_gap_m": 38.0,
            "gt_speed_mps": 10.0,
            "lead_speed_mps": 9.5,
            "ped_lateral_m": None,
            "ego_braking": True,
        },
    ]


def test_determinism_identical_prefix(tmp_path: Path):
    mod = _load_det()
    rows = _base_rows()
    a = _write_capture(tmp_path / "a", rows)
    # pass2 continues after braking with different gap — prefix must still match
    rows_b = list(rows) + [
        {
            "episode": "ep000",
            "frame_id": "ep000_000003",
            "t_s": 0.3,
            "gt_gap_m": 1.0,
            "gt_speed_mps": 2.0,
            "lead_speed_mps": 0.0,
            "ped_lateral_m": None,
            "ego_braking": True,
        },
    ]
    b = _write_capture(tmp_path / "b", rows_b)
    report = mod.compare_capture_dirs(a, b, tol=1e-3)
    assert report["ok"] is True
    assert report["n_ok"] == 1
    assert report["episodes"][0]["prefix_len"] == 2


def test_determinism_perturbed_gap(tmp_path: Path):
    mod = _load_det()
    rows_a = _base_rows()
    rows_b = _base_rows()
    rows_b[1] = dict(rows_b[1])
    rows_b[1]["gt_gap_m"] = 39.0 + 0.01  # > 1e-3
    a = _write_capture(tmp_path / "a", rows_a)
    b = _write_capture(tmp_path / "b", rows_b)
    report = mod.compare_capture_dirs(a, b, tol=1e-3)
    assert report["ok"] is False
    assert report["n_mismatch"] == 1
    assert report["episodes"][0]["n_diffs"] >= 1


def test_determinism_cli_writes_json(tmp_path: Path):
    mod = _load_det()
    rows = _base_rows()
    a = _write_capture(tmp_path / "a", rows)
    b = _write_capture(tmp_path / "b", rows)
    out = tmp_path / "report.json"
    rc = mod.main(["--a", str(a), "--b", str(b), "--out", str(out)])
    assert rc == 0
    with out.open(encoding="utf-8") as f:
        report = json.load(f)
    assert report["ok"] is True
