"""addendum 75c collector (synthetic run folder)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
import lyne_phone_collect as lc  # noqa: E402


def _run(d: Path) -> None:
    d.mkdir(parents=True)
    pd.DataFrame({"t_ns": [0, 100_000_000], "frame_id": [1, 2], "video_ms": [0, 100], "level": [0, 1], "is_lead": [1, 1]}).to_csv(d / "tracks.csv", index=False)
    pd.DataFrame({"frame_id": [0, 3, 6], "video_ms": [0, 100, 200], "submit_wall_ms": [0, 100, 200], "result_wall_ms": [50, 150, 260],
                  "fusion_now_ms": [50, 150, 260]}).to_csv(d / "frames.csv", index=False)
    pd.DataFrame({"wall_ms": [0, 3_600_000], "fps": [10, 10], "total_ms": [50, 50], "object_ms": [48, 48], "lines_ms": [1, 1], "lane_ms": [130, 130],
                  "sign_ms": [1, 1], "dropped": [0, 10], "processed": [0, 30], "backend": "NNAPI", "tier": "B", "input": 256,
                  "thermal": ["none", "light"], "degrade": [0, 1], "battery": [90, 80], "batt_temp_c": [30, 31]}).to_csv(d / "perf.csv", index=False)
    pd.DataFrame({"when": ["start", "end"], "level": [90, 80], "ac": "false", "usb": "false", "temp_c": [30, 31]}).to_csv(d / "host_power.csv", index=False)
    (d / "DONE").write_text("eos")


def test_collect_layout_and_runtime(tmp_path):
    _run(tmp_path / "src" / "20261004_082052")
    (tmp_path / "src" / "20261004_092055.attempt1").mkdir()           # attempt folders are skipped
    rt = tmp_path / "rt.json"
    assert lc.main(["--src", str(tmp_path / "src"), "--dst", str(tmp_path / "dst"), "--runtime", str(rt)]) == 0
    d = tmp_path / "dst" / "T_20261004_082052"
    assert (d / "tracks.csv").is_file() and json.loads((d / "headless.json").read_text())["video"] == "LaneTeach_20261004_082052.mp4"
    r = json.loads(rt.read_text())["per_run"][0]
    assert r["fps"] == 15.0 and r["lat_p50_ms"] == 50.0 and r["dropped_share"] == 0.25
    assert r["thermal_min"] == round(1 / 60, 1) and r["battery_pct_per_h"] == 10.0
