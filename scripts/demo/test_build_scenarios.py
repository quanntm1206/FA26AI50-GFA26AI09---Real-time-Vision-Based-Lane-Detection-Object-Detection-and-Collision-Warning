"""Tests for the GPS window cut of build_scenarios.py (no ffmpeg / Drive needed)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scenarios import cut_gps  # noqa: E402


def test_cut_gps_shifts_and_windows(tmp_path):
    src = tmp_path / "gps.csv"
    src.write_text("elapsed_ns,video_ms,speed_mps,lat,lon,bearing_deg\n"
                   + "".join(f"{i},{i * 1000},{i}.5,10.0,106.0,90\n" for i in range(0, 100)), encoding="utf-8")
    dst = tmp_path / "out.csv"
    n = cut_gps(src, dst, 30.0, 70.0)
    rows = list(csv.DictReader(dst.open(encoding="utf-8")))
    assert n == len(rows) == 43  # video_ms 29000..71000 -> clip -1000..41000
    assert rows[0]["video_ms"] == "-1000" and rows[-1]["video_ms"] == "41000"
    assert rows[1]["speed_mps"] == "30.5"  # clip t=0 is source t=30 s
    assert list(rows[0].keys()) == ["elapsed_ns", "video_ms", "speed_mps", "lat", "lon", "bearing_deg"]


def test_cut_gps_requires_columns(tmp_path):
    src = tmp_path / "gps.csv"
    src.write_text("t,speed\n1,2\n", encoding="utf-8")
    try:
        cut_gps(src, tmp_path / "o.csv", 0, 10)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
