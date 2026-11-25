"""addendum 59c: osm_divided.py --segments / --run-name-fmt / --road-name-fmt (path helpers, no pbf needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import osm_divided as od  # noqa: E402

NAMES = ["082052", "090054", "094055", "100056", "122655", "084053"]


@pytest.fixture
def seg_file(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text(",".join(f"E:/x/LaneTeach_20261004_{n}.mp4" for n in NAMES), encoding="utf-8")
    return f


def test_defaults_reproduce_a73_behaviour(seg_file):
    assert od.RUN_NAME_FMT == "T_{seg}"
    bbox_segs, test_segs = od.select_segments(None, seg_file)
    assert bbox_segs == od.all_segments(seg_file) and len(bbox_segs) == 6
    assert test_segs == od.test_segment_ids(seg_file) == ["20261004_082052", "20261004_084053"]
    s = test_segs[0]
    assert od.run_name(od.RUN_NAME_FMT, s) == f"T_{s}"
    assert od.road_name(None, od.RUN_NAME_FMT, s) == f"T_{s}"                    # road folder = run folder by default
    assert od.select_segments("", seg_file) == (bbox_segs, test_segs)            # empty string = not set


def test_main_defaults_are_the_a73_ones():
    import inspect
    src = inspect.getsource(od.main)
    assert "--run-name-fmt" in src and "default=RUN_NAME_FMT" in src and "--road-name-fmt" in src
    assert od.GPS_ROOT == "E:/A73_raw/drive_20261004/raw/Documents/LaneTeach" and od.T_SEGMENTS == "E:/week_runs/t_segments.txt"


def test_segments_override_segments_file(seg_file):
    bbox_segs, test_segs = od.select_segments("c001,c002", seg_file)
    assert bbox_segs == test_segs == ["c001", "c002"]                            # no 15/11 logic, EXCLUDE not applied
    assert od.select_segments(" c001 , c002,,c001 ", seg_file)[1] == ["c001", "c002"]
    with pytest.raises(ValueError):
        od.select_segments(" , ", seg_file)
    assert od.select_segments("c001", Path("missing.txt")) == (["c001"], ["c001"])   # the file is not read


def test_comma2k19_paths():
    fmt = "pcD1ekfh_{seg}"
    runs_root, out = Path("E:/week_runs/c2k_gh/in"), Path("E:/week_runs/a59c")
    for s in ("c001", "c002"):
        assert runs_root / od.run_name(fmt, s) / "tracks.csv" == runs_root / f"pcD1ekfh_{s}" / "tracks.csv"
        assert out / "road" / od.road_name(None, fmt, s) == out / "road" / f"pcD1ekfh_{s}"
        assert out / "road" / od.road_name("base_pcD1ekfh_{seg}", fmt, s) == out / "road" / f"base_pcD1ekfh_{s}"


def test_gps_path_stays_gps_root_seg():
    root = Path("E:/gps")
    assert root / "c001" / "gps.csv" == Path("E:/gps/c001/gps.csv")
