import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas.ego_speed import EgoSpeed, thw_s  # noqa: E402

HDR = "elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms\n"


def _csv(tmp_path, rows):
    p = tmp_path / "gps.csv"
    p.write_text(HDR + "".join(f"0,0,0,0,0,4,{v},{acc},,,{t}\n" for t, v, acc in rows))
    return p


def test_interpolation_and_bounds(tmp_path):
    e = EgoSpeed(_csv(tmp_path, [(1000, 0.0, 0.5), (2000, 10.0, 0.5), (3000, 20.0, 0.5)]))
    assert e.at(1500) == 5.0
    assert e.at(2000) == 10.0
    assert e.at(500) is None and e.at(3500) is None


def test_gap_and_bad_accuracy(tmp_path):
    e = EgoSpeed(_csv(tmp_path, [(1000, 5.0, 0.5), (2000, 9.0, 9.0), (6000, 7.0, 0.5)]))
    assert len(e) == 2  # fix with speed accuracy 9 m/s dropped
    assert e.at(3000) is None  # 1000 -> 6000 ms gap > 2 s


def test_thw():
    assert thw_s(20.0, 10.0, 1.0) == 2.0
    assert thw_s(20.0, 0.5, 1.0) is None
    assert thw_s(None, 10.0, 1.0) is None
