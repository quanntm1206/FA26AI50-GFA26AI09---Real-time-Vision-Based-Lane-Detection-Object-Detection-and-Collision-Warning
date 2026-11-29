"""addendum 59c: scripts/phone/c2k_gps_extract.py pure helpers (no pycapnp needed) + the csv is readable by osm_divided.read_gps."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import c2k_gps_extract as cx  # noqa: E402
import osm_divided as od  # noqa: E402


def fix(t, ns=None, **kw):
    d = dict(t=t, elapsed_ns=ns if ns is not None else int(t * 1e9), utc_ms=1_500_000_000_000 + int(t * 1000), lat=37.5, lon=-122.2,
             alt=12.3456, h_acc=4.0, speed=20.0, speed_acc=None, bearing=90.0, bearing_acc=None)
    d.update(kw)
    return d


def test_index_and_zip_member():
    rows = cx.parse_index("c001 /mnt/e/datasets/comma2k19/c1/b0c9d2329ad1606b_2018-07-27--06-03-57/11\n\nc002 /x/c1/abc_2018-01-01--00-00-00/3\n")
    assert [n for n, _ in rows] == ["c001", "c002"]
    assert cx.zip_member(rows[0][1]) == "Chunk_1/b0c9d2329ad1606b|2018-07-27--06-03-57/11/raw_log.bz2"
    assert cx.segment_dir(Path("/c1"), rows[0][1]) == Path("/c1/b0c9d2329ad1606b_2018-07-27--06-03-57/11")


def test_thin_keeps_first_fix_per_bin():
    fs = [fix(t) for t in (-0.2, 0.1, 0.4, 0.9, 1.0, 1.5, 3.2)]
    assert [f["t"] for f in cx.thin_fixes(fs, 1.0)] == [-0.2, 0.1, 1.0, 3.2]
    assert [f["t"] for f in cx.thin_fixes(fs, 2.0)] == [-0.2, 0.1, 0.9, 1.0, 1.5, 3.2]


def test_csv_columns_and_empty_fields(tmp_path):
    p = tmp_path / "c001" / "gps.csv"
    cx.write_gps_csv(p, [fix(0.1, ns=123), fix(1.2, utc_ms=0, bearing_acc=2.5, speed_acc=0.4)])
    lines = p.read_text().splitlines()
    assert lines[0] == "elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms"
    r1, r2 = lines[1].split(","), lines[2].split(",")
    assert r1[0] == "123" and r1[1] == "1500000000100" and r1[7] == "" and r1[9] == "" and r1[10] == "100"
    assert r2[1] == "" and r2[7] == "0.4" and r2[9] == "2.5" and r2[10] == "1200"
    g = od.read_gps(p)
    assert list(g.video_ms) == [100, 1200] and abs(g.lat[0] - 37.5) < 1e-9 and g.bearing_deg[0] == 90.0


def test_segment_report():
    assert cx.segment_report("c1", [], None) == {"seg": "c1", "fixes": 0, "first_video_ms": None, "last_video_ms": None, "source": None}
    r = cx.segment_report("c1", [fix(0.0004), fix(5.0)], "gpsLocation")
    assert r == {"seg": "c1", "fixes": 2, "first_video_ms": 0, "last_video_ms": 5000, "source": "gpsLocation"}
