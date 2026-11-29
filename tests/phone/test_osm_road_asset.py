"""amendment 59 step 7: road table asset of the app (osm_road_asset.py) and the ABBA run parity helper (s12_run_parity.py)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import osm_divided as od  # noqa: E402
import osm_road_asset as ra  # noqa: E402
import s12_run_parity as rp  # noqa: E402

LAT0, LON0 = 10.5, 107.0


def _nodes(x0, y0, x1, y1):
    """Two-node way from ENU metres to [lat, lon] pairs."""
    def ll(x, y):
        return [LAT0 + y / od.M_PER_DEG, LON0 + x / (od.M_PER_DEG * np.cos(np.radians(LAT0)))]
    return [ll(x0, y0), ll(x1, y1)]


def _area():
    ways = [
        {"id": 11, "highway": "primary", "name": "", "oneway": "yes", "dual_carriageway": False, "nodes": _nodes(0, -500, 0, 500)},
        {"id": 12, "highway": "primary", "name": "", "oneway": "yes", "dual_carriageway": False, "nodes": _nodes(20, 500, 20, -500)},
        {"id": 13, "highway": "residential", "name": "", "oneway": "no", "dual_carriageway": False, "nodes": _nodes(-300, -500, -300, 500)},
        {"id": 14, "highway": "primary", "name": "", "oneway": "-1", "dual_carriageway": False, "nodes": _nodes(2000, 500, 2000, -500)},
    ]
    bb = {"lat_min": LAT0 - 0.01, "lat_max": LAT0 + 0.01, "lon_min": LON0 - 0.01, "lon_max": LON0 + 0.01}
    return {"meta": {"bbox": bb, "n_ways": len(ways)}, "ways": ways}


def test_asset_roundtrip_flags_and_header(tmp_path):
    blob, info = ra.build(_area())
    assert info["bytes"] == len(blob) and info["sha256"] == hashlib.sha256(blob).hexdigest()
    assert (info["ways"], info["nodes"], info["segments"], info["oneway_ways"]) == (4, 8, 4, 3)
    assert abs(info["origin_lat"] - LAT0) < 1e-12 and abs(info["origin_lon"] - LON0) < 1e-12
    p = tmp_path / "a.bin"
    p.write_bytes(blob)
    w = {x["id"]: x for x in ra.read_asset(p)}
    assert w[11]["flags"] & ra.F_ONEWAY and w[11]["flags"] & ra.F_DIVIDED       # opposite oneway 20 m away
    assert w[12]["flags"] & ra.F_DIVIDED
    assert w[13]["flags"] == 0
    assert w[14]["flags"] == ra.F_REVERSE                                         # lone oneway=-1: not divided
    assert np.allclose(w[11]["xy"], [[0, -500], [0, 500]], atol=0.01)
    assert np.allclose(w[13]["xy"], [[-300, -500], [-300, 500]], atol=0.01)


def test_asset_geometry_matches_osm_divided():
    area = _area()
    idx = od.WayIndex(area["ways"], LAT0, LON0)
    blob, _ = ra.build(area)
    assert blob[:4] == ra.MAGIC
    gps_ok = od.match_fixes(_gps(2.0, 0.0, 0.0), idx)
    assert gps_ok.way_id.iloc[0] == 11 and gps_ok.divided.iloc[0] == 1


def _gps(x, y, brg):
    import pandas as pd
    lat = LAT0 + y / od.M_PER_DEG
    lon = LON0 + x / (od.M_PER_DEG * np.cos(np.radians(LAT0)))
    return pd.DataFrame({"video_ms": [0.0], "lat": [lat], "lon": [lon], "speed_mps": [10.0], "bearing_deg": [brg], "h_acc_m": [3.0]})


def test_compare_blocks_exact_and_tolerant():
    app = {(1000, 5), (2000, 6), (9000, 7)}
    py = {(1000, 5), (2100, 6), (3000, 8)}
    r = rp.compare(app, py, tol_ms=150.0)
    assert r["exact_both"] == 1 and r["app_blocks"] == 3 and r["python_blocks"] == 3
    assert r["app_with_python_match"] == 2 and r["python_with_app_match"] == 2
    assert abs(r["tol_agreement"] - 4 / 6) < 1e-9
    assert rp.compare(set(), set())["tol_agreement"] == 1.0
