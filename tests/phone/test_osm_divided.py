"""amendment 59 / S12: scripts/phone/osm_divided.py on synthetic roads (no OSM download needed)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import osm_divided as od  # noqa: E402

LAT0, LON0 = 10.77, 106.77


def ll(x, y):
    """local ENU metres -> (lat, lon)."""
    return LAT0 + np.asarray(y) / od.M_PER_DEG, LON0 + np.asarray(x) / (od.M_PER_DEG * np.cos(np.radians(LAT0)))


def way(wid, pts, oneway="no", dual=False, highway="primary"):
    la, lo = ll([p[0] for p in pts], [p[1] for p in pts])
    return {"id": wid, "highway": highway, "name": f"w{wid}", "oneway": oneway, "dual_carriageway": dual,
            "nodes": [[float(a), float(b)] for a, b in zip(la, lo)]}


def fixes(xs, ys, bearing=90.0, speed=10.0):
    la, lo = ll(xs, ys)
    n = len(xs)
    return pd.DataFrame({"video_ms": np.arange(n) * 1000.0, "lat": la, "lon": lo, "speed_mps": speed, "bearing_deg": bearing,
                         "h_acc_m": 4.0})


def idx(ways):
    return od.WayIndex(ways, LAT0, LON0)


XS = np.arange(0.0, 200.0, 10.0)
TWO_WAY = [way(1, [(-50, 0), (300, 0)])]
DUAL = [way(10, [(-50, 0), (300, 0)], oneway="yes"), way(11, [(300, 20), (-50, 20)], oneway="yes")]


def test_two_way_road_is_not_divided():
    r = od.match_fixes(fixes(XS, np.full_like(XS, 3.0)), idx(TWO_WAY))
    assert (r.way_id == 1).all() and (r.divided == 0).all()
    assert np.allclose(r.dist_m, 3.0, atol=0.05)


def test_two_way_road_matches_either_direction():
    r = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=270.0), idx(TWO_WAY))
    assert (r.way_id == 1).all()


def test_dual_carriageway_pair_is_divided_in_both_directions():
    east = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=90.0), idx(DUAL))
    west = od.match_fixes(fixes(XS, np.full_like(XS, 20.0), bearing=270.0), idx(DUAL))
    assert (east.way_id == 10).all() and (east.divided == 1).all()
    assert (west.way_id == 11).all() and (west.divided == 1).all()


def test_wrong_direction_on_oneway_is_unmatched():
    r = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=270.0), idx([DUAL[0]]))
    assert (r.way_id == -1).all()


def test_oneway_minus_one_reverses_direction():
    w = [way(5, [(-50, 0), (300, 0)], oneway="-1")]
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=270.0), idx(w)).way_id == 5).all()
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=90.0), idx(w)).way_id == -1).all()


def test_gps_noise_4m_keeps_the_right_carriageway():
    rng = np.random.default_rng(3)
    ys = rng.normal(0.0, 4.0, size=len(XS))
    ys = np.clip(ys, -8, 8)
    r = od.match_fixes(fixes(XS, ys, bearing=90.0), idx(DUAL))
    assert (r.way_id == 10).all() and (r.divided == 1).all()           # the opposite carriageway is rejected by the heading filter
    r2 = od.match_fixes(fixes(XS, 20.0 + ys, bearing=270.0), idx(DUAL))
    assert (r2.way_id == 11).all() and (r2.divided == 1).all()


def test_noise_two_way_road_stays_not_divided():
    ys = np.clip(np.random.default_rng(4).normal(0.0, 4.0, size=len(XS)), -8, 8)
    r = od.match_fixes(fixes(XS, ys), idx(TWO_WAY))
    assert (r.way_id == 1).all() and (r.divided == 0).all()


def test_heading_filter_rejects_crossing_direction():
    r = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=0.0), idx(TWO_WAY))     # heading north on an east-west road
    assert (r.way_id == -1).all()
    r = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=119.0), idx(TWO_WAY))   # 29 deg off still matches
    assert (r.way_id == 1).all()
    r = od.match_fixes(fixes(XS, np.zeros_like(XS), bearing=121.0), idx(TWO_WAY))   # 31 deg off does not
    assert (r.way_id == -1).all()


def test_distance_boundary():
    assert (od.match_fixes(fixes(XS, np.full_like(XS, 14.5)), idx(TWO_WAY)).way_id == 1).all()
    assert (od.match_fixes(fixes(XS, np.full_like(XS, 15.5)), idx(TWO_WAY)).way_id == -1).all()


def test_unmatched_far_away_and_empty_index():
    r = od.match_fixes(fixes(XS, np.full_like(XS, 100.0)), idx(TWO_WAY))
    assert (r.way_id == -1).all() and (r.divided == 0).all() and r.dist_m.isna().all()
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS)), idx([])).way_id == -1).all()


def test_slow_or_missing_bearing_keeps_previous_match():
    g = fixes(XS, np.zeros_like(XS), bearing=90.0)
    g.loc[3:5, "speed_mps"] = 0.5                                      # stopped, bearing meaningless
    g.loc[3:5, "bearing_deg"] = 0.0
    g.loc[7, "bearing_deg"] = np.nan
    r = od.match_fixes(g, idx(DUAL))
    assert (r.way_id == 10).all() and (r.divided == 1).all()
    assert list(r.held[[3, 4, 5, 7]]) == [1, 1, 1, 1] and r.held[[0, 1, 2, 6]].sum() == 0
    g0 = g.copy()
    g0.loc[0, "speed_mps"] = 0.0                                       # nothing to keep at the very first fix
    assert od.match_fixes(g0, idx(DUAL)).way_id[0] == -1


def test_prev_match_dropped_after_an_unmatched_moving_fix():
    g = fixes(XS[:6], np.zeros(6), bearing=90.0)
    g.loc[2, "bearing_deg"] = 0.0                                      # moving, but crossing direction: unmatched
    g.loc[3, "speed_mps"] = 0.5                                        # stopped: nothing to keep any more
    r = od.match_fixes(g, idx(TWO_WAY))
    assert list(r.way_id) == [1, 1, -1, -1, 1, 1]


def test_divided_needs_opposite_oneway_within_40m():
    far = [DUAL[0], way(11, [(300, 45), (-50, 45)], oneway="yes")]
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(far)).divided == 0).all()
    near = [DUAL[0], way(11, [(300, 38), (-50, 38)], oneway="yes")]
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(near)).divided == 1).all()


def test_same_direction_oneways_are_not_divided():
    same = [DUAL[0], way(12, [(-50, 20), (300, 20)], oneway="yes")]
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(same)).divided == 0).all()


def test_non_opposite_angle_is_not_divided():
    skew = [DUAL[0], way(13, [(30, 5), (-30, 5 + 60 * np.tan(np.radians(25)))], oneway="yes")]   # 155 deg apart => divided
    assert (od.match_fixes(fixes(XS[:3], np.zeros(3)), idx(skew)).divided == 1).all()
    skew2 = [DUAL[0], way(14, [(30, 5), (-30, 5 + 60 * np.tan(np.radians(35)))], oneway="yes")]  # 145 deg apart => not
    assert (od.match_fixes(fixes(XS[:3], np.zeros(3)), idx(skew2)).divided == 0).all()


def test_dual_carriageway_tag_on_two_way_with_opposite_oneway():
    ws = [way(20, [(-50, 0), (300, 0)], oneway="no", dual=True), way(21, [(300, 20), (-50, 20)], oneway="yes")]
    r = od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(ws))
    assert (r.way_id == 20).all() and (r.divided == 1).all()
    ws2 = [way(20, [(-50, 0), (300, 0)], oneway="no", dual=False), way(21, [(300, 20), (-50, 20)], oneway="yes")]
    assert (od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(ws2)).divided == 0).all()


def test_road_rows_nearest_fix_and_columns():
    fx = od.match_fixes(fixes(XS, np.zeros_like(XS)), idx(DUAL))
    rd = od.road_rows(fx, np.array([0.0, 400.0, 1499.0, 1501.0, 400.0]))
    assert list(rd.columns) == ["video_ms", "way_id", "divided", "dist_m", "heading_diff_deg"]
    assert list(rd.video_ms) == [0, 400, 1499, 1501]
    assert rd.divided.tolist() == [1, 1, 1, 1] and (rd.way_id == 10).all()
    empty = od.road_rows(fx.iloc[0:0], np.array([0.0, 1.0]))
    assert (empty.way_id == -1).all() and (empty.divided == 0).all()


def test_md5(tmp_path):
    p = tmp_path / "x.pbf"
    p.write_bytes(b"abc")
    with pytest.raises(FileNotFoundError):
        od.verify_md5(p)
    (tmp_path / "x.pbf.md5").write_text(f"{hashlib.md5(b'abc').hexdigest()}  x.pbf\n")
    assert od.verify_md5(p) == hashlib.md5(b"abc").hexdigest()
    (tmp_path / "x.pbf.md5").write_text("0" * 32 + "  x.pbf\n")
    with pytest.raises(ValueError):
        od.verify_md5(p)


def test_gps_bbox_margin():
    g = fixes(XS, np.zeros_like(XS))
    b = od.gps_bbox([g], 500.0)
    assert abs((g.lat.min() - b["lat_min"]) * od.M_PER_DEG - 500.0) < 0.5
    assert b["lon_max"] > g.lon.max()


def test_extract_area_from_osm_xml(tmp_path):
    pytest.importorskip("osmium")
    la, lo = ll([0, 100, 100, 5000], [0, 0, 30, 0])
    xml = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="t">']
    for i in range(4):
        xml.append(f'<node id="{i + 1}" version="1" lat="{la[i]:.7f}" lon="{lo[i]:.7f}"/>')
    xml.append('<way id="100" version="1"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/><tag k="oneway" v="yes"/><tag k="name" v="A"/></way>')
    xml.append('<way id="101" version="1"><nd ref="2"/><nd ref="3"/><tag k="highway" v="secondary"/><tag k="dual_carriageway" v="yes"/></way>')
    xml.append('<way id="102" version="1"><nd ref="4"/><nd ref="3"/><tag k="highway" v="service"/></way>')       # node 3 inside -> kept
    xml.append('<way id="103" version="1"><nd ref="1"/><nd ref="2"/><tag k="building" v="yes"/></way>')            # not a highway
    xml.append("</osm>")
    p = tmp_path / "t.osm"
    p.write_text("\n".join(xml), encoding="utf-8")
    bb = {"lat_min": float(la[0] - 0.0005), "lat_max": float(la[2] + 0.0005), "lon_min": float(lo[0] - 0.0005), "lon_max": float(lo[2] + 0.0005)}
    meta = od.extract_area(p, bb, tmp_path / "o" / "osm_area.json")
    d = json.loads((tmp_path / "o" / "osm_area.json").read_text())
    got = {w["id"]: w for w in d["ways"]}
    assert set(got) == {100, 101, 102} and meta["n_ways"] == 3
    assert got[100]["oneway"] == "yes" and got[100]["name"] == "A" and got[101]["dual_carriageway"] is True
    assert len(got[100]["nodes"]) == 2


def test_norm_oneway():
    assert [od.norm_oneway(v) for v in ("yes", "true", "1", "-1", "reverse", "no", None, "")] == ["yes", "yes", "yes", "-1", "-1", "no", "no", "no"]


def test_segment_ids(tmp_path):
    f = tmp_path / "t.txt"
    names = ["082052", "090054", "094055", "100056", "122655", "084053"]
    f.write_text(",".join(f"E:/x/LaneTeach_20261004_{n}.mp4" for n in names), encoding="utf-8")
    assert od.test_segment_ids(f) == ["20261004_082052", "20261004_084053"]
    assert len(od.all_segments(f)) == 6


def test_qc_plot_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    g = fixes(XS, np.zeros_like(XS))
    ix = idx(DUAL)
    fx = od.match_fixes(g, ix)
    od.qc_plot("s", g, fx, ix, tmp_path / "q" / "s.png")
    assert (tmp_path / "q" / "s.png").stat().st_size > 1000
