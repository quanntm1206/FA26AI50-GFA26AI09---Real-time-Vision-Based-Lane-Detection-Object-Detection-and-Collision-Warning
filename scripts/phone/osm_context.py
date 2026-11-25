"""amendment 69a: OSM map context per lead row (offline, no coordinate leaves the machine).

Reuses scripts/phone/osm_divided.py (GPS reading, bbox, WayIndex, match_fixes: nearest way <= 15 m, heading < 30 deg). Adds:
  lanes, two_way, maxspeed_kmh of the matched way (OSM tags lanes / oneway / maxspeed; missing -> -1);
  dist_signal_ahead_m: nearest node highway=traffic_signals ahead of the fix (bearing to the node within 30 deg of the GPS bearing),
                       <= 150 m, else -1;
  junction_ahead_m:   nearest junction node ahead (a node shared by >= 3 highway ways, or by 2 ways when it is interior to one of them),
                       <= 150 m, else -1.
Output <out>/road2/<run name>/road2.csv at every lead-row video_ms (nearest fix), + <out>/osm_context_area.json and summary.json.

  python scripts/phone/osm_context.py --out E:/week_runs/a69
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import osm_divided as od

AHEAD_DEG = 30.0
AHEAD_MAX_M = 150.0


def parse_lanes(v: str | None) -> int:
    m = re.match(r"\s*(\d+)", v or "")
    return int(m.group(1)) if m else -1


def parse_maxspeed(v: str | None) -> int:
    m = re.match(r"\s*(\d+)", v or "")
    if not m:
        return -1
    s = int(m.group(1))
    return int(round(s * 1.609)) if "mph" in (v or "") else s


def extract_context(pbf: Path, bbox: dict, out_json: Path) -> dict:
    """highway ways (with lanes / maxspeed / node ids) and traffic_signals nodes inside bbox -> out_json."""
    import osmium
    inb = lambda la, lo: bbox["lat_min"] <= la <= bbox["lat_max"] and bbox["lon_min"] <= lo <= bbox["lon_max"]   # noqa: E731
    ways, signals = [], []
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for o in fp:
        if o.is_node():
            if o.tags.get("highway") == "traffic_signals" and o.location.valid() and inb(o.location.lat, o.location.lon):
                signals.append([round(o.location.lat, 7), round(o.location.lon, 7)])
            continue
        if not o.is_way():
            continue
        pts, refs, inside = [], [], False
        for n in o.nodes:
            if not n.location.valid():
                continue
            pts.append([round(n.location.lat, 7), round(n.location.lon, 7)])
            refs.append(int(n.ref))
            inside = inside or inb(n.location.lat, n.location.lon)
        if inside and len(pts) >= 2:
            t = o.tags
            ways.append({"id": int(o.id), "highway": t.get("highway", ""), "name": t.get("name", ""),
                         "oneway": od.norm_oneway(t.get("oneway")), "dual_carriageway": t.get("dual_carriageway", "") == "yes",
                         "lanes": parse_lanes(t.get("lanes")), "maxspeed_kmh": parse_maxspeed(t.get("maxspeed")),
                         "nodes": pts, "refs": refs})
    meta = {"bbox": bbox, "n_ways": len(ways), "n_signals": len(signals)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "ways": ways, "signals": signals}), encoding="utf-8")
    return meta


def junction_nodes(ways: list[dict]) -> list[list[float]]:
    """Nodes in >= 3 ways, or in 2 ways and interior (not an end) of at least one of them."""
    cnt: Counter = Counter()
    interior: set[int] = set()
    loc: dict[int, list[float]] = {}
    for w in ways:
        refs = w.get("refs", [])
        for k, r in enumerate(refs):
            cnt[r] += 1
            loc[r] = w["nodes"][k]
            if 0 < k < len(refs) - 1:
                interior.add(r)
    return [loc[r] for r, c in cnt.items() if c >= 3 or (c == 2 and r in interior)]


def ahead_distance(px: float, py: float, bearing: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Distance to the nearest point ahead (within AHEAD_DEG of bearing, <= AHEAD_MAX_M); -1 if none."""
    if not len(xs) or not np.isfinite(bearing):
        return -1.0
    dx, dy = xs - px, ys - py
    d = np.hypot(dx, dy)
    b = np.degrees(np.arctan2(dx, dy)) % 360.0
    ok = (d <= AHEAD_MAX_M) & (od.ang_diff(b, bearing) <= AHEAD_DEG) & (d > 0.5)
    return float(d[ok].min()) if ok.any() else -1.0


def context_rows(gps: pd.DataFrame, fixes: pd.DataFrame, ways_by_id: dict, sig_xy, jun_xy, lat0: float, lon0: float) -> pd.DataFrame:
    """Per GPS fix: way tags + signal / junction ahead."""
    x, y = od.to_enu(gps.lat.to_numpy(float), gps.lon.to_numpy(float), lat0, lon0)
    brg = gps.bearing_deg.to_numpy(float)
    rows = []
    for i, f in enumerate(fixes.itertuples()):
        w = ways_by_id.get(int(f.way_id))
        rows.append({"video_ms": f.video_ms, "way_id": int(f.way_id),
                     "lanes": w["lanes"] if w else -1, "two_way": int(w is not None and w["oneway"] == "no"),
                     "maxspeed_kmh": w["maxspeed_kmh"] if w else -1,
                     "dist_signal_ahead_m": ahead_distance(x[i], y[i], brg[i], *sig_xy),
                     "junction_ahead_m": ahead_distance(x[i], y[i], brg[i], *jun_xy)})
    return pd.DataFrame(rows)


def lead_rows(ctx: pd.DataFrame, lead_ms: np.ndarray) -> pd.DataFrame:
    """Nearest fix for every lead-row video_ms (as osm_divided.road_rows)."""
    ms = np.asarray(sorted(set(float(v) for v in lead_ms if np.isfinite(v))), float)
    fm = ctx.video_ms.to_numpy(float)
    cols = ["way_id", "lanes", "two_way", "maxspeed_kmh", "dist_signal_ahead_m", "junction_ahead_m"]
    if not len(fm):
        return pd.DataFrame({"video_ms": ms, **{c: -1 for c in cols}})
    j = np.clip(np.searchsorted(fm, ms), 1, max(len(fm) - 1, 1))
    lo, hi = np.maximum(j - 1, 0), np.minimum(j, len(fm) - 1)
    k = np.where(np.abs(fm[lo] - ms) <= np.abs(fm[hi] - ms), lo, hi)
    out = ctx.iloc[k][cols].reset_index(drop=True)
    out.insert(0, "video_ms", ms.astype(np.int64) if np.all(ms == np.round(ms)) else ms)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pbf", type=Path, default=Path("E:/ext/osm/vietnam-latest.osm.pbf"))
    ap.add_argument("--gps-root", type=Path, default=Path(od.GPS_ROOT))
    ap.add_argument("--runs-root", type=Path, default=Path(od.RUNS_ROOT))
    ap.add_argument("--segments-file", type=Path, default=Path(od.T_SEGMENTS))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    od.verify_md5(a.pbf)
    segs15, segs11 = od.select_segments(None, a.segments_file)
    gps = {s: od.read_gps(a.gps_root / s / "gps.csv") for s in segs15}
    bbox = od.gps_bbox(list(gps.values()))
    meta = extract_context(a.pbf, bbox, a.out / "osm_context_area.json")
    area = json.loads((a.out / "osm_context_area.json").read_text(encoding="utf-8"))
    ways = area["ways"]
    lat0, lon0 = (bbox["lat_min"] + bbox["lat_max"]) / 2, (bbox["lon_min"] + bbox["lon_max"]) / 2
    index = od.WayIndex(ways, lat0, lon0)
    by_id = {w["id"]: w for w in ways}
    sig = np.asarray(area["signals"], float).reshape(-1, 2)
    jun = np.asarray(junction_nodes(ways), float).reshape(-1, 2)
    sig_xy = od.to_enu(sig[:, 0], sig[:, 1], lat0, lon0) if len(sig) else (np.zeros(0), np.zeros(0))
    jun_xy = od.to_enu(jun[:, 0], jun[:, 1], lat0, lon0) if len(jun) else (np.zeros(0), np.zeros(0))
    summ = {"meta": meta, "junctions": int(len(jun)), "ways_with_lanes": int(sum(w["lanes"] > 0 for w in ways)),
            "ways_with_maxspeed": int(sum(w["maxspeed_kmh"] > 0 for w in ways)), "segments": {}}
    for s in segs11:
        fx = od.match_fixes(gps[s], index)
        ctx = context_rows(gps[s], fx, by_id, sig_xy, jun_xy, lat0, lon0)
        run = od.run_name(od.RUN_NAME_FMT, s)
        rd = lead_rows(ctx, od.lead_video_ms(a.runs_root / run / "tracks.csv"))
        d = a.out / "road2" / run
        d.mkdir(parents=True, exist_ok=True)
        rd.to_csv(d / "road2.csv", index=False)
        summ["segments"][s] = {"fixes": int(len(ctx)), "matched": float((ctx.way_id != -1).mean()) if len(ctx) else None,
                               "two_way_lanes_ge3": float(((ctx.two_way == 1) & (ctx.lanes >= 3)).mean()) if len(ctx) else None,
                               "signal_ahead_le60": float(((ctx.dist_signal_ahead_m >= 0) & (ctx.dist_signal_ahead_m <= 60)).mean())
                               if len(ctx) else None}
    (a.out / "osm_context_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "segments"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
