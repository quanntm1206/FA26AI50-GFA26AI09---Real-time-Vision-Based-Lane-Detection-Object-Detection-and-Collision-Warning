"""amendment 59 / S12: offline OSM map matching -> per lead-row `divided road` flag. No coordinate leaves the machine.

  python scripts/phone/osm_divided.py --pbf E:/ext/osm/vietnam-latest.osm.pbf --out E:/week_runs/a59

1. `extract_area`: highway=* ways inside the bbox of all GPS fixes + 500 m -> <out>/osm_area.json (pyosmium).
2. `match_fixes`: per GPS fix the nearest way (perpendicular distance <= 15 m in local ENU metres, heading difference < 30 deg between
   the way segment direction, respecting oneway, and the GPS bearing). Bearing missing or speed < 2 m/s keeps the previous match.
3. divided = matched way oneway=yes (or -1) or dual_carriageway=yes AND another oneway way whose direction differs by > 150 deg has a
   segment within 40 m of the fix.
4. road.csv per test segment (video_ms, way_id, divided, dist_m, heading_diff_deg) at every lead row video_ms (nearest fix), QC png +
   summary.json per segment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

GPS_ROOT = "E:/A73_raw/drive_20261004/raw/Documents/LaneTeach"
RUNS_ROOT = "E:/week_runs/tier2/T"            # Windows view of E:/week_runs/a58/t11/runs (WSL symlinks to the same folders)
T_SEGMENTS = "E:/week_runs/t_segments.txt"
EXCLUDE = ("090054", "094055", "100056", "122655")      # the 4 non-test segments of the 15
MATCH_DIST_M = 15.0
MATCH_HEADING_DEG = 30.0
MIN_SPEED_MPS = 2.0
PARALLEL_DIST_M = 40.0
OPPOSITE_DEG = 150.0
MARGIN_M = 500.0
NEAREST_FIX_MAX_S = None        # nearest fix is used whatever the gap (1 Hz GPS); the gap is reported in summary.json
M_PER_DEG = 111_320.0


# ------------------------------------------------------------------ geometry
def to_enu(lat, lon, lat0: float, lon0: float):
    """Equirectangular local metres (x east, y north) around (lat0, lon0)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lon - lon0) * M_PER_DEG * math.cos(math.radians(lat0)), (lat - lat0) * M_PER_DEG


def ang_diff(a, b):
    """Smallest absolute difference of two bearings in degrees, [0, 180]."""
    d = np.abs((np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0)
    return d


def norm_oneway(v: str | None) -> str:
    """OSM oneway tag -> 'yes' | '-1' | 'no'."""
    v = (v or "").strip().lower()
    if v in ("yes", "true", "1"):
        return "yes"
    if v in ("-1", "reverse"):
        return "-1"
    return "no"


# ------------------------------------------------------------------ input
def verify_md5(pbf: Path) -> str:
    """Raise unless <pbf>.md5 exists and matches the file; returns the md5."""
    md5_file = Path(str(pbf) + ".md5")
    if not md5_file.is_file():
        raise FileNotFoundError(f"{md5_file} missing: the download is not finished")
    want = md5_file.read_text(encoding="utf-8").split()[0].lower()
    h = hashlib.md5()
    with open(pbf, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        raise ValueError(f"md5 mismatch for {pbf}: file {h.hexdigest()} vs {want}")
    return want


def read_gps(path: Path) -> pd.DataFrame:
    """gps.csv -> frame with numeric columns, rows without a position dropped, sorted by video_ms."""
    g = pd.read_csv(path)
    for c in ("lat", "lon", "speed_mps", "bearing_deg", "video_ms", "h_acc_m"):
        g[c] = pd.to_numeric(g[c], errors="coerce") if c in g else np.nan
    g = g.dropna(subset=["lat", "lon", "video_ms"])
    g = g[(g.lat != 0) | (g.lon != 0)]
    return g.sort_values("video_ms", kind="stable").reset_index(drop=True)


def gps_bbox(frames: list[pd.DataFrame], margin_m: float = MARGIN_M) -> dict:
    lat = np.concatenate([f.lat.to_numpy(float) for f in frames])
    lon = np.concatenate([f.lon.to_numpy(float) for f in frames])
    lat0 = float(np.mean([lat.min(), lat.max()]))
    dlat = margin_m / M_PER_DEG
    dlon = margin_m / (M_PER_DEG * math.cos(math.radians(lat0)))
    return {"lat_min": float(lat.min() - dlat), "lat_max": float(lat.max() + dlat),
            "lon_min": float(lon.min() - dlon), "lon_max": float(lon.max() + dlon)}


def extract_area(pbf: Path, bbox: dict, out_json: Path) -> dict:
    """highway=* ways with at least one node inside bbox -> out_json {meta, ways: [{id, highway, name, oneway, dual_carriageway, nodes}]}."""
    import osmium
    ways = []
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for o in fp:
        if not o.is_way():
            continue
        pts, inside = [], False
        for n in o.nodes:
            if not n.location.valid():
                continue
            lat, lon = n.location.lat, n.location.lon
            pts.append([round(lat, 7), round(lon, 7)])
            if bbox["lat_min"] <= lat <= bbox["lat_max"] and bbox["lon_min"] <= lon <= bbox["lon_max"]:
                inside = True
        if inside and len(pts) >= 2:
            t = o.tags
            ways.append({"id": int(o.id), "highway": t.get("highway", ""), "name": t.get("name", ""),
                         "oneway": norm_oneway(t.get("oneway")), "dual_carriageway": t.get("dual_carriageway", "") == "yes",
                         "nodes": pts})
    meta = {"bbox": bbox, "n_ways": len(ways), "osmium": _osmium_version()}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "ways": ways}), encoding="utf-8")
    return meta


def _osmium_version() -> str:
    try:
        from importlib.metadata import version
        return version("osmium")
    except Exception:   # noqa: BLE001
        return "unknown"


# ------------------------------------------------------------------ map matching
class WayIndex:
    """Segments of the extracted ways in local ENU metres (flat numpy arrays)."""

    def __init__(self, ways: list[dict], lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.ways = ways
        x1, y1, x2, y2, wi, brg, one = [], [], [], [], [], [], []
        for k, w in enumerate(ways):
            nd = np.asarray(w["nodes"], float)
            x, y = to_enu(nd[:, 0], nd[:, 1], lat0, lon0)
            sgn = {"yes": 1, "-1": -1}.get(w["oneway"], 0)
            for a in range(len(x) - 1):
                if x[a] == x[a + 1] and y[a] == y[a + 1]:
                    continue
                dx, dy = x[a + 1] - x[a], y[a + 1] - y[a]
                b = math.degrees(math.atan2(dx, dy)) % 360.0
                x1.append(x[a]); y1.append(y[a]); x2.append(x[a + 1]); y2.append(y[a + 1])
                wi.append(k); one.append(1 if sgn else 0)
                brg.append((b + 180.0) % 360.0 if sgn < 0 else b)
        self.x1, self.y1, self.x2, self.y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
        self.way, self.oneway = np.asarray(wi, int), np.asarray(one, int)
        self.bearing = np.asarray(brg, float)
        self.dual = np.asarray([bool(w["dual_carriageway"]) for w in ways], bool)
        self.way_oneway = np.asarray([w["oneway"] != "no" for w in ways], bool)

    def dist(self, px: float, py: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """(indices of the segments within `reach` of the point, their perpendicular distances)."""
        if not len(self.x1):
            return np.zeros(0, int), np.zeros(0)
        m = ((np.minimum(self.x1, self.x2) - reach <= px) & (np.maximum(self.x1, self.x2) + reach >= px)
             & (np.minimum(self.y1, self.y2) - reach <= py) & (np.maximum(self.y1, self.y2) + reach >= py))
        idx = np.nonzero(m)[0]
        if not len(idx):
            return idx, np.zeros(0)
        ax, ay, bx, by = self.x1[idx], self.y1[idx], self.x2[idx], self.y2[idx]
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        keep = d <= reach
        return idx[keep], d[keep]

    def seg_heading_diff(self, j: np.ndarray, bearing: float) -> np.ndarray:
        """Heading difference to the GPS bearing: oneway segments by direction, two-way segments in either direction."""
        d = ang_diff(self.bearing[j], bearing)
        return np.where(self.oneway[j] == 1, d, np.minimum(d, 180.0 - d))

    def divided(self, px: float, py: float, j: int, bearing: float | None) -> bool:
        w = int(self.way[j])
        if not (self.way_oneway[w] or self.dual[w]):
            return False
        dm = float(self.bearing[j])
        if self.oneway[j] == 0 and bearing is not None and ang_diff(dm, bearing) > 90.0:
            dm = (dm + 180.0) % 360.0
        idx, _ = self.dist(px, py, PARALLEL_DIST_M)
        if not len(idx):
            return False
        other = (self.way[idx] != w) & (self.oneway[idx] == 1)
        return bool(np.any(other & (ang_diff(self.bearing[idx], dm) > OPPOSITE_DEG)))


def match_fixes(gps: pd.DataFrame, index: WayIndex) -> pd.DataFrame:
    """One row per GPS fix: video_ms, way_id (-1 unmatched), divided, dist_m, heading_diff_deg, held (previous match kept)."""
    x, y = to_enu(gps.lat.to_numpy(float), gps.lon.to_numpy(float), index.lat0, index.lon0)
    brg, spd = gps.bearing_deg.to_numpy(float), gps.speed_mps.to_numpy(float)
    rows, prev = [], None
    for i in range(len(gps)):
        keep = (not np.isfinite(brg[i])) or (not np.isfinite(spd[i])) or spd[i] < MIN_SPEED_MPS
        if keep:
            rec = dict(prev) if prev else dict(way_id=-1, divided=0, dist_m=np.nan, heading_diff_deg=np.nan)
            rec["held"] = 1 if prev else 0
        else:
            idx, d = index.dist(x[i], y[i], MATCH_DIST_M)
            hd = index.seg_heading_diff(idx, brg[i]) if len(idx) else np.zeros(0)
            ok = hd < MATCH_HEADING_DEG
            if ok.any():
                c = np.nonzero(ok)[0][int(np.argmin(d[ok]))]
                j = int(idx[c])
                rec = dict(way_id=int(index.ways[int(index.way[j])]["id"]), divided=int(index.divided(x[i], y[i], j, float(brg[i]))),
                           dist_m=float(d[c]), heading_diff_deg=float(hd[c]), held=0)
                prev = {k: v for k, v in rec.items() if k != "held"}
            else:
                rec = dict(way_id=-1, divided=0, dist_m=np.nan, heading_diff_deg=np.nan, held=0)
                prev = None
        rows.append({"video_ms": float(gps.video_ms.iloc[i]), **rec})
    return pd.DataFrame(rows, columns=["video_ms", "way_id", "divided", "dist_m", "heading_diff_deg", "held"])


def road_rows(fixes: pd.DataFrame, lead_ms: np.ndarray) -> pd.DataFrame:
    """Nearest fix for every lead-row video_ms -> road.csv frame."""
    ms = np.asarray(sorted(set(float(v) for v in lead_ms if np.isfinite(v))), float)
    fm = fixes.video_ms.to_numpy(float)
    if not len(fm):
        return pd.DataFrame({"video_ms": ms, "way_id": -1, "divided": 0, "dist_m": np.nan, "heading_diff_deg": np.nan})
    j = np.clip(np.searchsorted(fm, ms), 1, max(len(fm) - 1, 1))
    lo, hi = np.maximum(j - 1, 0), np.minimum(j, len(fm) - 1)
    k = np.where(np.abs(fm[lo] - ms) <= np.abs(fm[hi] - ms), lo, hi)
    out = fixes.iloc[k][["way_id", "divided", "dist_m", "heading_diff_deg"]].reset_index(drop=True)
    out.insert(0, "video_ms", ms.astype(np.int64) if np.all(ms == np.round(ms)) else ms)
    return out


def lead_video_ms(tracks_csv: Path) -> np.ndarray:
    tr = pd.read_csv(tracks_csv, usecols=["video_ms", "is_lead"])
    tr = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1]
    return pd.to_numeric(tr["video_ms"], errors="coerce").dropna().to_numpy(float)


# ------------------------------------------------------------------ QC
def qc_plot(seg: str, gps: pd.DataFrame, fixes: pd.DataFrame, index: WayIndex, path: Path, pad_m: float = 150.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = to_enu(gps.lat.to_numpy(float), gps.lon.to_numpy(float), index.lat0, index.lon0)
    x0, x1, y0, y1 = x.min() - pad_m, x.max() + pad_m, y.min() - pad_m, y.max() + pad_m
    fig, ax = plt.subplots(figsize=(9, min(max(9 * (y1 - y0) / max(x1 - x0, 1), 3), 14)))
    sel = ~((np.maximum(index.x1, index.x2) < x0) | (np.minimum(index.x1, index.x2) > x1)
            | (np.maximum(index.y1, index.y2) < y0) | (np.minimum(index.y1, index.y2) > y1))
    for j in np.nonzero(sel)[0]:
        ax.plot([index.x1[j], index.x2[j]], [index.y1[j], index.y2[j]], color="tab:blue" if index.oneway[j] else "0.75",
                lw=1.0 if index.oneway[j] else 0.7, zorder=1)
    dv = fixes.divided.to_numpy(int) == 1
    um = fixes.way_id.to_numpy(int) == -1
    ax.scatter(x[~dv & ~um], y[~dv & ~um], s=9, c="tab:green", label="not divided", zorder=3)
    ax.scatter(x[dv], y[dv], s=9, c="tab:red", label="divided", zorder=4)
    ax.scatter(x[um], y[um], s=9, c="k", label="unmatched", zorder=2)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_title(f"{seg}: GPS fixes over OSM ways (blue = oneway, grey = two-way)")
    ax.legend(loc="best", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def test_segment_ids(path: Path = Path(T_SEGMENTS)) -> list[str]:
    """11 test segment ids: t_segments.txt (comma-separated LaneTeach_<id>.mp4 paths) minus the 4 non-test ones."""
    txt = path.read_text(encoding="utf-8")
    ids = [p.strip().split("LaneTeach_")[-1].removesuffix(".mp4") for p in txt.replace("\n", ",").split(",") if p.strip()]
    return [i for i in ids if i.split("_")[-1] not in EXCLUDE]


def all_segments(path: Path = Path(T_SEGMENTS)) -> list[str]:
    txt = path.read_text(encoding="utf-8")
    return [p.strip().split("LaneTeach_")[-1].removesuffix(".mp4") for p in txt.replace("\n", ",").split(",") if p.strip()]


RUN_NAME_FMT = "T_{seg}"


def run_name(fmt: str, seg: str) -> str:
    """Run folder of a segment under --runs-root (default T_<seg>)."""
    return fmt.format(seg=seg)


def road_name(road_fmt: str | None, run_fmt: str, seg: str) -> str:
    """Folder under <out>/road/ of a segment: --road-name-fmt, default = the run folder name."""
    return (road_fmt or run_fmt).format(seg=seg)


def parse_segments(arg: str) -> list[str]:
    """--segments comma list -> ids (blank items dropped, duplicates removed, order kept)."""
    out: list[str] = []
    for s in arg.split(","):
        s = s.strip()
        if s and s not in out:
            out.append(s)
    return out


def select_segments(segments: str | None, segments_file: Path) -> tuple[list[str], list[str]]:
    """(segments whose GPS enters the bbox, test segments). --segments overrides the segments file: both lists are exactly those ids."""
    if segments:
        ids = parse_segments(segments)
        if not ids:
            raise ValueError("--segments is empty")
        return ids, list(ids)
    return all_segments(segments_file), test_segment_ids(segments_file)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pbf", type=Path, default=Path("E:/ext/osm/vietnam-latest.osm.pbf"))
    ap.add_argument("--gps-root", type=Path, default=Path(GPS_ROOT))
    ap.add_argument("--runs-root", type=Path, default=Path(RUNS_ROOT), help="folder with T_<id>/tracks.csv (lead rows)")
    ap.add_argument("--segments-file", type=Path, default=Path(T_SEGMENTS))
    ap.add_argument("--out", type=Path, default=Path("E:/week_runs/a59"))
    ap.add_argument("--skip-md5", action="store_true", help="tests only")
    ap.add_argument("--segments", default=None,
                    help="comma list of segment ids; overrides --segments-file (no 15/11 logic): exactly these ids give the bbox and are the test segments")
    ap.add_argument("--run-name-fmt", default=RUN_NAME_FMT,
                    help="run folder of a segment under --runs-root, {seg} = segment id (comma2k19: pcD1ekfh_{seg})")
    ap.add_argument("--road-name-fmt", default=None,
                    help="folder name under <out>/road/, as --road-dir of warn_rules_replay.py looks it up (<run folder name>/road.csv); default = --run-name-fmt")
    a = ap.parse_args(argv)
    md5 = None if a.skip_md5 else verify_md5(a.pbf)
    segs15, segs11 = select_segments(a.segments, a.segments_file)
    gps15 = {s: read_gps(a.gps_root / s / "gps.csv") for s in segs15}
    area = a.out / "osm_area.json"
    bbox = gps_bbox(list(gps15.values()))
    meta = extract_area(a.pbf, bbox, area)
    meta["pbf_md5"] = md5
    ways = json.loads(area.read_text(encoding="utf-8"))["ways"]
    lat0, lon0 = (bbox["lat_min"] + bbox["lat_max"]) / 2, (bbox["lon_min"] + bbox["lon_max"]) / 2
    index = WayIndex(ways, lat0, lon0)
    stats = {"pbf_md5": md5, "osmium": meta["osmium"], "bbox": bbox, "n_segments_gps": len(segs15), "ways": len(ways),
             "segments_in_index": int(len(index.x1)), "oneway_ways": int(sum(w["oneway"] != "no" for w in ways)),
             "dual_carriageway_ways": int(sum(w["dual_carriageway"] for w in ways)),
             "highway_types": pd.Series([w["highway"] for w in ways]).value_counts().head(12).to_dict()}
    per_seg = {}
    for s in segs11:
        g = gps15[s]
        fx = match_fixes(g, index)
        run = run_name(a.run_name_fmt, s)
        lead_ms = lead_video_ms(a.runs_root / run / "tracks.csv")
        rd = road_rows(fx, lead_ms)
        d = a.out / "road" / road_name(a.road_name_fmt, a.run_name_fmt, s)
        d.mkdir(parents=True, exist_ok=True)
        rd.to_csv(d / "road.csv", index=False)
        qc_plot(s, g, fx, index, a.out / "road_qc" / f"{s}.png")
        fm = fx.video_ms.to_numpy(float)
        gap = float(np.median(np.abs(np.subtract.outer(lead_ms[::50], fm)).min(axis=1)) / 1000.0) if len(lead_ms) and len(fm) else None
        per_seg[s] = {"fixes": int(len(fx)), "fraction_divided": float(fx.divided.mean()) if len(fx) else None,
                      "fraction_unmatched": float((fx.way_id == -1).mean()) if len(fx) else None,
                      "fraction_held": float(fx.held.mean()) if len(fx) else None,
                      "lead_rows_divided": float(rd.divided.mean()) if len(rd) else None, "lead_ms_rows": int(len(rd)),
                      "median_gap_to_nearest_fix_s": gap}
    (a.out / "road_qc").mkdir(parents=True, exist_ok=True)
    (a.out / "road_qc" / "summary.json").write_text(json.dumps({"osm": stats, "segments": per_seg}, indent=1), encoding="utf-8")
    print(json.dumps({"osm": stats, "segments": per_seg}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
