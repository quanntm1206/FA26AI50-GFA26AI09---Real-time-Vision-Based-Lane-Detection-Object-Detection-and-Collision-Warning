"""amendment 59: fixture for the Kotlin S12 tests (S12ParityTest.kt) from the real group-T runs of the LOSO pre-registration.

  python scripts/phone/s12_parity_fixture.py --out apps/android/app/src/testProto/resources/s12parity

Inputs (defaults = the a59 grid): per test segment the base replay `S0/base_T_<id>/tracks.csv` (levels before S12), the S12 replay
`S12/m2/base_T_<id>_S12m2/tracks.csv` (levels after S12, m = 2), the road.csv of osm_divided.py, the ego csv, the calibration and gps.csv.
Writes into OUT:
  s12_parity_rows.csv.gz   seg, video_ms, track_id, range_m, x1, x2, y2, is_lead, level (S0 level), ego_mps, divided (Python `divided_at`, 0/1)
                           only the tracks that are a lead row with S0 level >= 1 at some time (S12 state is per track, other tracks cannot matter)
  s12_parity_expected.csv  seg, video_ms, track_id: the lead onsets the S12 run blocked (onset = previous lead row of the track at the S12 run's level 0)
  s12_gps.csv.gz           seg, video_ms, lat, lon, speed_mps, bearing_deg, way_id, divided: every GPS fix and its Python map match (match_fixes)
  osm_subset.bin / .json   the road table (osm_road_asset format, same ENU origin as the app asset) of the ways within 60 m of any fix
  meta.json                per segment cx / v0 / H, m, counts
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osm_divided as od  # noqa: E402
import osm_road_asset as ra  # noqa: E402
from s9_parity_fixture import lead_onsets  # noqa: E402
from warn_rules_replay import attach_ego, road_divided_fn  # noqa: E402

SUBSET_REACH_M = 60.0


def build_segment(seg: str, ref: pd.DataFrame, s12: pd.DataFrame, ego: pd.DataFrame, road: pd.DataFrame):
    """(rows, expected, counts) of one segment."""
    if len(ref) != len(s12):
        raise ValueError(f"{seg}: S0 run has {len(ref)} rows, S12 run {len(s12)}")
    for c in ("video_ms", "track_id"):
        a = pd.to_numeric(ref[c], errors="coerce").fillna(-1).to_numpy(float)
        b = pd.to_numeric(s12[c], errors="coerce").fillna(-1).to_numpy(float)
        if not np.array_equal(a, b):
            raise ValueError(f"{seg}: S0 and S12 run differ in column {c}")
    ref = attach_ego(ref.reset_index(drop=True), ego)
    s12 = s12.reset_index(drop=True)
    ref_lv = pd.to_numeric(ref["level"], errors="coerce").fillna(0).to_numpy(int)
    s12_lv = pd.to_numeric(s12["level"], errors="coerce").fillna(0).to_numpy(int)
    onset = lead_onsets(ref.assign(level=ref_lv), ref_lv, prev_level=s12_lv)      # onset by the history after S12 (Python onset_free)
    blocked = onset & (s12_lv == 0)
    vm = pd.to_numeric(ref["video_ms"], errors="coerce").to_numpy(float)
    div_at = road_divided_fn(road)
    lead = np.nan_to_num(pd.to_numeric(ref["is_lead"], errors="coerce").to_numpy(float)) == 1
    tid = pd.to_numeric(ref["track_id"], errors="coerce")
    keep_ids = set(tid[lead & (ref_lv >= 1)].dropna().astype(int))
    keep = tid.notna().to_numpy() & tid.fillna(-1).astype(int).isin(keep_ids).to_numpy()
    rows = pd.DataFrame({
        "seg": seg, "video_ms": vm, "track_id": tid,
        "range_m": pd.to_numeric(ref["range_m"], errors="coerce"), "x1": pd.to_numeric(ref["x1"], errors="coerce"),
        "x2": pd.to_numeric(ref["x2"], errors="coerce"), "y2": pd.to_numeric(ref["y2"], errors="coerce"),
        "is_lead": lead.astype(int), "level": ref_lv, "ego_mps": ref["ego_speed_mps"],
        "divided": [int(div_at(float(v))) if np.isfinite(v) else 0 for v in vm],
    })[keep]
    exp = pd.DataFrame({"seg": seg, "video_ms": vm[blocked].astype("int64"), "track_id": tid[blocked].astype("int64")})
    counts = {"rows": int(len(ref)), "kept_rows": int(keep.sum()), "onsets": int(onset.sum()), "blocked": int(blocked.sum()),
              "level_diff_rows": int((ref_lv != s12_lv).sum()),
              "level_diff_nonblock_rows": int(((ref_lv != s12_lv) & ~(lead & (ref_lv >= 1) & (s12_lv == 0))).sum()),
              "onsets_on_divided": int((onset & np.array([div_at(float(v)) if np.isfinite(v) else False for v in vm])).sum())}
    return rows, exp, counts


def subset_area(area: dict, index: od.WayIndex, fixes_xy: list[tuple[float, float]]) -> dict:
    """The area dict reduced to the ways with a segment within SUBSET_REACH_M of any fix (same meta -> same ENU origin)."""
    ways = set()
    for px, py in fixes_xy:
        idx, _ = index.dist(px, py, SUBSET_REACH_M)
        ways.update(int(w) for w in index.way[idx])
    return {"meta": area["meta"], "ways": [area["ways"][k] for k in sorted(ways)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--a59", type=Path, default=Path("E:/week_runs/a59"))
    ap.add_argument("--ego-dir", type=Path, default=Path("E:/week_runs/ego"))
    ap.add_argument("--calib", type=Path, default=Path("E:/week_runs/a58/calib_a73_t11.json"))
    ap.add_argument("--gps-root", type=Path, default=Path(od.GPS_ROOT))
    ap.add_argument("--area", type=Path, default=None, help="default <a59>/osm_area.json")
    ap.add_argument("--segments-file", type=Path, default=Path(od.T_SEGMENTS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--m", type=float, default=2.0)
    a = ap.parse_args(argv)
    area = json.loads((a.area or a.a59 / "osm_area.json").read_text(encoding="utf-8"))
    bb = area["meta"]["bbox"]
    lat0, lon0 = (bb["lat_min"] + bb["lat_max"]) / 2.0, (bb["lon_min"] + bb["lon_max"]) / 2.0
    index = od.WayIndex(area["ways"], lat0, lon0)
    calib = json.loads(a.calib.read_text(encoding="utf-8"))
    all_rows, all_exp, all_gps, fixes_xy, per_seg = [], [], [], [], {}
    for seg in od.test_segment_ids(a.segments_file):
        sid = seg.split("LaneTeach_")[-1]
        ref = pd.read_csv(a.a59 / "replay" / "S0" / f"base_T_{sid}" / "tracks.csv")
        s12 = pd.read_csv(a.a59 / "replay" / "S12" / f"m{a.m:g}" / f"base_T_{sid}_S12m{a.m:g}" / "tracks.csv")
        ego = pd.read_csv(a.ego_dir / f"a73_{sid}.csv")
        road = pd.read_csv(a.a59 / "road" / f"T_{sid}" / "road.csv")
        rows, exp, counts = build_segment(sid, ref, s12, ego, road)
        gps = od.read_gps(a.gps_root / sid / "gps.csv")
        fx = od.match_fixes(gps, index)
        x, y = od.to_enu(gps.lat.to_numpy(float), gps.lon.to_numpy(float), lat0, lon0)
        fixes_xy += list(zip(x.tolist(), y.tolist()))
        all_gps.append(pd.DataFrame({"seg": sid, "video_ms": gps.video_ms.to_numpy(float), "lat": gps.lat.map(repr), "lon": gps.lon.map(repr),
                                     "speed_mps": gps.speed_mps, "bearing_deg": gps.bearing_deg, "way_id": fx.way_id.to_numpy(int),
                                     "divided": fx.divided.to_numpy(int)}))
        all_rows.append(rows)
        all_exp.append(exp)
        c = calib[sid]
        per_seg[sid] = {**counts, "fixes": int(len(gps)), "cx": float(c["cx"]), "v0": float(c["v0"]), "H": float(c["H"])}
        print(sid, per_seg[sid], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in (("s12_parity_rows.csv.gz", pd.concat(all_rows)), ("s12_gps.csv.gz", pd.concat(all_gps))):
        with gzip.GzipFile(a.out / name, "wb", mtime=0) as f:
            f.write(df.to_csv(index=False).encode("utf-8"))
    pd.concat(all_exp).to_csv(a.out / "s12_parity_expected.csv", index=False)
    blob, info = ra.build(subset_area(area, index, fixes_xy))
    (a.out / "osm_subset.bin").write_bytes(blob)
    (a.out / "osm_subset.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    meta = {"m": a.m, "segments": per_seg, "subset_ways": info["ways"], "subset_bytes": info["bytes"],
            "onsets": sum(v["onsets"] for v in per_seg.values()), "expected_blocks": sum(v["blocked"] for v in per_seg.values())}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "segments"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
