# Kiro spec — amendment 59: S12 (OSM divided road), S13 (range persistence), S14 (standstill + launch), LOSO evaluation

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_59` first (exact rules and grids; do not change them).
Read `scripts/phone/warn_rules_replay.py` (suppressor lifecycle S2-S10, `EGO_COLS`, `--ego-dir`, `--calib`, `--view-probs`,
S9 window features). Do not commit. D: read only. Another Kiro job may be editing Android `.kt` files — do not touch
`apps/android`. Outputs under `E:/week_runs/a59/`.

## A. `scripts/phone/osm_divided.py` (+ tests)
- Input: `E:/ext/osm/vietnam-latest.osm.pbf` (wait until `E:/ext/osm/vietnam-latest.osm.pbf.md5` exists and md5 matches),
  GPS `E:/A73_raw/drive_20261004/raw/Documents/LaneTeach/<seg>/gps.csv` (elapsed_ns, utc_ms, lat, lon, h_acc_m, speed_mps,
  bearing_deg, video_ms).
- Use `osmium` (pyosmium) if installed, else install `osmium` with pip into the Windows Python (record the version). Extract
  `highway=*` ways inside the bbox of all 15 segments' GPS + 500 m margin -> `E:/week_runs/a59/osm_area.json` (ways with
  node coords, oneway, dual_carriageway, highway, name). Do NOT send coordinates to any online service.
- Map-matching per GPS fix: candidate ways with perpendicular distance <= 15 m (local ENU metres), heading difference < 30 deg
  between the way segment direction (respecting oneway direction) and GPS bearing (if bearing missing or speed < 2 m/s, keep
  the previous match); choose the nearest. `divided` = the matched way has oneway=yes (or dual_carriageway=yes) AND another
  oneway way whose direction differs by > 150 deg lies within 40 m (parallel, opposite). Interpolate to every lead row
  video_ms (nearest fix). Output `E:/week_runs/a59/road/T_20261004_<seg>/road.csv` (video_ms, way_id, divided, dist_m,
  heading_diff_deg) for the 11 test segments (`E:/week_runs/t_segments.txt` minus 090054 / 094055 / 100056 / 122655).
- QC output: `E:/week_runs/a59/road_qc/<seg>.png` — GPS track coloured by divided / not divided over the extracted ways
  (matplotlib, Agg), plus summary.json (fraction of time divided per segment, unmatched fraction).
- Tests (synthetic): straight two-way road vs a dual carriageway pair; GPS with 4 m noise; heading filter; unmatched.

## B. Suppressors in `warn_rules_replay.py` (same lifecycle as S9: block a NEW lead onset; the lead may re-fire later)
- `S12:m=<M>` + `--road-dir DIR`: block when road `divided` at the onset video_ms AND closing_1s > v_ego + m (S9's 1 s range
  slope feature, >= 3 rows else no block) AND |v_lat_1s| < 0.5 m/s (slope of calibrated X over the same window, `--calib`).
- `S13:k=<K>,w=<W>,rmax=<R>`: an onset is allowed only once the lead level >= 1 has held for >= k consecutive lead rows AND the
  median range of the lead track over the last w s <= rmax (the onset time becomes that later row).
- `S14:a=<A>` (+ `--ego-dir`): block a NEW onset when ego speed < 1 m/s AND the max of `along_mps2` over the last 1 s < a.
- Folder suffixes like the existing ones; all off -> outputs byte-identical (test). Tests per suppressor: block / no block /
  re-fire / boundary.

## C. `scripts/phone/loso_eval.py` (+ tests)
Inputs: replay output dirs per (fix, grid point), the owner labels `E:/week_runs/label_t11/label_F.csv` (+ the new-onset
labels file when provided), segment durations from the runs. Onset matching to labels: same segment, |dt| <= 1.0 s (as
a73_label_onsets). Per fold (11): pick the grid point maximising score = invalid removed - 10 x valid-threat lost (vs S0) on
the 10 training segments (ties -> fewer lost, then the more conservative point), evaluate on the held-out segment. Report
aggregated held-out: invalid/h (Poisson CI), valid-threat lost, score, per-segment lost, chosen point per fold, and for S13
the median warning TTC (lead ttc_s at onset) of kept valid threats vs S0. Unlabelled onsets: list them (segment, t_s,
variants) to `E:/week_runs/a59/unlabelled.csv`; scored as invalid (pessimistic) until labels exist. Gate per amendment_59.
Tests: synthetic folds with known answer.

## D. Run
- All grid points: S12 m {2, 5}; S13 k {3, 5} x w {0.5, 1.0} x rmax {30, 40}; S14 a {0.3, 0.6}; and the combination
  S12+S13+S14 (grid = product of the three per-fix grids, chosen per fold like the others) on the 11 group-T runs
  (`E:/week_runs/a58/t11/runs`, calib `E:/week_runs/a58/calib_a73_t11.json`, ego `E:/week_runs/ego`) in WSL with
  `/home/admin_mugen/adas_exp/.venv/bin/python` -> `E:/week_runs/a59/replay/`.
- Cut blind clips for every unlabelled onset with `scripts/phone/a73_label_onsets.py` (same style) into
  `E:/week_runs/label_a59/`; do NOT include labelled ones.
- Run loso_eval (pessimistic, before new labels) -> `E:/week_runs/a59/loso_pre.json`.

Reply with diff summary, pytest counts, OSM extraction stats (ways, divided fraction per segment), QC image paths, number of
unlabelled onsets, and the pessimistic LOSO table.
