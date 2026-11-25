# Kiro spec: addendum 59c, S12 on comma2k19 (GPS extraction + osm_divided generalisation)

Workspace: E:\wt_app_test.

FORBIDDEN:
- commit, push, deleting files;
- reading dataset images;
- editing `docs/reports/app/app_fps_protocol_v1.json`, `contracts`, `contracts.py`, `pipeline.py`.

The A73 behaviour of `scripts/phone/osm_divided.py` must stay byte-for-byte the same with its default arguments: the existing tests in
`tests/phone/test_osm_divided*.py` must still pass.

## 1. Create `scripts/phone/c2k_gps_extract.py`
- Runs in the comma2k19 venv (`~/c2k_venv`, pycapnp, numpy, pandas) like `E:/week_runs/c2k_radar_label.py`. A copy for reading is at
  `.kiro_ref/c2k_radar_label.py`; reuse its index.txt -> zip-member mapping and its t0 = `global_pose/frame_times[0]` convention.
- CLI: `--cereal <cereal_v052 dir> --zip <Chunk_1.zip> --index <index.txt> --c1-root /mnt/e/datasets/comma2k19/c1 --out <dir>
  [--hz 1]`.
- For each line `cNNN <path>` of index.txt:
  - read `raw_log.bz2` of that segment from the zip;
  - collect the `gpsLocationExternal` events (fall back to `gpsLocation` when there is none): latitude, longitude, altitude, speed,
    bearingDeg, accuracy;
  - t = logMonoTime / 1e9 - t0;
  - keep one fix per 1 / hz s (the first fix of each bin);
  - write `<out>/<cNNN>/gps.csv` with the A73 columns `elapsed_ns, utc_ms, lat, lon, alt_m, h_acc_m, speed_mps, speed_acc_mps,
    bearing_deg, bearing_acc_deg, video_ms`:
    - elapsed_ns = logMonoTime;
    - utc_ms = the event timestamp (ms) when present, else empty;
    - speed_acc / bearing_acc empty when absent;
    - video_ms = round(t * 1000).
- Print one JSON line per segment: fixes, first / last video_ms, source event type.
- Segments without any GPS event: no file, listed in `<out>/summary.json`.

## 2. Modify `scripts/phone/osm_divided.py`
- New optional arguments:
  - `--segments` (comma list) overrides `--segments-file`; when set, the 15-segment logic is skipped and exactly these segment ids
    are used, both for the bbox and as the test segments;
  - `--run-name-fmt` (default `T_{seg}`): run folder of a segment under `--runs-root`. For comma2k19 it is `pcD1ekfh_{seg}`.
  - `--road-name-fmt` (default = `--run-name-fmt`): the folder name written under `<out>/road/`. For comma2k19 it is
    `base_pcD1ekfh_{seg}`, the replay output names without the suppressor suffix, as `warn_rules_replay.py --road-dir` looks them up.
    Read `warn_rules_replay.py` (`road_divided_fn`, road-dir lookup) to confirm the exact name it looks for, and match it.
- GPS for a segment stays `<gps-root>/<seg>/gps.csv`.
- Keep the md5 check (`<pbf>.md5` exists for California).
- Add a test in `tests/phone/test_osm_divided_args.py` that the defaults reproduce the old run-name / segment behaviour, and that
  `--segments c001,c002 --run-name-fmt pcD1ekfh_{seg}` builds the expected paths. No pbf needed: test the path helpers; refactor them
  into small functions if needed.

## Acceptance (run by Claude)
- `python -m pytest -q tests/phone` green.
- WSL run of `c2k_gps_extract.py` on the 188 segments.
- `osm_divided.py --pbf E:/ext/osm/california-261124.osm.pbf --gps-root <gps out> --runs-root E:/week_runs/c2k_gh/in --segments
  c001..c188 --run-name-fmt pcD1ekfh_{seg} --out E:/week_runs/a59c`.
