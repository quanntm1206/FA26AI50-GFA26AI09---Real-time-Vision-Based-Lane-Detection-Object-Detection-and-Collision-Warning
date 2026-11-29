# Kiro spec — amendment 49: parity of the Kotlin S9Gate with the Python mirror on a real phone log

Goal: show that `S9Gate.kt` blocks exactly the same onsets as `warn_rules_replay.py` S9 on real A73 data. Do not commit.

## 1. Fixture generator (Python) — `scripts/phone/s9_parity_fixture.py`
Inputs: `--ref-run DIR` (a ref mirror run folder, e.g. `/mnt/e/week_runs/a45/ref/base_T_20261004_100056`: tracks.csv with the mirror
levels), `--s9-run DIR` (the S9 output of the same run, e.g. `/mnt/e/week_runs/a45/s9/base_T_20261004_100056_S9m9hw1.0`),
`--ego CSV` (`/mnt/e/week_runs/ego/a73_20261004_100056.csv`), `--calib JSON` + `--seg 20261004_100056` (calib_a73.json entry),
`--out DIR`.
Writes `OUT/s9_parity_rows.csv.gz` with, in file order of tracks.csv: `video_ms, track_id, range_m, x1, x2, y2, is_lead, level`
(level = the REF mirror level, i.e. before S9) plus `ego_mps` (nearest ego sample, 150 ms tolerance like warn_rules_replay), and
`OUT/s9_parity_expected.csv` = the lead onsets blocked by Python: rows where the ref lead row is a new onset of its track
(previous lead row of that track level 0, this >= 1) and the S9 run has level 0 on the same row. Also `OUT/meta.json` (cx, v0, H, m, hw,
counts). Read how warn_rules_replay.py computes the S9 history (rows of every track per video_ms, X = (u - cx) * H / (y2 - v0),
skip when y2 <= v0 + 2) and the onset definition, and mirror them exactly.

## 2. Kotlin JVM test — `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/S9ParityTest.kt`
Reads the two fixture files from `apps/android/app/src/testProto/resources/s9parity/` (copy them there; gzip allowed, keep the
resource < 10 MB — if larger, keep only the first N minutes that contain at least 3 expected blocks and say which), replays the rows
frame by frame (group by video_ms in order): `observe` every row, then for lead rows that are a new onset per the ref level history
(previous lead row of that track level 0 -> this >= 1, where a blocked onset counts as level 0 like the Python) call `blockOnset` with
`ego_mps` (NaN -> null). Assert the set of blocked (video_ms, track_id) equals the expected set exactly; print counts.

## 3. Generate for the dev segment with the most Python blocks among 090054 / 094055 / 100056 (compute from the a45 ref / s9 folders)
Run the generator in WSL (`/home/admin_mugen/adas_exp/.venv/bin/python`), copy the fixture, run
`apps/android/gradlew.bat --offline testProtoDebugUnitTest` (from apps/android). Reply with: segment used, expected block count,
Kotlin block count, test result line, total tests / failures.
