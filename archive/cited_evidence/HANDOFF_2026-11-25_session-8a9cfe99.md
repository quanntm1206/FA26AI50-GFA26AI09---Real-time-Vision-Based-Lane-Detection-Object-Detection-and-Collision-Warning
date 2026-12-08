# HANDOFF — session 8a9cfe99 (2026-11-23 → 2026-11-25): FCW false-warning study on the A73 phone app

Repo: `E:\wt_app_test`, branch `app/exp-test-20261110`. **83+ local commits are NOT pushed** (push was blocked in AFK
mode; ask the owner before `git push`). Source of truth for every decision and number:
`docs/reports/app/app_fps_protocol_v1.json` → keys `amendment_36` … `amendment_59` (each has `registered`, rules, `result*`).
Owner talks Vietnamese, casual ("bro"/"tui"); reply in Vietnamese with English technical terms.

## 1. Goal and hard rules (owner)
Goal: reduce Forward Collision Warning (FCW) false warnings of the A73 phone ADAS app (Samsung A73, camera-only) without
losing real warnings; measure against industry / open-source systems; produce thesis-grade evidence.

Rules (never break):
- **Register an amendment in the protocol json BEFORE any number** (commit it); a gate is never relaxed after seeing
  results — a new rule is a new amendment tested on data it has not seen.
- One change at a time. Default app behaviour changes only after: Kotlin port (default off), parity, ABBA on the phone
  **on battery**, owner video approval, owner's explicit OK, in its own commit.
- Phone benches/runs: battery only (never on the charger), thermal status 0 at start, battery ≥ 25 %. Device adb
  `192.168.101.13:5555` (wifi), adb `E:/Android/Sdk/platform-tools/adb.exe`. Owner may set time windows ("không đụng phone
  trước 23:00").
- **Kiro writes repo code** (`kiro-cli chat --no-interactive --trust-tools=fs_read,fs_write,execute_bash "<prompt>"`, run in
  background with a log, spec in `docs/specs/kiro_*.md`); Claude reviews, runs tests, commits. Kiro timeouts (124) happen —
  check outputs and relaunch only the missing part.
- D: is nearly full (2.8 GB, stop rule 2.5 GB) → **D: read only**, write to E:. E: ~20 GB free.
- Owner hand labels use the IVBSS definition (valid = vehicle in actual/intended path; `threat_developed` y/n). Labels are
  blind (system names hidden). Label pages: `E:/week_runs/make_label_page.py <dir>` (labels.csv + clips/).
- Privacy: never send GPS/location to online services (OSM processed offline).

## 2. Pipeline facts
- App default "S0 + geo_hold": range v2m, TTC ekf_h, ttc_gate on40, lane model `ufldv2s800_a13d2_htp` (UFLD student,
  QNN HTP), detector `yolo11n_e5_544x960_fp16_dd` (LiteRT GPU), lead `geo_hold`, `onset_gate=off`. Headless RunConfig
  default lead is `app`; interactive default `AppDefaults.LEAD="geo_hold"` (amendment 26).
- PC mirror chain (100 % parity with phone onsets): group-T phone runs `E:/week_runs/tier2/T/T_<seg>` →
  `scripts/phone/warn_rules_replay.py` (suppressors S2–S14, `--ego-dir E:/week_runs/ego`, `--calib`, `--view-probs`,
  `--road-dir`) → onsets; lane-model swaps via the 56b chain (`E:/week_runs/a56b/{infer_all.ps1,post.py}`,
  `scripts/phone/geo_hold_lanes_replay.py`, `scripts/phone/dev_fcw_readout.py`).
- Data: A73 drive `E:/A73_raw/drive_20261004` (15 × 20-min segments; video `raw/Movies/LaneTeach/LaneTeach_<seg>.mp4`,
  GPS 1 Hz `raw/Documents/LaneTeach/<seg>/gps.csv`). Dev = 090054/094055/100056 (107 owner labels
  `E:/week_runs/label_dev4`), fresh dev = 122655 (`label_g1`), **test = 11 segments** 082052 084053 092055 102057 105903
  111903 113904 120654 124656 130656 132657 (all now labelled: `E:/week_runs/label_t11/label_F.csv`, 177 onsets; owner
  notes in `note`). Calibration `E:/week_runs/a58/calib_a73_t11.json`.

## 3. Results (official, cite these)
- **Official S0 (amendment 58):** 26.2 invalid/h (95 % CI 20.7–32.7) on the 11 test segments, 2.98 h, 78 invalid / 96 valid
  (87 developed threats). 9 untouched segments alone: 26.8/h. Segment 124656: 0 onsets.
- Root cause (amendments 45–57): 94 % of invalid onsets are oncoming/adjacent vehicles swallowed by the student ego-lane
  polygon. Step 0 (56): 46/62 invalid have a painted line between lead and ego path. CARLA: a13d2 lanes 267 false vs CLRNet
  lanes 20 (amendment 56 step 1).
- Failed (all registered gates): S2–S11 (41–52), S10v2 (55: viewpoint classifier front precision 0.27 ≪ 0.9), CARLA radar
  (53: −43 %, misses unchanged), lane fine-tunes 56a (+1.56 pt vs +10) and 57 (early stop: CARLA held-out oncoming false
  50 → 46, needed ≤ 25; owner-val +6.25 pt, G3/CULane OK), S9/S10 under the relaxed 1:10 gate (58: net −3 / −24).
- **Amendment 59 (LOSO over the 11 labelled segments, pessimistic, `E:/week_runs/a59/loso_pre.json`):**
  **S12 OSM divided-road gate PASS** — 26.2 → 24.2/h, 0/87 threats lost, score +6, m = 2 in all folds. S13 (range
  persistence) 12.8/h but 23 threats lost → FAIL; S14 (standstill + IMU launch) FAIL; combination FAIL.
- **S12 is in the app** (commit 26e9ae7, `onset_gate=s12`, default OFF): `OsmRoadIndex.kt`, `S12Gate.kt`, asset
  `osm_divided_hcm.bin` (4.4 MB, gitignored; regenerate `python scripts/phone/osm_road_asset.py --area
  E:/week_runs/a59/osm_area.json --out apps/android/app/src/proto/assets/osm_divided_hcm.bin`); parity 246/246; gradle 688/0.
- **External systems (amendments 58/59b):** openpilot v0.11.2 (`E:/ext/openpilot`, supercombo onnx) and flowpilot
  (`E:/ext/flowpilot`, f2) — disengaged FCW = learned hardBrakePredicted → **0 onsets** on A73 (3.7 h) and comma2k19
  (3.1 h), hard-brake recall 0/4; perception port checks 5.9 % / 6.8 % lead-range error vs radar. open-adas: not run
  (weights links dead). IVBSS / Apollo: not runnable (proprietary / no FCW module) — quote published numbers only.
- **Phone latency (A73, battery):** supercombo QDQ HTP+CPU p50 10.1 ms (thermal 3–4, skin 46 °C over 10 min), flowpilot
  strict HTP 22.1 ms, app lane HTP 18.7 ms, app detector 72 ms (throttled to 85 ms after 7 min in 1 of 2 runs)
  (`E:/week_runs/a58/level3/`, `level3_overnight/`).

## 4. Pending — continue here
1. **Owner is labelling two pages** (ask if done): `E:/week_runs/label_a59/label.html` (5 onsets, S13/combination only) and
   `E:/week_runs/label_a59_l57/label.html` (45 onsets from the L57 lane model). Exports go to each folder as `labels.csv`
   (check Downloads if not copied).
2. Re-run `scripts/phone/loso_eval.py` with those labels (final, not pessimistic) → record `amendment_59.result_loso_final`;
   S12 verdict will not change (it had no unlabelled onsets); L57 readout `E:/week_runs/a59/l57/readout.json` (pre-label:
   invalid 78→59, threats 88→82, 39 new) → gate it with the 1:10 LOSO rule.
3. **comma2k19 run of S0+S12/S13/S14** for the final table (addendum 59a; S12 OFF on comma2k19 — OSM covers Vietnam only).
4. Write reports: `docs/reports/app/openpilot_compare_v58.md`, `docs/reports/app/fp_fixes_v59.md`,
   `docs/reports/app/fcw_compare_final_v59.md` (one table: S0, S0+S12, S6/S9/S10, openpilot, flowpilot, open-adas not run,
   IVBSS context; A73 invalid/h + valid caught/lost, comma2k19, phone latency; limits: LOSO on seen data, ~3 h, 1 camera
   for openpilot, QDQ lead outputs untrusted).
5. If the owner wants S12 on: build the APK with the asset, run `pwsh scripts/phone/abba_s12.ps1 -Device
   192.168.101.13:5555` (084053 clip, A=off / B=s12, ~80 min, battery), parity json per B run, owner video approval, then a
   separate default-change commit (old path behind the flag).
6. Housekeeping awaiting the owner: `git push` of the branch; `E:/Local AI/AIBestConfig/.claude/settings.json` diff (the
   committed version is the AFK one); untracked `docs/handoff/HANDOFF_2026-11-23_session-d9269787.md` and
   `object_rv2/e5/*.npy` are not ours.

## 5. Key paths
| What | Where |
|---|---|
| Protocol (all amendments) | `docs/reports/app/app_fps_protocol_v1.json` |
| CARLA work | `scripts/carla/`, captures `E:/carla_onc/capture_onc_v2`, runs `E:/week_runs/a53v2b`, `a54`, `a56`, `a57` |
| Lane fine-tune tools | `scripts/lane/{finetune_student_a73.py,owner_lane_labels.py,owner_ego_eval.py,bdd_lane_labels.py}`, `scripts/carla/carla_lane_gt.py`, runs `E:/week_runs/a56`, `a57` |
| openpilot / flowpilot runners | `scripts/oprun/`, `scripts/ext_fcw/`, outputs `E:/week_runs/a58`, `a59b` |
| Amendment 59 | `scripts/phone/{osm_divided.py,loso_eval.py,osm_road_asset.py,s12_*}`, `E:/week_runs/a59/`, OSM `E:/ext/osm/vietnam-latest.osm.pbf` |
| Phone bench | `apps/android/.../{BenchActivity,OpModelBench,OpBenchPlan}.kt`, `scripts/phone/run_level3_bench.ps1`, `run_a58c_overnight.ps1` |
| Owner labels | `E:/week_runs/label_{dev4,g1,g3_b1,t11,line,lane,view,a59,a59_l57}` |
| Earlier report | `docs/reports/app/fcw_false_warning_v37.md`, `carla_radar_tradeoff_v53.md` |

## 6. Verification commands
- `python -m pytest tests/phone tests/carla tests/oprun tests/ext_fcw -q` (expect all green; `tests/lane` has ~10–13 old
  unrelated failures + a missing-artifact collection error).
- Android: `cd apps/android; ./gradlew.bat --offline -Dorg.gradle.jvmargs=-Xmx1536m --no-daemon :app:testProtoDebugUnitTest
  :app:assembleAdastestDebug` (688 tests, 0 failures at commit 07cb468). Low RAM crashes the daemon when many jobs run.
- WSL python for replays: `/home/admin_mugen/adas_exp/.venv/bin/python` (call with `MSYS_NO_PATHCONV=1 wsl ...`).
