# FA26AI71 — Lane: full report (2026-09-18 → 2026-11-04)

Project: Real-time Vision-Based Lane Detection, Object Detection and Collision Warning for Driver Assistance (FA26AI71).
This report covers **all lane work** from the first data audit to the A73 phone FPS study, with every number linked to its source.
Research prototype, **not a safety system**.

Path legend: `R` = main repo checkout, `W` = this branch (`app/exp-lane-phone-fps`), `P` = `E:\wt_phone` worktree,
`Q` = `E:\FA26AI71_Quan\artifacts\lane`, vault = `E:\Knowledge\ResearchVault\wiki\ai-research\cv\adas`.
Files under `docs/` without a prefix are in this branch.

## Contents
1. Summary
2. Timeline
3. Lane detection models (CULane)
4. CARLA lane-crossing work (RV2, RV3)
5. Lane marking type (C13 → C16)
6. Lane events (crossing / lane change) on the A73
7. Ego corridor and A73 calibration
8. PC real-time feasibility
9. Phone (Samsung A73): lane FPS study, 2026-11-03 → 11-04
10. Current app defaults
11. Limitations and open gaps
12. Report and data index

---

## 1. Summary

| Item | Result | Status | Source |
|---|---|---|---|
| Baseline UFLD-R18, CULane test | F1 69.44 ± 0.10 (3 seeds; paper 68.40) | reproduced (+1.04) | `docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md` l.23 |
| Baseline LaneATT-R18, CULane test | F1 74.95 ± 0.39 (paper 75.13) | reproduced (−0.18) | same, l.24 |
| **CLRNet-R18, CULane test** | **F1 79.14 ± 0.23** (paper 79.58) | **chosen** | same, l.25; `analysis/lane_seed_results.json` |
| CLRNet int8 (backbone+neck) ONNX, CULane test | F1 0.7927 vs fp32 ONNX 0.7934 | accepted on PC (gate ≥ 0.7806) | same, l.263 |
| Marking type C16, BDD100K locked test | accuracy 0.946 on covered boundaries, coverage 0.979 | NO-GO (gate 0.95, −0.004) | same, l.26, l.284 |
| Marking type C16b, A73 route | 640/646 = 0.991 | conditional GO (frames with ego lane) | same, l.27 |
| Lane events on A73 (11 sessions) | recall 0.986, precision 0.852, direction 0.986, crossed marking 0.986 | all G1–G4 PASS (silver labels) | `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/summary.md` |
| CARLA crossing, unseen maps | frame F1 0.945–0.989; event F1 Town13 0.727, Town13x 0.881 | frame PASS, event FAIL on Town13/13x | `Bao_cao…md` l.28, l.312–319 |
| PC feasibility (RTX 5060 Ti) | lane + marking p95 53.35 ms (gate 66 ms) | GO | `Bao_cao…md` l.31; `P/docs/lane/rv3_status.md` |
| Phone A73, 10-min drive clip, before this study | pipeline 1.26 FPS (sync, policy v1, app stopped at 279 s); lane 0.12 results/s over minutes 4–10 | thermally bound | §9.2 |
| **Phone A73, new default (async + XNNPACK 4 + ThermalPolicy v4)** | **pipeline 3.31 FPS; lane 1.95 results/s in minute 1, 1.16/s over minutes 4–10 (×2.44 vs v2, ×9.9 vs v1)**; no CRITICAL, SKIN max 44.7 °C | **L1–L3 PASS (1 run)** | §9.7 |

## 2. Timeline

| Date | Phase | Outcome |
|---|---|---|
| 2026-09-18 | BDD100K lane label audit | 100,000 frames (70k/10k/20k) — `R/.artifacts/bdd100k_lane_download_audit_2026-09-18.json` |
| 2026-09-30 | Six-baseline CULane VAL screen (seed 17, official evaluator) | CLRNet-R18 0.8056, RESA-R50 0.7814, LaneATT 0.7596, UFLD-R18 0.7399, LSTR 0.5947, Canny-Hough 0.1214 — vault `experiments/2026-09-30-culane-six-baseline-validation-screen.md` |
| 2026-09-30 | Deployment roles | CLRNet = accuracy model, UFLD = fallback, LaneATT = Android candidate — vault `decisions/2026-09-30-lane-deployment-roles.md` |
| 2026-10-01 → 10-27 | 3-seed CULane test of UFLD / LaneATT / CLRNet | §3 |
| 2026-10-02 | RV2: CARLA label and crossing predictor gates | §4 |
| 2026-10-03 → 10-14 | RV3 H1–H4 | H1, H2 GO; H3, H4 NO-GO — `P/docs/lane/rv3_status.md` |
| 2026-10-03 → 10-27 | Marking type C13 → C14 → C16 | §5 |
| 2026-10-09 → 10-13 | Ego corridor, A73 calibration | §7 |
| 2026-10-14 → 10-15 | Lane events protocol + A73 test | §6 |
| 2026-11-01 → 11-03 | E5 phone bench (CLRNet 640, int8) | `P/docs/reports/e5/E5_report.md` |
| 2026-11-03 → 11-04 | Lane FPS on A73: async, threads, int8/640, split GPU, GridSample, NNAPI, thermal policies v1–v6 | §9; default → v4 |

## 3. Lane detection models (CULane)

- **Screen (VAL, seed 17, 2026-09-30):** CLRNet-R18 0.805592 best of six; 3-seed confirmation 0.798923 ± 0.003536.
- **Test (3 seeds 17/29/43):** UFLD-R18 69.44 ± 0.10, LaneATT-R18 74.95 ± 0.39, CLRNet-R18 79.14 ± 0.23 (VAL 74.28 / 76.78 / 79.89).
  Differences from the papers: +1.04 / −0.18 / −0.44 F1. CLRNet config uses batch 16 (paper 24).
  Run provenance (checkpoint + config SHA-256): `docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.md`.
- **Quantisation:** int8 backbone+neck (head fp32) CULane test 0.7927 vs fp32 0.7934, accepted by the pre-locked gate.
- **Phone input size:** CLRNet-R18 640×256 CULane VAL 0.7942 vs 800×320 0.8038 (`P/docs/reports/e5/E5_report.md`).
- **App-path VAL F1** (CULane VAL, app preprocessing, official C++ evaluator, `scripts/phone/lane_app_path_val.py`):
  800 fp32 0.805368; 800 int8 0.804093; 640 fp32 0.795347; 640 int8 0.795476; 800 GridSample rewrite 0.805368;
  800 split (fp16 TFLite backbone + ONNX head) 0.805381 (`docs/reports/lane/phone_lane_fps_v1.md`, `phone_lane_gs_v3.md`).
- Note: `Q/comparison/lane_model_comparison.md` lists CLRNet test F1 0.7906 for seed 17 alone (the 3-seed mean is 0.7914).

## 4. CARLA lane-crossing work (RV2, RV3)

RV2 (2026-10-02, `R/docs/reports/2026-10-02-lane-rv2-object-rv2-status.md`):
- Label gate: Town04 coverage 0.9924 (oracle agreement 0.9979), Town05 0.9917 — PASS (v3 labels had coverage 0.598, NO-GO).
- Predictor one-shot tests: Town05 coverage 0.089 / F1 0.712 NO-GO; Town03 crossing F1 0.916, marking accuracy 0.978;
  Town07 (sealed) F1 0.821 FAIL; Town15 crossing F1 0.982 PASS but marking 0.433 FAIL (curb counted as stripe);
  Town05 road 33/34 F1 0.870 NO-GO.
- Model screen on Town04: CLRNet sees the crossed line in 80 % of frames vs UFLD 13.6 %; crossed-line visibility CLRNet 0.803 vs
  LaneATT 0.347 (vault `decisions/2026-10-02-carla-top2-clrnet-laneatt.md`).

RV3 (2026-10-03 → 10-14, `P/docs/lane/rv3_status.md`):

| Goal | Result |
|---|---|
| H1 reproduce RV2 in the repo | GO (Town13x marking/crossing and BDD C14 reproduce exactly) |
| H2 end-to-end latency | GO: p95 53.35 ms (reference 80.5 ms), gate 66 ms, RTX 5060 Ti |
| H3 BDD real-image marking | NO-GO: C16 0.946 (gate 0.95), coverage 0.979; v2 blocked on human labels |
| H4 mixed markings / curves | not verifiable: Town06 curved routes have Road fraction 0.00 (11/11) |

Event-level crossing on unseen maps (FT1r4): Town12 0.917, Town11 1.000, Town13 0.727 FAIL, Town13x 0.881 FAIL; the 16 false
alarms are all near-line episodes (`Bao_cao…md` l.312–319).

## 5. Lane marking type (C13 → C16)

- Classes: solid / broken × single / double + UNKNOWN (abstain). Train share: broken-single 48.4 %, solid-single 39.0 %,
  solid-double 11.0 %, mixed 1.6 %.
- C13 (CARLA only) → C14 (+ real BDD images): BDD val 0.737 → 0.9201 (7,182 boundaries); BDD locked test 0.9198, coverage 0.915.
- C16 (paint-ratio veto removed): calibration 0.953, macro recall 0.930; **locked test 0.946, NO-GO by 0.004**; with UNKNOWN as
  wrong 0.927 (C14: 0.842). C16b (τ 0.54, post-hoc) 0.952 — not counted.
- A73 route (human-reviewed, h3v2_protocol_v1): C16b 640/646 = 0.991 (CI95 0.983–0.997); hidden-hint subset 99/100.
  Daytime phone 0.994 (n 531), night dashcam 0.973 (n 110). Only 340/597 frames have an ego lane → whole-sequence coverage 0.54.
- Oversampling ablation: C16 0.929 ± 0.007 vs C16U 0.945 ± 0.003 macro recall (3 seeds); equal on A73 (McNemar p = 1.00).

## 6. Lane events on the A73 (crossing / lane change)

Protocol `lane_events_protocol_v1` locked at b208b0f (amendment 1 4cf22e3, before labelling). 11 A73 test sessions, 216 windows.

| Gate | Value | Floor | Result |
|---|---|---|---|
| G1 recall | 69/70 = 0.986 | 0.80 | PASS |
| G2 precision | 69/81 = 0.852 | 0.80 | PASS |
| G3 direction | 69/70 = 0.986 | 0.95 | PASS |
| G4 crossed marking | 68/69 = 0.986 | 0.85 | PASS |
| G5 phone↔PC parity (after fix 76a4993) | marking 0.991 / 0.992, events 1.00 / 1.00 | — | PASS |

Caveats: silver labels (Claude-reviewed), recall measured against the union of candidates (optimistic), G3 passed only after a label
re-review and a scorer fix (both documented in `ch5_assets/lane_events/summary.md`); user blind spot-check 19/19.

## 7. Ego corridor and A73 calibration

- Ego corridor (4fcbcd6, 2026-10-09): hold 2 s then virtual median pose; median error at 20 m 0.18 / 0.21 m; IMU-yaw propagation
  and detector crop rejected.
- A73 camera: yaw 4.1–4.3° before vs 2.4–3.2° after self-calibration; pitch = gravity pitch − 2.65°; height 1.5 m (user estimate).
- Incident 2026-10-13: `calibration_valid=false` made every lane relation UNKNOWN; fixed with corridor-based lead selection
  (vault `incidents/2026-10-13-a73-calibration-invalid-lane-relation-unknown.md`).

## 8. PC real-time feasibility

Lane + marking stage p95 53.35 ms on RTX 5060 Ti with the optimised path (reference 80.53 ms FAIL), gate 66 ms; whole pipeline on
RTX 4060 14–18 FPS (`Bao_cao…md` l.31).

## 9. Phone (Samsung A73): lane FPS study, 2026-11-03 → 11-04

### 9.1 Setup and gates

- Phone: Samsung Galaxy A73 5G (SM-A736B, Snapdragon 778G: 1×A78 2.4 GHz + 3×A78 2.2 GHz + 4×A55), on USB, **not charging**
  (`battery_status=3`), screen on, AdasProto app (`apps/android`, flavor `proto`).
- Detector (fixed, not part of this study): `yolo11n_e5_544x960_fp16` TFLite GPU delegate. Lane: CLRNet-R18 800×320 ONNX on
  ORT Android 1.20 (CPU / XNNPACK EP), decoder `ClrnetDecoder` (golden test `ClrnetDecoderTest`, unchanged).
- Static bench: 330 CULane **VAL** images (`culane_val330`), `push_bench.ps1 -Stage lane`; latency p50 over 330 calls.
- Stream bench: 10-min recorded A73 drive clip `a73_130656_10min.mp4` replayed at real time through the full app
  (`push_bench.ps1 -Stage stream`), cool-down before each run to thermal NONE and SKIN ≤ 36 °C; official run = attempt 1.
- Gates (pre-registered per protocol before numbers; amendments appended, never edited):

| Gate | Definition |
|---|---|
| G1 | phone/PC parity: `all_lanes_match_rate` ≥ 0.95 on 300 VAL images vs PC replica `replica_lane_clrnet800.json` |
| G2 | VAL F1 through the app decode path ≥ 0.795368 (PC fp32 − 0.01) |
| G3 | lane-event agreement with the PC on the clip (protocol v1) |
| L1 | lane results/s over minutes 4–10 ≥ 1.5 × reference |
| L2 | `fps_10min` ≥ 0.9 × reference and detector p50 ≤ 1.1 × reference (detector must not suffer) |
| L3 | no CRITICAL, battery < 45 °C, full 600 s, ≥ 1 inferred frame every minute |

"Lane results/s" = distinct lane inferences whose source frame falls in that minute (`lane_seq` in `metrics.csv`).

### 9.2 Protocol v1 — model variants and async lane (2026-11-03)

Source: `phone_lane_fps_protocol_v1.json`, `phone_lane_fps_v1.md`.

| Variant (static, 330 VAL) | infer p50 ms | G1 | G2 VAL F1 |
|---|---|---|---|
| clrnet800 fp32 (then default) | 423 | 1.000 PASS | 0.805368 PASS |
| clrnet800 int8 backbone+neck | 272 | 0.827 FAIL | 0.804093 PASS |
| clrnet640 fp32 | 346 | 0.997 PASS | 0.795347 FAIL (−2e-5) |
| clrnet640 int8 (new calibration) | 251 | 0.750 FAIL | 0.795476 PASS |
| clrnet640 split (backbone TFLite fp16 GPU + head ORT CPU) | 345 | 0.990 PASS | = 640 fp32 FAIL |

| Stream config (policy v1) | FPS first 2 min | FPS 10 min | det p50 ms | lane p50 ms | SEVERE s |
|---|---|---|---|---|---|
| sync 800 fp32 (baseline) | 3.92 | 1.61 | 66.9 | 479 | 350 |
| async 800 fp32 | 6.07 | 2.08 | 70.2 | 529 | 440 |
| async 800 int8 | 7.14 | 2.23 | 70.1 | 337 | 400 |
| async 800 int8, 2 threads | 9.02 | 2.42 | 68.3 | 400 | 440 |
| async 800 int8, XNNPACK 4 | 9.51 | 2.92 | 68.1 | 312 | 430 |
| async 640 int8 | 7.17 | 2.31 | 69.5 | 311 | 400 |
| async 640 split GPU | 6.99 | 2.25 | 70.6 | 421 | 410 |

Findings: async lane (lane on its own thread, detector never waits) gives the largest single gain; every faster variant either fails
G1/G2 or is erased by the thermal governor within ~2–3 min. Policy v1 **paused** inference at SEVERE, which is why 10-min FPS was low.
G3 could not be scored: at ~2.4 FPS the clip yields 2–3 events per run.

### 9.3 Protocol v2 — ThermalPolicy v2 (degrade instead of pause)

Source: `phone_thermal_policy_protocol_v2.json`, `phone_thermal_policy_v2.md`. v2: MODERATE 5 FPS lane/5, SEVERE 2.5 FPS lane/5
(v1 paused at SEVERE); CRITICAL, battery ≥ 45 °C and battery < 15 % still stop.

| Stream (clrnet800 fp32, default threads) | fps_10min | lane/s min 4–10 | span s | SKIN max °C |
|---|---|---|---|---|
| sync, policy v1 (old app) | 1.263 | 0.117 | 279 (app stopped) | 42.1 |
| async, policy v1 | 1.315 | 0.064 | 228 (app stopped) | 42.1 |
| sync, policy v2 | 2.565 | 0.445 | 599 | 43.9 |
| async, policy v2 | 2.930 | 0.472 | 599 | 44.3 |

Result: T1–T3 PASS → async + v2 became the default.

### 9.4 Protocol v3 — GridSample rewrite, split, XNNPACK threads

Source: `phone_lane_gs_protocol_v3.json` (with amendment), `phone_lane_gs_v3.md`.

- CLRNet's `GridSample` (ROI gather) falls back to slow CPU code; `scripts/phone/clrnet_gridsample_rewrite.py` rewrites it into
  Gather/arith ops (PC maxdiff 0.0). First phone load failed (`two nodes with same node name /GatherSliceToSplitFusion/`; 267 unnamed
  nodes) → fixed by naming nodes (`name_nodes`), recorded as amendment.
- Static p50: gs 433.6 ms (no gain), gs + XNNPACK 4 317 ms, split 800 425 ms (= backbone 96 + head 230 + copy 98),
  640 split gs 359 ms; split gs + XNNPACK 4 did not load.
- **XNNPACK EP, 4 threads**: static 282 ms vs 423 ms (−33 %), G1 1.000; in the stream lane p50 380 vs 506 ms, fps_10min 2.99,
  lane/s min 4–10 0.476 → became the default (`LANE_THREADS_DEFAULT = "xnnpack4"`).

### 9.5 Protocol v3 (policy) — SEVERE lane every 2nd frame

Source: `phone_thermal_policy_protocol_v3.json`, `phone_thermal_policy_v3.md/.json/.png`.
v3 = v2 but SEVERE lane/2. Lane/s min 4–10 **1.04 (×2.19)**, minutes 4–9 at 1.18–1.20/s, fps_10min 2.925, but SKIN reached 46.1 °C,
thermal **CRITICAL for 50 s** and the app hard-stopped at ~546 s → **L3 FAIL**, not applied.

### 9.6 Protocol v4 — every remaining reasoned method (2026-11-04)

Source: `phone_lane_thermal_protocol_v4.json` (pre-registered; reference = async v2 xnnpack4 run: 0.476 lane/s, 2.99 FPS,
det 69.12 ms). After v3 the limit is heat, so the methods target energy per lane call or the lane rate under SEVERE.

| # | Method | Rationale | Result |
|---|---|---|---|
| M1 | ORT intra-op spin off | spin-waiting threads burn CPU without throughput | **not tested** (bench path has no spin switch; streams kept spin on for comparability) |
| M2 | XNNPACK 2 / 3 threads | SD778G has 1+3 big cores; a 4th thread may land on a little core | slower: 440.5 / 340.9 ms vs 282.2 ms (4 thr); G1 1.000 |
| M3 | ORT NNAPI EP (fp32, fp16) | NPU/DSP may cost less energy than CPU | **3× slower**: 1265.7 / 1268.9 ms (ops fall back through NNAPI's CPU path); G1 1.000 |
| M4 | ThermalPolicy v4: SEVERE lane/2 while `getThermalHeadroom(10)` < 1.05, lane/5 when ≥ 1.10, keep between | closed loop instead of fixed lane/2 | **PASS L1–L3**, 1.162 lane/s |
| M5 | v5: SEVERE 2.5 FPS lane/3 | midpoint between v2 (/5) and v3 (/2) | PASS, 0.800 lane/s |
| M6 | v6: SEVERE 2.0 FPS lane/2 | move energy from detector to lane | PASS, 0.955 lane/s, coolest run |

No static config beat XNNPACK 4, so all v4–v6 streams used `xnnpack4` (pre-registered rule).

![static latency](lane_full_report/static_latency.png)

Stream results (one 600-s run each, `lane_full_report/streams.json`):

| Policy (async, xnnpack4) | fps_10min | det p50 ms | lane p50 ms | lane/s min 4–10 | × ref | CRITICAL | SKIN max °C | battery max °C | span s |
|---|---|---|---|---|---|---|---|---|---|
| v2 (reference) | 2.990 | 69.12 | 380 | 0.476 | 1.00 | 0 s | 44.6 | 40.5 | 599 |
| v3 SEVERE lane/2 | 2.925 | 69.47 | 372 | 1.040 | 2.19 | **50 s** | 46.1 | 40.5 | **546** |
| **v4 headroom** | **3.308** | 69.75 | 374 | **1.162** | **2.44** | 0 s | 44.7 | 38.9 | 599 |
| v5 SEVERE lane/3 | 3.233 | 69.21 | 374 | 0.800 | 1.68 | 0 s | 43.6 | 39.0 | 600 |
| v6 SEVERE 2 FPS lane/2 | 2.970 | 69.50 | 374 | 0.955 | 2.01 | 0 s | 43.3 | 38.4 | 600 |

Gate check (L1 ≥ 0.714; L2 fps ≥ 2.691 and det ≤ 76.03 ms; L3 as defined):

| Policy | L1 | L2 | L3 | Verdict |
|---|---|---|---|---|
| v3 | PASS | PASS | FAIL (CRITICAL, 546 s) | rejected |
| v4 | PASS | PASS | PASS (min 2.38 FPS in any minute) | **PASS, highest lane/s → default** |
| v5 | PASS | PASS | PASS (min 2.38 FPS) | PASS |
| v6 | PASS | PASS | PASS (min 1.92 FPS) | PASS |

Lane results/s per minute:

| Policy | m1 | m2 | m3 | m4 | m5 | m6 | m7 | m8 | m9 | m10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 sync (old app) | 1.18 | 0.57 | 0.50 | 0.50 | 0.32 | 0 | 0 | 0 | 0 | 0 |
| v2 xnnpack4 | 1.75 | 0.88 | 0.63 | 0.47 | 0.48 | 0.48 | 0.48 | 0.47 | 0.48 | 0.47 |
| v3 | 1.85 | 0.90 | 0.90 | 1.20 | 1.18 | 1.20 | 1.20 | 1.18 | 1.20 | 0.12 |
| v4 | 1.95 | 0.90 | 0.90 | 0.98 | 1.20 | 1.20 | 1.18 | 1.20 | 1.18 | 1.18 |
| v5 | 1.93 | 0.90 | 0.90 | 0.83 | 0.80 | 0.78 | 0.80 | 0.80 | 0.78 | 0.80 |
| v6 | 1.88 | 0.93 | 0.90 | 0.93 | 0.95 | 0.97 | 0.97 | 0.97 | 0.95 | 0.95 |

![lane results per minute](lane_full_report/lane_rps_per_minute.png)
![SKIN per minute](lane_full_report/skin_per_minute.png)

### 9.7 Reading the v4 result honestly

- The pipeline FPS of v4/v5 (3.3) is higher than the v2 reference (2.99) mostly because these runs reached SEVERE later
  (v4 410 s vs v2 480 s of SEVERE); the detector itself is unchanged (det p50 69–70 ms in every run).
- **The v4 closed loop never released.** Logged headroom on the A73 ranged 0.783–1.09 and never reached `HEADROOM_HI = 1.10`, so once
  headroom fell below 1.05 under SEVERE, v4 stayed at lane/2 (thermal rows: lane/2 189, lane/3 31, lane/5 79 of 299). In this run v4
  behaved like v3, which went CRITICAL in its own run. The v3/v4 difference (SKIN 46.1 vs 44.7 °C) is therefore most likely run-to-run
  thermal variation (start state, ambient), not the policy. Also, the A73 reports headroom < 1.0 while already in SEVERE, so the
  thresholds should be re-chosen from the logged data (e.g. HI ≈ 0.95, LO ≈ 0.90) before claiming a working closed loop.
- Per the pre-registered decision rule (user pre-approved), v4 is now the default. Safety net unchanged: CRITICAL, battery ≥ 45 °C and
  battery < 15 % still stop inference. **v6 is the most thermally stable passing policy** (SKIN 43.3 °C, flattest curve, 0.955 lane/s)
  and is the fallback if repeat runs of v4 hit CRITICAL.
- Evidence level: one run per policy. Needed before a final claim: ≥ 3 repeat runs of v4 and v6, runs longer than 10 min, controlled ambient.

### 9.8 Methods not run and why

| Method | Why not |
|---|---|
| int8 / 640 input | already FAIL G1 or G2 (§9.2) |
| further split / GridSample variants | no gain on phone (§9.4) |
| motion- or ROI-gated lane skipping | changes model behaviour; needs its own accuracy protocol |
| QNN (Hexagon) EP for CLRNet | not in the app's `onnxruntime-android` package; would need a custom ORT build. TFLite GPU split already tested (§9.2) |
| spin off (M1) | no bench switch; listed as next step |

## 10. Current app defaults (branch `app/exp-lane-phone-fps`)

| Setting | Default | Where | Evidence |
|---|---|---|---|
| Lane model | CLRNet-R18 800×320 fp32 ONNX | `LaneVariants.kt` | G1 1.000, G2 0.805368 (§9.2) |
| Lane threading | ORT XNNPACK EP, 4 threads (`LANE_THREADS_DEFAULT = "xnnpack4"`) | `LaneVariants.kt`, `ProtoOrt.openLane` | static 282 ms, G1 1.000 (§9.4, §9.6) |
| Lane scheduling | async (own thread, latest frame) | `ProtoActivity.kt` (`lane_mode` default `async`) | §9.2–§9.3 |
| Thermal policy | **v4** (`ThermalPolicy.APP_DEFAULT_VERSION = 4`): NONE 8 FPS lane/3, LIGHT 6 FPS lane/3, MODERATE 5 FPS lane/5, SEVERE 2.5 FPS lane/2 or /5 by headroom, CRITICAL / battery ≥ 45 °C / < 15 % stop | `ThermalPolicy.kt`, `ProtoActivity.kt` | §9.6 |
| Older policies (headless extra `thermal_policy`) | `app_v1`, `app_v2`, `app_v3`, `app_v5`, `app_v6`, `uncapped` | `ProtoActivity.kt`, `push_bench.ps1` | for repeat runs |
| Thermal log | `thermal.csv`: status, battery °C/%, FPS cap, headroom, lane_every_nth | `RunLogger.kt` | — |

Verification of the default change: `gradlew :app:assembleProtoDebug :app:testProtoDebugUnitTest` exit 0, all unit test suites
0 failures (incl. `ThermalPolicyTest` 4/4, `ClrnetDecoderTest` 2/2 golden); APK installed on the A73. Dataset images removed from
the phone after the study (`push_bench.ps1 -Stage cleanup`).

## 11. Limitations and open gaps

- Simulator results (CARLA) are diagnostics, not real-vehicle safety evidence.
- A73 lane-event labels are silver; A73 marking labels are human-reviewed but one route, one annotator, no inter-annotator kappa.
- C16 misses the BDD gate by 0.004; H3 v2 needs fresh human labels; H4 not verifiable on Town06.
- CARLA event-level crossing fails on Town13/13x (near-line false alarms).
- Phone: lane rate is thermally bound on the A73; one 10-min run per configuration, ambient temperature not controlled; G3
  (event agreement) is not measurable at ~2.4 FPS with 2–3 events per clip. v4's headroom loop never released on the A73
  (thresholds above the logged range, §9.7); v4 vs v3 safety difference not yet shown to be repeatable.
- Different metric definitions (coverage-conditioned vs UNKNOWN-as-wrong) must not be compared directly.

## 12. Report and data index

- Task 2 lane report (VN): `docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md`; references `REFERENCES_LANE.md`.
- Lane events: `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/summary.md`.
- RV2 / RV3: `R/docs/reports/2026-10-02-lane-rv2-object-rv2-status.md`, `P/docs/lane/rv2_results.md`, `P/docs/lane/rv3_status.md`.
- E5 phone: `P/docs/reports/e5/E5_report.md`, `phone_bench_v1.json`, `phone_fps_v1.json`.
- Phone lane FPS: `docs/reports/lane/phone_lane_fps_protocol_v1.json` + `phone_lane_fps_v1.md`;
  `phone_thermal_policy_protocol_v2.json` + `phone_thermal_policy_v2.md`; `phone_lane_gs_protocol_v3.json` + `phone_lane_gs_v3.md`;
  `phone_thermal_policy_protocol_v3.json` + `phone_thermal_policy_v3.md`; `phone_lane_thermal_protocol_v4.json`;
  data + charts `docs/reports/lane/lane_full_report/` (made by `scripts/phone/lane_full_report_charts.py`).
- Raw phone logs (not in git, local): `D:\FA26AI71_lane_phone\runs*`.
- Vault notes: `experiments/2026-09-30-culane-six-baseline-validation-screen.md`, `experiments/2026-10-15-a73-lane-events.md`,
  `2026-11-04-a73-lane-fps-thermal-bound.md`, decisions/incidents listed in §2–§7.
