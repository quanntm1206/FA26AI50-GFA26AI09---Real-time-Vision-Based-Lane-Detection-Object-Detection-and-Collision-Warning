# Lane stability and box flicker: methods log (app_fps_protocol_v1 amendment 4)

Why: on the A73 clips the user sees (1) jagged lanes (ego and adjacent), (2) lanes lagging behind the boxes, (3) boxes jumping or
flickering (2026-11-19). Baseline F15 = F13 + detector D-d. Protocol and gates: `docs/reports/app/app_fps_protocol_v1.json`
`amendment_4` (registered b2605b8 before any result). This log records every method tried, where it comes from, and its result,
including negative results.

## Causes found in the code (release 2026-11-19)

| Symptom | Cause | Where |
|---|---|---|
| jagged | every row whose exist logit wins is kept (argmax +-1 cell, ~16.6 px per cell at 1640), no row continuity; HUD draws the point polyline | `marking/UfldV2Decoder.kt`, `ProtoOverlayView.kt` |
| jagged / flips | a fresh RANSAC + quadratic fit per result, no memory of the previous curve | `marking/LaneCleaner.kt` |
| jumps | greedy match (mean dx <= 70 px), one EMA step only for matched lanes; new or > 70 px lanes pass raw; length shrinks at once; held lane can coexist with its replacement | `marking/LaneSmoother.kt` |
| lag | a lane result only every N = 2..8 frames (speed spacing); HUD interpolates but lead / ego use the raw last result | `LaneSchedule.kt`, `AdasPipeline.kt` |
| box flicker | HUD draws raw detector boxes each frame; only the lead has a hold | `ProtoOverlayView.kt`, `LeadHold.kt` |

## Sources (Crossref provenance check `pass`, 2026-11-19; OpenAlex skipped, no key)

| Ref | Used for | Venue |
|---|---|---|
| J. C. McCall, M. M. Trivedi, "Video-Based Lane Estimation and Tracking for Driver Assistance: Survey, System, and Evaluation", IEEE T-ITS 7(1):20-37, 2006, doi:10.1109/tits.2006.869595 | tracking a parametric lane model over time with a Kalman filter instead of re-detecting each frame (L2) | IEEE T-ITS journal (rank to be checked in SJR before citing a quartile) |
| Z. Qin, P. Zhang, X. Li, "Ultra Fast Deep Lane Detection With Hybrid Anchor Driven Ordinal Classification", IEEE TPAMI, doi:10.1109/TPAMI.2022.3182097 | row-anchor output of the student: per-row cells are quantised, so a smooth curve model is the natural output (L1) | IEEE TPAMI journal |
| G. Casiez, N. Roussel, D. Vogel, "1 Euro filter: a simple speed-based low-pass filter for noisy input in interactive systems", CHI 2012, pp. 2527-2530, doi:10.1145/2207676.2208639 | display smoothing with speed-adaptive cutoff: low jitter when still, low lag when moving (B1, HUD-only lane smoothing) | ACM CHI (CORE rank to be checked) |
| A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking", ICIP 2016, doi:10.1109/ICIP.2016.7533003 | Kalman-predicted boxes between detections, keep tracks through short misses (B1) | IEEE ICIP |

Claims taken from these papers are limited to the method idea; numbers from their benchmarks are not reused here.

## Variants and results (offline: PC replay of F15_r1, minutes 5-20; phone: E:/adastest_data/runs/amend4_20261119/P, 2026-11-19)

Offline data: `D:/FA26AI71_d4/out/lane_a4/` (sim_*, sim4b_*, lead_S1*_F15_r*.json, phone_*). Mirror check: v2 mirror reproduces the
phone F15_r1 lanes within 10 % (compare_phone.json pass). G3 = ego agreement vs CLRNet-R18 (score_g3_frame.py, same ref cache).

| Variant | Change (file) | Source | J1 | J2 mean | J3 p90 px | G3 | Other | Gate | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| v2 mirror | none | - | 0.085 | 0.081 | 2.04 | 0.848 | O_over 0.061, far_len 237 | - | baseline |
| L1 curve-first | marking/LaneCurve.kt | Qin et al. TPAMI | 0.085 | 0.081 | ~2.0 | - | - | J1/J2 -30 % | FAIL, no effect (J1 is blind to the visible defect) |
| L2 smoother v3 (Kalman on quadratic) | marking/LaneSmootherV3.kt | McCall & Trivedi 2006 | - | 0.187 | 3.0 | - | - | J1/J2 -30 % | FAIL, negative (+131 % J2) |
| L3 one lane source + N <= 4 | LaneSchedule.kt, AdasPipeline.kt | engineering | 0.085 | ~0.081 | - | - | gap_over_cap 1574 | J1/J2 -30 % | FAIL offline (effect only measurable on phone) |
| C1 row-continuity filter | marking/LaneRowFilter.kt | engineering (row-anchor quantisation, Qin et al.) | 0.085 | 0.112 | 2.0 | 0.748 | far_len 221 | G3 >= v2-0.03, far_len, J2 +10 % max | FAIL (J2 +38 %, shorter, G3 -0.10) |
| O1 occlusion-aware lanes | marking/LaneOcclusion.kt | engineering | 0.085 | 0.079 | 2.2 | 0.733 | O_over 0.0011 (-98 %) | G3 >= v2-0.03, O_over -50 % | FAIL on G3 (-0.115). Note: CLRNet draws lanes through vehicles, so G3 penalises the truncation by design |
| C1+O1 | both | - | 0.085 | 0.111 | 2.1 | 0.658 | O_over 0.0012 | as C1 and O1 | FAIL |
| B1 HUD box smoothing (1 Euro + 3-frame hold) | proto/BoxSmoother.kt | Casiez et al. CHI 2012; Bewley et al. ICIP 2016 | - | - | - | - | breaks 181 -> 116 /min, jitter p90 8.4 -> 5.1 px | jitter -30 %, breaks / B2 not worse | PASS -> app default (display only) |
| S1 lead debounce (5 frames, lost 3, bypass ttc < 2.0 s) | proto/LeadDebounce.kt | engineering (hysteresis) | - | - | - | - | B2 27.0 -> 9.7 /min (-64 %), p95 warn_delay 239 ms on F15_r1 | B2 -50 %, p95 <= 200 ms, none lost | FAIL offline (one warning delayed 266 ms) |
| S1b = S1 with bypass ttc < 2.7 s (amendment 4d, registered after S1) | same, lead_debounce=on27 | - | - | - | - | - | B2 -64 % on r1/r2/r3, delays 0 ms | as S1 | PASS offline, see phone |

Scorer deviation (amendment 4d): events.csv of F15 runs has no warning rows, so warnings = rising edges of the lead row level >= 1 in
tracks.csv (`lead_debounce_replay.py --warn-source tracks`).

### Phone F16 = F15 + box_smooth=on + lead_debounce=on27 vs F15 control (3 rounds, battery, round 2 reversed)

| Run | FPS 5-20 (= warn_rate) | det_rate | L3 | B2 lead switches/min | warning onsets (min 5-20) | warning tracks |
|---|---|---|---|---|---|---|
| F15_r1 | 11.71 | 6.64 | pass | 26.9 | 4 | 4 |
| F15_r2 | 10.26 | 6.60 | pass | 25.2 | 5 | |
| F15_r3 | 12.23 | 6.87 | pass | 26.2 | 2 | |
| F16_r1 | 11.52 | 6.78 | pass | 10.1 | 37 | 34 |
| F16_r2 | 10.42 | 6.94 | pass | 11.3 | 34 | |
| F16_r3 | 12.22 | 7.08 | pass | 12.1 | 44 | |

Registered phone gates: T10 warn_rate >= 10 (F16 mean 11.39 PASS), L3 3/3 PASS, det_rate >= 5 PASS, B2(F16) 11.2 <= 0.5 x 26.1 PASS,
warning onsets F16 >= 0.95 x F15 PASS (formally). F15 today: warn_rate 11.40 vs 14.00 on 2026-11-19 morning (other APK build, different
thermal start); compare only within this campaign.

**Finding not covered by the gate (negative, blocks the default):** F16 warns about 10x more often and on 34 tracks instead of 4. Cause:
with lead_debounce on, the debounced lead uses a per-track range history (AdasPipeline trackRangeHist); a new far track gets a TTC from a
short history, e.g. track 1352 in F16_r1 at range 85-108 m with ttc 1.75-2.5 s (frames 11822-11830), which also triggers the 2.7 s
bypass. These are false warnings. Decision: S1 / S1b stay behind the flag (default off). Next step (not done): gate the per-track TTC
(minimum history and range limit) as a new registered amendment, then repeat the phone run.

Lane jaggedness (user symptom 1) is not fixed by any candidate under the registered gates; the app keeps lane_smooth v2.
## Amendment 5 / 5b offline results (2026-11-19; data D:/FA26AI71_d4/out/amend5; F15 runs of runs/amend4_20261119/P and runs/P/F15_r1)

| Item | Change | Offline result | Gate | Verdict |
|---|---|---|---|---|
| S1c TTC gate + lead debounce on27 | TtcGate.kt (>= 1.0 s range history, <= 60 m), rangeHist cleared on lead change (K25) | VN minutes 5-15, F15_r1/r2/r3: warning onsets on tracks > 60 m 0 / 0 / 0 (S1b ungated: 11 / 16 / 12); onsets 9 / 9 / 4; lead switches 24.6 -> 9.8, 24.3 -> 9.0, 23.8 -> 9.8 /min; p95 warn_delay 0 ms, none lost | FW, B2 -50 %, warn_delay | PASS offline -> F18 |
| EV warning events | WarningEvents.kt: events.csv kind warning / warning_end / cutin | rows written from the next phone run | - | done |
| CI v1 cut-in (K26) | CutInDetector.kt: TLC <= 1 s, range <= 30 m or ttc <= 3 s | 4 / 7 / 6 events per ~10 min; all 4 F15_r1 events labelled false from the frames (queue, stop at a red light, vehicle already in the ego lane) | false <= 1 / 10 min | FAIL |
| CI v2 (amendment 5b) | gated per-track TTC <= 3 s, lateral speed >= 0.4 m/s, d history >= 0.5 m | 3 / 2 / 0 events; all 5 labelled false (oncoming car beyond the median with a tracker id jump, stop at a red light x3, truck alongside) | false <= 1 / 10 min | FAIL -> cutin stays off; no labelled true cut-in in the VN window, recall not validated |
| SD decoder window 2 / 3 | UfldV2Decoder window (the decoder already used argmax +- 1 softmax mean) | G4 at lane results 12.87 -> 12.83 / 12.92 px; HUD G4 18.21 -> 18.26 / 18.35 px; G3 0.848 -> 0.847 | G4 <= 0.8 x | FAIL (no effect) |
| HS HUD lane 1 Euro | LaneHudSmoother.kt (Casiez et al. CHI 2012) | HUD G4 18.21 -> 19.57 px, J3 p90 2.04 -> 3.38 px | G4 <= 0.8 x | FAIL (worse) |

Finding: G4 of the lanes at the lane-result time is 12.9 px but 18.2 px on the HUD frames (HUD lane age p50 134 ms, p95 267 ms): a large part
of the visible lane error is the lane result rate, not the decoder. Hence F18 caps the lane spacing (lane_every_max 3, item LP), measured on the phone.
Clip runs have no ego speed (metrics.csv speed_mps = 0 for all frames), so lane_every=speed runs at its widest spacing on the clip.

### Phone F18 (amendment 5) warning check, interim (runs/amend5_20261119/P, F18 = queue label F16; 5 of 6 runs done 2026-11-19 22:00)
events.csv now logs warning onsets (EV). Minutes 5-15 of the clip: F17 control (label F15) 1 / 2 / 2 onsets, all at the red-light stop
(t ~ 560 s, range 4.5-9 m: real close vehicles, ego stopping). F18 7 (r1) / 8 (r2). Claude labelled the F18_r1 onsets from the frames:
- t 318.8 / 320.5 / 324.7 s (range 57.9-59.3 m, ttc 1.3-2.3 s) and t 933.8 / 939.6 / 1027.2 s (range 59-60 m): oncoming vehicles on the
  other carriageway beyond the median near the vanishing point, picked as lead after the debounce bypass; the closing speed is real
  (oncoming), the target is not in the ego lane -> FALSE;
- t 426.7 s tanker 10 m ahead, closing -> plausible real; t 493.6 s small car ahead between two vehicles -> doubtful; t 560.5 s red-light stop -> real.
Verdict (amendment 5 gate FW <= F17): F18 FAIL on false warnings -> not the default. The offline FW metric only counted range > 60 m, and these
are 52-60 m. Next fix to register: S1c range limit 40 m and reject a TTC whose closing speed exceeds a physical bound (oncoming traffic), and
apply the corridor check before the debounce bypass.

### Phone F17 vs F18 final table (runs/amend5_20261119/P; F17 control = queue label F15, F18 = label F16; 3 rounds, battery 65 -> 15 %)

| Run | FPS 5-20 | det_rate | L3 | B2 lead switches/min | warning onsets (all) | onsets on targets > 40 m |
|---|---|---|---|---|---|---|
| F17_r1 | 8.83 | 5.75 | pass | 25.7 | 5 | 0 |
| F17_r2 | 7.12 | 4.75 | pass | 21.7 | 3 | 0 |
| F17_r3 | 7.77 | 5.09 | pass | 19.6 | 4 | 0 |
| F18_r1 | 9.79 | 6.61 | pass | 10.7 | 12 | 6 |
| F18_r2 | 11.26 | 6.71 | pass | 11.8 | 16 | 10 |
| F18_r3 | 12.62 | - | FAIL (stopped at 1140 s, battery 15 %) | 13.1 | 10 | 7 |

Verdict (amendment 5 gates): B2 PASS (about -50 %), FW FAIL (F18 warns on oncoming / far targets, see labels above), so F18 is NOT the
default; app default stays F17. Deviations: F17 FPS this evening (7.1-8.8) is far below the morning F15 campaign (10.3-12.2, same clip and
config; battery 38-39 C vs 36-37 C for F18): a thermal / battery-state confound, so the FPS difference is not attributed to F18. F18B (tier B)
and the KITTI phone replay were not run (battery 15 %, user will charge the phone).

### S1d (amendment 5c, K29) offline on the F17 control runs (runs/amend5_20261119/P label F15, warnings from the lead row level)
| Run | S1c onsets / > 40 m | S1d onsets / > 40 m | B2 reduction S1d | p95 warn_delay S1d | lost |
|---|---|---|---|---|---|
| r1 | 11 / - | 4 / 0 | 68 % | 397 ms (max 467) | 0 |
| r2 | 13 / - | 4 / 0 | 66 % | 0 ms | 0 |
| r3 | 11 / - | 4 / 0 | 63 % | 0 ms | 0 |
F17 phone onsets were 5 / 3 / 4. S1d removes the far / oncoming warnings and keeps the onset count at the F17 level, but r1 has one warning
delayed 467 ms by the debounce (gate p95 <= 200 ms) -> S1d FAIL offline; no F19 phone run (rule: phone only after the offline gate).
Next candidate (not registered yet): bypass the debounce whenever the candidate track is at warning level, not only by ttc.

### RT1 lane student retrain, grid 200 (phone_lane_ufld_student_protocol_v1 amendment RT1, lane branch 490bc29)
VAL full / curve F1 (official evaluator, test never read): ep05 0.7444 / 0.588, ep10 0.7660 / 0.601, ep15 0.7623 / 0.597, ep20 0.7580 / 0.594;
selected ep10 (VAL gate >= 0.755: PASS). Clip replay (F15_r1 lane result frames, PC ONNX fp32, same app decode / smoother v2), shipped
student (stage2_l0.25 seed 43 ep20, grid 100) vs RT1 ep10:
| | G3 agree | G4 mean / p50 / p90 px | HUD G4 mean px |
|---|---|---|---|
| shipped fp32 | 0.850 | 13.01 / 5.47 / 13.79 | 18.35 |
| RT1 ep10 fp32 | 0.790 | 17.64 / 5.21 / 14.47 | 22.84 |
Gate (G3 >= shipped - 0.03, G4 <= 0.8 x shipped): FAIL (G3 -0.060, G4 mean +36 %). The finer grid lowers the median error a little but
adds outliers on the A73 clip (domain shift from CULane); RT1 is not adopted, no HTP export. Source of the row-anchor formulation: Qin et al.,
TPAMI, doi:10.1109/TPAMI.2022.3182097. Checkpoints stay on D:/FA26AI71_lane_student/rt1_g200_l0.25_seed17 (not deleted).

## Amendment 6 / 6b / 6c (2026-11-20; data D:/FA26AI71_d4/out/amend6)

### VP horizon + lane plausibility (K30) / virtual lane (K31) / setup screen (K31)
Sources: Lee et al., VPGNet, ICCV 2017, doi:10.1109/ICCV.2017.215 (lanes converge to the vanishing point); Stein, Mano, Shashua, IEEE IV 2003,
doi:10.1109/IVS.2003.1212895 (flat-road geometry from the horizon row and camera height). Both Crossref provenance pass.
- Implementation bug found in tuning: K30 applies the filter to the decoded lanes BEFORE LaneCleaner, i.e. in CULane crop coordinates
  (1640x590), while the VP and the virtual lane are in image coordinates; the VP estimate landed at y 564 and the filter dropped most ego
  lanes (G3 0.914 -> 0.04-0.25 on minutes 0-5 for every threshold). A Python variant applying the filter AFTER the cleaner (image
  coordinates, `D:/FA26AI71_d4/out/amend6/vpc_replay.py`) fixes it; VP estimate (1040, 568) on 1920x1080.
- Design window (minutes 0-5) chose tolVP 60 px (tolJ has no effect after the cleaner).
- Scoring window (minutes 5-15), F15_r1 lane results / HUD frames:

| | G3 | G4 px | NL | JA p90 px | JA adjacent p90 px | OV | HUD G4 px | HUD NL | HUD JA p90 |
|---|---|---|---|---|---|---|---|---|---|
| F17 (v2) | 0.874 | 11.4 | 0.036 | 3.03 | 5.84 | 0.059 | 17.1 | 0.036 | 4.72 |
| VP after cleaner | 0.750 | 11.6 | 0.017 | 1.58 | 1.85 | 0.020 | 16.2 | 0.016 | 2.41 |

  Gates: NL 0.47 x PASS, JA 0.52 x PASS, G3 -0.124 FAIL (>= -0.03), OV 0.34 x FAIL (<= 0.2 x) -> VP / VL FAIL, no F20 phone run,
  flags stay off. The filter removes the jagged adjacent lanes and halves "drawn where the PC draws nothing", but in the urban minutes
  (queues, intersections) it also drops real ego lanes. A/B video for the user: `E:\week_runs\demo_ab\ab_vn_vp_a6.mp4` (F17 | VP | CLRNet).
- The setup screen (CalibrationActivity, K31) is built and unit-tested; live test left for the user.

### TTC (amendments 6b / 6c), found while diagnosing "KITTI 0007: the old app warns, the new app does not"
- Same lead car and same ranges in both runs (16.8 -> 7.6 m in 1.4 s, true TTC about 1.2 s); old run ttc 1.37 s, F17 5.8 s.
  `TtcEstimator.ttc` takes history.firstOrNull { t <= now - 0.5 s } = the OLDEST of up to 120 detector samples, so the closing speed is
  averaged over the whole lead history (documented as a 0.5 s window). Mirror of the phone (`all`) reproduces the phone metrics exactly.
- 6b T1 (newest sample >= 0.5 s old), KITTI dev offline: TTC MAE 12.74 -> 2.56 s, FCW recall 0.07 -> 0.49, F1 0.08 -> 0.26, but false
  warnings 2.2 -> 13.9 /min (gate <= 1.5 x) -> FAIL.
- 6c: the existing estimators (old group B runs, same KITTI dev): ttc=app MAE 30.7 s F1 0.12; ls5 0.91 s F1 0.52 FW 8.0/min; ekf_h 0.43 s
  F1 0.57 FW 2.9/min. app_test_v1 had recommended V2-M + EKF-h as the app default but the interactive RunConfig was never changed.
  Phone KITTI dev with the current APK (D-d), range v2m + ttc ekf_h: AbsRel 0.097 (F17 0.113), TTC MAE 0.44 s, FCW P 0.51 R 0.72 F1 0.60,
  FW 2.43 /min, missed first warnings 2 / 8 -> KITTI gate PASS. VN phone campaign F22 vs F17 running (runs/amend6c_20261120).
- 6c VN phone (runs/amend6c_20261120, F15 = F17 control, F16 = F22, 3 rounds, battery): warn_rate F17 12.25 / 12.29 / 12.26, F22 11.97 /
  12.20 / 12.39 FPS, L3 pass in all 6 runs, battery temp max 36.5 C. Warning onsets minutes 5-15 (labels
  `D:/FA26AI71_d4/out/amend6/labels_a6c_vn.json`): F22 r1 8 onsets / 4 false, r2 11 / 6 false, r3 7 / 4 false (oncoming trucks beyond the
  median at 318-325 s and 798 s, far cars 50-97 m at 405, 686, 704, 722 s) -> F22 FAIL the VN gate (<= 2 false / 10 min). The PC reference
  (D1 teacher + ByteTrack + EKF-h + geometric corridor, `pc_ttc_kitti.py --video`) warns on the same oncoming trucks at 318-329 s.
- 6d F23 = F22 + ttc_gate on40 on the depth-stage TTC (TtcGate.stageGate, 83b6086). Offline gate on the 3 F22 phone runs: 4-5 onsets
  per run, 1 false (325 s: oncoming truck beyond the median at 37-39 m, closing 24.2 m/s, just under the 25 m/s bound) + 1 doubtful
  (492 s, truck in the right lane at 14 m), every real onset kept (426, 560, 561 s); KITTI dev (phone F22 tracks gated) F1 0.64,
  FW 1.55 /min, MAE 0.44 s -> offline gate PASS.
- 6d phone F23 vs F17 x 2 (runs/amend6d_20261120): warn_rate F17 12.49 / 11.61, F23 12.17 / 11.74, L3 pass. BUG: the APK of 83b6086 gated
  the lead TTC but events.csv / the lead tracks.csv row still took the ungated depth-stage level, so the on-device events are F22's
  (r1 23 warning rows over 20 min, 60-122 m among them). Fixed in 448a51a (WarningEvents.leadLevel / TracksCsv.row stageGated + tests).
  The same gate replayed on these phone tracks: r1 325 F, 427 R, 492 D, 560 R, 561 R, 874.6 D (slow car on the right shoulder at 35 m);
  r2 325 F, 427 R, 561 R -> 1 false per run. An on-device run with 448a51a is still missing (battery 20 % at 06:25), so the amendment_6d
  default_rule is NOT applied; decision left to the user. KITTI group B cannot pass ttc_gate (no extras) -> no on-device F23 KITTI run.
- Videos: `E:\week_runs\demo_ab\ab_kitti_0007_f23.mp4` (old | F17 | F23), `ab_vn_f23.mp4` (F17 | F22 | F23 on the same 6d run).
- 6d2 phone F23 (APK 448a51a, events gated) vs F17 x 2 (runs/amend6d2_20261120, battery 100 -> 75 %, order F15 F16 F16 F15):
  every run reached thermal MODERATE within about 4 min (fps_cap 12 -> 5; battery temp max 38.2-39.3 C, 6c/6d max 36.5 C), so FPS is far
  below the 6c/6d campaigns. warn_rate F17 8.78 / 9.33, F23 9.09 / 6.98; L3 pass in all 4 runs. Onsets minutes 5-15 (labels per object):
  F23 r1 874.6 s (car parked on the right shoulder beyond the solid edge line, 35.7 m) FALSE; r2 325.2 s (oncoming truck, 38.4 m) FALSE
  -> 1 false per run (<= 2 PASS), but warn_rate r2 6.98 < F17 mean 9.06 - 1.0 -> amendment_6d phone gate FAIL. Default NOT changed.
- 6d2 finding: F23 misses the real 560-561 s lead (F17 warns at 560.3 in both runs). Lead range 12 -> 6 m, true TTC near the 2.7 s WARN_S
  bound; min lead ekf_h TTC 559-562.5 s vs FPS 550-562 s: 6c r1-r3 2.54 / 2.39 / 2.38 at 11.2-11.9 fps, 6d r1-r2 2.37 / 2.63 at 11.2-11.4
  fps (warned), 6d2 r1-r2 2.77 / 2.74 at 9.7 / 5.7 fps (no warning). The ekf_h TTC on a borderline event depends on the thermal FPS
  (association over 7 runs, not a controlled test).
- amendment 7 replay on 6d2 F16 (D:/FA26AI71_d4/out/amend7/vn_a6d2.json): r1 base parity 0.988 < 0.99 -> replay invalid by the
  registered rule; r2 parity 0.991: P1 removes the 325 s oncoming onset, no other onset, B2 0.995 x; H1 no change; P1b also removes it.
  Over the valid registered runs (6c r1-r3, 6d2 r2) P1 passes the amendment 7 VN, KITTI (F1 0.64, no lanes) and B2 gates; P1b fails
  amendment 7b (6d r1 keeps the 325 s truck). The amendment 7 phone run (P1 vs F23) was not started: F23 itself failed 6d2 and the
  queue has no F23 control arm (needs an -F15Extras option).

### Amendment 8 B (lane_hud_smooth=fit, LD) offline, run P/F15_r1 (F17), replay lane_replay.py simulate --variant LD (2026-11-20)
- Design (minutes 0-5): TAU {0,100,200} ms x TOLR {6,10,none} px. Deviation found and fixed before scoring: the first tune read J3 from
  metrics.json whose default window is minutes 5-20; J3 was recomputed with --j3-from-min 0 --j3-to-min 5 (tune_j3_0_5) and the
  selection used it. Minutes 0-5 HUD: v2 G3 0.903 G4 13.54 J3 1.937 JA90 5.14; LD_0_10 G3 0.819 G4 14.26 J3 1.965 JA90 1.31 (selected:
  best J3 with G4 <= 1.10 x; LD_100_10 tie on J3, larger G4); LD_0_none G3 0.901 G4 14.94 (> 1.10 x) J3 2.065 JA90 1.33; TOLR 6 drops
  too many lanes (G3 0.53).
- Scoring minutes 5-15 (CLRNet-R18 reference, HUD frames): v2 G3 0.868 G4 17.11 NL 0.035 JA90 4.72 J3(5-20) 2.04;
  LD_0_10 G3 0.763 G4 19.27 NL 0.022 JA90 1.19 J3 2.07 -> gate J3 FAIL (<= 1.63), G4 FAIL (<= 18.82), G3 FAIL (>= 0.818), NL PASS.
  Decision lanes identical to v2 (offline_run.json items equal). B FAILS amendment 8; no Kotlin port, display stays v2.
- Observed: the fit removes the jaggedness (JA p90 4.7 -> 1.2 px) but does not reduce the frame-to-frame jitter near the car (J3), and
  TOLR drops real ego lanes (G3 -0.10). Video for the owner: E:\week_runs\demo_a8\ab_b_fit.mp4 (v2 | fit no drop | fit TOLR10).
- Amendment 8 A (lane_every_max 5) campaign stopped before any result; folded into amendment 9 as S6.

## Amendment 9: tần số Object / Lane / Depth-TTC (sàng lọc, 2026-11-20)
- Mỗi tổ hợp 1 run 10 phút trên A73, chạy bằng pin, nghỉ nguội theo queue. Chấm trên 316-600 s.
- Stack chung: range v2m, ttc ekf_h, ttc_gate on40.
- So với PC D1 + ByteTrack + EKF-h (`pc_vn/pcD1ekfh_vn`).
- Script: `D:/FA26AI71_d4/out/amend9/score_sweep.ps1` (`pc_match_score.py` + `score_g3_frame.py`), kết quả trong `sweep_table.json`.
- Dừng lúc 16:15 (StopAt) trước S4 và S6, nên S4/S6 không chạy.

| combo | frame Hz | det Hz | lane Hz | obj R/P vs PC | lead agree | TTC MAE s | false | real kept | G3 | G4 px | batt max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 (adaptive) | 10.87 | 7.60 | 1.36 | 0.706/0.710 | 0.788 | 0.93 | 0 | 1/2 | 0.834 | 12.8 | 37.2 |
| S2 (cap10, det/2, lane/3) | 9.56 | 4.72 | 3.19 | 0.712/0.719 | 0.790 | 1.12 | 1 (371 s, xe bồn làn phải) | 0/2 | 0.836 | 9.7 | 37.4 |
| S3 (cap15, det/3, lane/3) | 10.60 | 3.48 | 3.54 | 0.716/0.719 | 0.802 | n/a (TTC 3/16389 dòng) | 0 | 0/2 | 0.830 | 11.8 | 36.9 |
| S1 (cap10, det/1, lane/3) | 5.75 | 5.59 | 1.92 | 0.709/0.717 | 0.778 | 1.29 | 0 | 0/2 | 0.816 | 11.1 | 37.9 |
| S5 (cap8, det/1, lane/3) | 5.88 | 5.80 | 1.96 | 0.714/0.720 | 0.797 | 1.15 | 0 | 0/2 | 0.858 | 9.8 | 38.1 |

TTC min của lead trong 555-563 s (cảnh thật 560 s, ngưỡng WARN 2.7 s):

| combo | TTC min (s) |
|---|---|
| S0 | 1.88 |
| S1 | 2.61 |
| S5 | 2.69 |
| S2 | 4.02 |
| S3 | none |

- Nhiệt: mọi run đạt (≤ 38.1 °C, MODERATE).
- Xếp hạng theo luật đã đăng ký: **S0 hạng 1**, vì là tổ hợp duy nhất giữ được cảnh thật 560 s và không có false. Không đổi default.
- Phát hiện:
  - Object khớp PC gần như không phụ thuộc tần số (0.71-0.72). Box của tracker nội suy vẫn khớp.
  - TTC/FCW phụ thuộc mạnh vào tần số detector. Dưới khoảng 6 Hz, TTC không tụt kịp dưới 2.7 s (6d2 cũng thấy vậy). det_every 3 gần như không còn TTC.
  - `det_schedule=fixed det_every=1` làm frame chỉ còn khoảng 5.8 Hz, thấp hơn trần, nên kém adaptive.
  - Lane chạy dày hơn (3.2-3.5 Hz) làm G4 tốt hơn 1-3 px so với S0, G3 không đổi.
- Hạn chế: mỗi tổ hợp 1 run, chỉ sàng lọc. Cảnh 426 s không tổ hợp nào bắt được.
- Bước tiếp theo đề xuất (cần đăng ký amendment mới):
  - S7 = adaptive + lane_every 3: giữ detector khoảng 7.6 Hz, lane dày hơn.
  - Chạy S4/S6 còn thiếu.
  - Run xác nhận 20 phút + video A/B trước khi đổi default.

## Amendment 10: S7 / S4 / S6 + xác nhận 20 phút S0 vs S7 (2026-11-20 tối)
Sàng lọc 10 phút, cùng cách chấm như amendment 9, chạy sau khi sạc nhanh lên 96%:

| combo | frame / det / lane Hz | obj R/P | lead agree | TTC MAE | false | real kept | G3 / G4 px | batt max |
|---|---|---|---|---|---|---|---|---|
| S7 (adaptive + lane_every 3) | 6.79 / 5.30 / 2.26 | 0.707/0.708 | 0.798 | 1.07 | 0 | 1/2 | 0.830 / 11.1 | 37.8 |
| S4 (cap12, det/1, lane/5) | 6.07 / 6.00 / 1.21 | 0.707/0.712 | 0.807 | 1.21 | 1 (325 s) | 0/2 | 0.820 / 9.3 | 38.2 |
| S6 (lane_every_max 5) | 6.40 / 4.90 / 1.28 | 0.708/0.707 | 0.768 | 1.83 | 1 (427 s) | 1/2 | 0.823 / 13.3 | 38.3 |

- Nhiễu do nhiệt: S7, S4, S6 ở trần 5 FPS trong 26–37% thời gian (MODERATE). Các run amendment 9 lúc chiều thì gần như không.
- Xếp hạng: S0, rồi S7. **C = S7.**

Xác nhận 20 phút trên clip_20min, cửa sổ 316–898 s, chạy S0 rồi S7, có nghỉ nguội. Nhãn mới (theo object, áp dụng chung cho cả hai run) ở `D:/FA26AI71_d4/out/amend10/labels_confirm.json`:
- 370.5–371.7 false: xe bồn làn phải.
- 873.5–875.5 false: xe vào nhánh rẽ ra bên phải vạch liền.

| run | frame / det / lane Hz | obj R/P | lead agree | TTC MAE s | false | real kept | G3 / G4 px | batt max | time at cap 5 |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 6.49 / 4.03 / 0.81 | 0.698/0.710 | 0.769 | 1.49 | 3 | 1/2 | 0.890 / 12.6 | 39.5 | 56% |
| S7 | 11.83 / 5.67 / 3.94 | 0.702/0.715 | 0.754 | 1.05 | 2 | 1/2 | 0.897 / 8.2 | 35.5 | 0% |

- Theo luật amendment 10, S7 đạt cả 5 điều kiện:
  - Pin ≤ 40 °C.
  - Cảnh thật 1 ≥ 1, cảnh báo sai 2 ≤ 3.
  - TTC MAE 1.05 ≤ 1.59, lead 0.754 ≥ 0.749.
  - R×P 0.502 ≥ 0.486.
  - G4 8.2 ≤ 12.6, G3 0.897 ≥ 0.870.
- Đã render video A/B (S0 | S7 | CLRNet) để chủ dự án duyệt.
- **Cảnh báo:** đây là 1 run mỗi bên và nhiệt bị nhiễu nặng (S0 ở trần 5 FPS 56% thời gian, S7 0%). Lợi thế về tần số có thể đến từ trạng thái nhiệt chứ không phải từ tổ hợp.
- Trước khi đổi default nên chạy lặp đảo thứ tự (S7 rồi S0) cùng một nhiệt độ bắt đầu. Default chưa đổi.

## Amendment 11: lane dài hơn (A1 / A2) + lead (L1 / L2) (2026-11-20 tối)
- **Đăng ký:** `f3f79f0`. **Code:** `6e5a30f`.
- **Dữ liệu:** `lane_replay.py infer --logits-all` trên C20_S7_F16_r1 (4885 kết quả lane, ONNX QDQ u16_pc, ORT CPU), raw `D:/FA26AI71_d4/out/amend11/raw_c20_s7.json`.
- **Script:** `D:/FA26AI71_d4/out/amend11/step1.ps1`. Đầu xa lane so với CLRNet đo bằng `scripts/phone/lane_top_row.py`.

### Bước 1: tune trên phút 0–5
Luật chọn τ: lấy τ lớn nhất có G3 ≥ v2 − 0.02 và G4 ≤ v2.

| variant | G3 | G4 | top p50 | lệch CLRNet |
|---|---|---|---|---|
| v2 | 0.93 | 7.78 | 614.7 | 42.1 |
| A1 0.5 | 0.93 | 7.95 | 604.2 | 31.6 |
| A1 1 | 0.93 | 7.48 | 598.9 | 26.3 |
| A1 2 | 0.93 | 7.99 | 593.6 | 21.0 |
| A1 3 | 0.93 | 8.06 | 583.1 | 10.5 |
| A2 | 0.93 | 7.78 | 593.6 | 21.0 |

Kết quả: chọn **τ = 1**. τ 0.5 / 2 / 3 đều trượt G4.

### Bước 1: test trên phút 5.27–15
Gate so với v2 cùng cửa sổ:

| variant | G3 | G4 | NL | J3 | top p50 / CLRNet | lệch | verdict |
|---|---|---|---|---|---|---|---|
| v2 | 0.8927 | 7.981 | 0.0356 | 3.237 | 630.5 / 577.8 | 52.7 | – |
| A1 τ1 | 0.8949 | 7.891 | 0.0369 ✗ | 3.236 | 625.3 | 47.5 ✗ | FAIL |
| A2 | 0.8945 | 7.988 ✗ | 0.0365 ✗ | 3.308 | 609.5 | 31.7 ✗ | FAIL |
| A1A2 τ1 | 0.8958 | 7.860 | 0.0369 ✗ | 3.236 | 593.6 | 15.8 ✗ (rút 36.9 px, cần ≥ 40) | FAIL |

- Bước 1 không chọn được biến thể lane nào. Vì vậy L1 không được chấm (luật amendment 11).
- A1A2 trượt sát nút: G3 và G4 tốt hơn v2, lane dài hơn rõ, nhưng NL +0.0013 và chỉ rút được 37 px.
- Video offline (chỉ để xem, không phải kết quả đo): `E:\week_runs\demo_a11\a11_lane_v2_vs_A1A2.mp4`.

### Bước 2: L2 (lead_hold_recheck) replay trên 316–898 s
| run | base parity | base onsets | L2 onsets |
|---|---|---|---|
| C20_S0 | 0.9897 (< 0.99, không hợp lệ) | 321, 370.7, 560.4, 874.6 | 370.7, 560.4, 874.6 (bỏ được 321 xe ngược chiều) |
| C20_S7 | 0.9916 | 325.2, 560.4, 561.4, 874.6 | không đổi |

- Trên run hợp lệ không bớt được cảnh báo sai nào, nên L2 **FAIL**.
- Lý do: xe ngược chiều được LeadSelector chọn lại mỗi frame (đa giác ego kéo dọc / P1 hướng về giữa ảnh trên đoạn cua trái). LeadHold không tham gia vào việc chọn này.

### Kết luận
- Amendment 11 không có ứng viên nào đạt, nên bước 3 (phone ABBA) không chạy.
- S7 vẫn là ứng viên default (cần bạn duyệt video amendment 10).
- Hướng tiếp theo (cần đăng ký amendment mới):
  - Lane: chưng cất / fine-tune student với nhãn CLRNet ở các row anchor, tăng recall phần xa (báo cáo deep-research mục 4).
  - Lead: corridor xác suất mở rộng theo khoảng cách + kiểm tra tốc độ tiếp cận so với tốc độ GPS của ego để loại xe ngược chiều.
  - TTC: filter có gia tốc + bù độ trễ.
  - Phần cứng: power mode HTP của lane, thermal controller theo ngưỡng MODERATE của máy.

## Amendment 12 (đăng ký 5129ff1, 2026-11-21): phần cứng H1, chặn tốc độ tiếp cận C1, chưng cất lane trong miền D1

### H1: screening `htp_perf` (S7, 10 phút mỗi run, phút 2–10, `h1_screen.py`)
| htp_perf | power mW | frame Hz | object Hz | lane Hz | lane infer p50 ms | pin max °C |
|---|---|---|---|---|---|---|
| burst | 3184 | 13.33 | 7.18 | 4.44 | 23.8 | 32.4 |
| sustained_high_performance | 3205 | 13.13 | 6.97 | 4.38 | 22.5 | 34.0 |
| high_performance | 3200 | 13.15 | 6.97 | 4.39 | 23.0 | 34.0 |
| balanced | 3121 | 12.84 | 6.72 (0.936 × burst ✗) | 4.28 | 24.3 | 34.1 |

- Luật chọn trả về `high_performance`, power 1.005 × burst. Không mode nào tiết kiệm điện ở mức có ý nghĩa.
- Thứ tự chạy cố định (burst chạy đầu khi máy nguội nhất), nên screening có nhiễu nhiệt.
- Lane HTP chỉ tốn khoảng 23 ms × 4.4 lần/s, tức HTP nhàn hơn 90% thời gian, nên power mode gần như không ảnh hưởng tổng điện năng. GPU detector + camera decode chiếm phần lớn.
- ABBA H1 chạy sau cùng, đúng như đăng ký.

### C1: `ttc_gate=on40e` offline (`closing_ego_replay.py`, 316–898 s)
- Run headless không nạp GPS, nên `speed_mps` = 0 trên mọi run C20. Replay với tốc độ đó không bỏ được frame nào.
- GPS gốc của phiên 130656 được map vào timeline clip: offset 0 ms cho nửa đầu, +615006 ms cho nửa sau; đã kiểm bằng khớp frame ở 6 thời điểm. Kết quả là `gps_clip20.csv`, và thêm extra headless `gps_csv`.
- Replay base tái lập đúng onset trong events.csv (valid). Kết quả:

| run | base onsets (nhãn) | C1 onsets | closing / ego tại onset sai đã bỏ |
|---|---|---|---|
| C20_S7 | 325.2 F, 560.4 R, 561.4 R, 874.6 F | 560.4 R, 561.4 R, 874.6 F | 325.2: 24.4 m/s so với ego 14.3 m/s |
| C20_S0 | 321.0 F, 370.7 F, 560.4 R, 874.6 F | 370.7 F, 560.4 R, 874.6 F | 321.0: 23.2 m/s so với ego 14.0 m/s |

- Gate offline đều đạt: false 2→1 và 3→2 (tổng 5→3), real 560 s giữ, TTC MAE vs PC không đổi (1.050 / 1.490), lead_agree không đổi.
- Cảnh báo ở 874.6 s (xe vào nhánh rẽ, closing 13.5 m/s < ego 16.9 m/s) và 370.7 s (11.2 m/s < 12.3 m/s) không phải xe ngược chiều, nên C1 không chạm tới. Đúng như thiết kế.
- **C1 qua bước offline**. Phone ABBA: A = S7 + gps_csv, B = A + on40e.

### D1: fine-tune student trên nhãn CLRNet của frame A73 (ep08, seed 17)
- Dữ liệu: 6142 frame pool. Phiên 130656 bị loại. Phiên 132657 (464 frame) giữ làm A73-val.
- Init: weight khôi phục từ ONNX đang ship, parity 2.5e-5. Init tái lập VAL F1 0.768578 (bản ship ghi 0.768571), nên pipeline đúng.
- A73-val (khớp nhãn CLRNet): loss 2.07 → 1.31, exist acc 0.860 → 0.907, loc ≤ 2 cell 0.853 → 0.963.
- CULane VAL F1: **0.760461** ≥ 0.758571 ✓ (curve 0.626).
- QDQ u16 pc: argmax agreement 0.80 trên 20 ảnh train (bản ship 0.95).
- Clip 130656, phút 5.27–15, so với student đang ship:

| model | G3 | G4 | NL | J3 | top p50 / CLRNet | lệch |
|---|---|---|---|---|---|---|
| ship (v2) | 0.8927 | 7.98 | 0.0356 | 3.24 | 630.5 / 577.8 | 52.7 |
| D1 QDQ | 0.8597 ✗ (cần ≥ 0.8727) | 7.16 ✓ | 0.0083 ✓ | 3.20 ✓ | 583.1 | **5.3** ✓ |
| D1 fp32 (chẩn đoán) | 0.8584 | 7.16 | 0.0083 | 3.20 | 583.1 | 5.3 |

- **D1: FAIL theo gate amendment 12 (G3), PASS_conditional theo amendment 12c** (luật owner 2026-11-21: chỉ trượt 1 gate và kém ≤ 5% tương đối; G3 0.8597 ≥ 0.95 × 0.8927 = 0.8481). Điều kiện: trên phone ABBA, G3 cũng phải ≥ 0.95 × arm A và mọi điều kiện khác phải đạt; đổi default cần bạn duyệt video.
- Lane dài gần bằng CLRNet (lệch đầu xa 52.7 → 5.3 px). NL giảm 4 lần, OV 0.061 → 0.028, JA p90 2.98 → 1.99 px.
- G3 giảm không do lượng tử hoá (fp32 cũng 0.858).
- Frame mất khớp tập trung ở 570–630 s, bên trái (207 mất, 125 được). Cảnh này xe đứng chờ đèn đỏ ở ngã tư, lane gần bị xe phía trước che: D1 gần như không vẽ lane, bản ship và CLRNet vẫn vẽ.
- Giả thuyết: pool frame lấy mẫu theo lưới 2 s nên ít cảnh dừng / che khuất; nhãn CLRNet ở cảnh này có thể thưa. Cần amendment mới (lấy thêm frame dừng / che khuất, hoặc trộn tỉ lệ CULane cao hơn), không sửa D1 sau khi đã thấy kết quả.

### C1 phone ABBA (`ttc_gate=on40e`, A = S7 + gps_csv, B = A + on40e; 20 phút; pin bắt đầu 80 / 72 / 65 / 58 %, amendment 12d)
| run | frame Hz | object Hz | lane Hz | lead_agree | TTC MAE | onsets (nhãn a12) | G3 | G4 | power mW | pin max °C |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 12.53 | 6.10 | 4.17 | 0.754 | 0.865 | 385.2 doubtful, 560.4 R | 0.893 | 8.19 | 3004 | 34.7 |
| B1 | 11.88 | 5.67 | 3.96 | 0.764 | 1.081 | 560.6 R | 0.893 | 7.96 | 3016 | 35.0 |
| B2 | 12.17 | 5.89 | 4.06 | 0.762 | 1.171 | 492.1 doubtful, 560.4 R, 561.2 R | 0.898 | 7.93 | 3089 | 34.8 |
| A2 | 12.02 | 5.78 | 4.01 | 0.757 | 0.871 | 560.0 R, 560.8 R | 0.893 | 7.94 | 3074 | 35.3 |

- GPS có thật trong run (13477 / 15118 frame có speed > 0, max 24.1 m/s).
- Onset 385.2 và 492.1 được gán nhãn doubtful từ ảnh, không nhìn arm (`D:/FA26AI71_d4/out/amend12/labels_a12.json`).
- **Kết luận theo gate đăng ký: C1 NOT PASS.** Hai lý do:
  - TTC MAE của B trung bình 1.126, của A 0.868: +0.26 > +0.10.
  - Mục tiêu "false B ≤ false A − 1" không kiểm được, vì ở cả 4 run, kể cả arm A, không có cảnh báo sai nào (xe ngược chiều 325 s và nhánh rẽ 874 s không xảy ra lần nào).
  - Theo 12c cũng không đạt có điều kiện, vì trượt 2 mục.
- Chẩn đoán MAE: áp C1 offline lên chính 2 run A chỉ bỏ 2 / 5 frame TTC của lead, MAE không đổi (0.865 / 0.871). C1 không đổi lead selection, cũng không đổi bộ lọc ekf_h. Vậy +0.26 không đến từ cơ chế của C1 mà nhiều khả năng là nhiễu giữa run (≈ 120–137 cặp TTC mỗi run, sai số đuôi dài). Với n = 2 run mỗi arm, chưa đủ để kết luận.
- Bằng chứng còn lại cho C1 là offline: C20 S7 / S0, false 5 → 3 (bỏ đúng 2 lần xe ngược chiều), real giữ, MAE không đổi.

### D1 phone ABBA (A = S7 + gps_csv, B = A + lane_model `ufldv2s800_a12d1_htp`; pin bắt đầu 50 / 42 / 34 / 26 %; nhãn a12)
| run | frame Hz | lane Hz | lead_agree | TTC MAE | false | real | G3 | G4 | top gap px | power mW | pin max °C | thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 11.83 | 3.94 | 0.765 | 0.916 | 1 (874.7) | 1 | 0.903 | 7.57 | 52.7 | 2988 | 35.7 | LIGHT |
| B1 | 11.95 | 3.98 | 0.760 | 0.878 | 3 (427.0, 427.7, 876.6) | 1 | 0.865 | 6.91 | **5.3** | 3014 | 36.1 | LIGHT |
| B2 | 11.82 | 3.94 | 0.757 | 0.939 | 2 (427.4, 427.7) | 1 | 0.859 | 7.76 | **5.3** | 3023 | 37.2 | MODERATE |
| A2 | 10.53 | 3.51 | 0.770 | 1.089 | 0 | 0 (mất 560) | 0.894 | 8.16 | 58.0 | 2798 | 37.4 | MODERATE |

- B chạy trên HTP (`lane_backend` htp, sha c1d4e1fb… khớp).
- Nhãn a12 được nới theo đúng cảnh đã có nhãn trước: 427.7 cùng xe bồn làn phải 6 m; 876.6 cùng xe vào nhánh rẽ. Thêm doubtful 490.8–491.2. Lúc gán nhãn chỉ xem ảnh frame.
- Trên phone, lane D1 dài gần bằng CLRNet: top gap 55 → 5.3 px, G4 7.86 → 7.33, power và FPS ngang A.
- **Cảnh báo sai tăng: 5 lần ở arm B so với 1 lần ở arm A** (xe bồn ở làn phải 427 s, xe vào nhánh rẽ 876 s được chọn làm lead).
  - Đây đúng là failure mode đã thấy offline: D1 bỏ mất lane gần khi bị xe che. Đa giác làn ego vì thế sai ở tầm gần, và xe làn bên bị coi là nằm trong làn mình.
- G3 0.862 so với 0.899: không đạt mức A − 0.02, nhưng đạt mức 0.95 × A (0.854).
- **D1 NOT PASS**, kể cả theo 12c (trượt 2 điều kiện: false ≤ A và G3 ≥ A − 0.02).
  - Mất ổn định ở cảnh gần / bị che là vấn đề an toàn, nên không đưa D1 lên default.
  - Hướng sửa cần amendment mới: thêm frame dừng / bị che vào tập train, hoặc chỉ dùng phần lane xa của D1 nối với lane gần của student đang ship.
- Run A2 (pin 26 %, run thứ 8 liên tiếp, MODERATE, 10.5 FPS) mất cảnh báo thật 560 s.
  - Đây là arm gốc, và trùng lúc máy nóng sau 8 run liên tục.
  - Ghi chú cho amendment 12d: run cuối của chuỗi dài có nhiệt cao hơn hẳn. Mức pin và nhiệt gắn với nhau, không tách riêng được ảnh hưởng của từng thứ.

## Amendment 13 (đăng ký f094d24 + 13b 827253e, 2026-11-21): sửa lỗi D1 mất lane gần ở cảnh dừng / bị che

Chẩn đoán (đo trước khi làm):
- Không có frame A73 nào < 3.6 km/h trong cả pool, eval lẫn embargo. Bộ lấy mẫu lúc ingest đã bỏ qua thời gian xe dừng.
- Nhãn CLRNet không có lane ego ở 41.5 % frame 1–5 m/s và 31.6 % frame 5–10 m/s, so với 3.6 % khi > 10 m/s. Student học các nhãn này như âm tính cứng.

Ứng viên (luật cố định trước khi xem kết quả):
- **D2:** nhãn pseudo-label v2 có ignore. R1 = lane không chắc (score 0.15–0.4), R2 = slot ego trống khi < 10 m/s, R3 = các row dưới lane ego ngắn. Loss có mask, CULane ratio 2, seed 17 / 29 / 43.
- **D3:** như D2, thêm 154 frame dừng cắt từ MP4 thô trong block pool, mỗi 2000 ms.
- **D1H:** ghép nửa gần của student ship với nửa xa của D1, không train.

Chọn seed: trong các seed có CULane VAL ≥ 0.758571, lấy seed có A73-val `loc_within2` cao nhất.

| seed | D2 loc_within2 | D2 VAL F1 | D3 loc_within2 | D3 VAL F1 |
|---|---|---|---|---|
| 17 | **0.9526** | 0.7707 | 0.9499 | 0.7653 |
| 29 | 0.9504 | 0.7659 | 0.9498 | 0.7610 |
| 43 | 0.9519 | 0.7683 | **0.9508** | 0.7651 |

Clip 130656, phút 5.27–15. QDQ u16 per-channel trên ORT CPU, simulate v2. Frame dừng là test-only: 45 frame của block eval / embargo, chưa bao giờ train hay tune trên đó.

| ứng viên | G3 | G4 | NL | J3 | top gap px | VAL F1 | frame dừng agree | kết luận |
|---|---|---|---|---|---|---|---|---|
| ship v2 | 0.8927 | 7.98 | 0.0356 | 3.24 | — | — | 0.711 | tham chiếu |
| D1 (a12) | — | — | — | — | 5.3 | — | 0.800 | NOT PASS trên phone (amend 12) |
| D1H | 0.9062 | 7.02 | 0.0356 | 3.34 ✗ (+3.1 %) | 5.3 | — | 0.711 | PASS_conditional (12c) |
| **D2 seed 17** | **0.9201** | 6.79 | 0.0282 | 3.14 | 5.3 | 0.7707 | 0.756 | **PASS (7/7)** |
| D3 seed 43 | 0.9197 | 6.63 | 0.0304 | 3.10 | 5.3 | 0.7651 | 0.756 | PASS (7/7) |

- Luật chọn: lấy G3 cao nhất trong các ứng viên PASS / PASS_conditional → **D2 seed 17**. D2 hơn D3 chỉ 0.0004, gần như hoà. 154 frame dừng thêm vào D3 không cải thiện thêm.
- QDQ D2: sha `71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301`. Max |diff| so với fp32 là 0.71, argmax agreement 0.8 trên 20 ảnh train.
- Variant app: `ufldv2s800_a13d2_htp`. Default vẫn là `ufldv2s800_htp`. Gradle `testAdastestDebugUnitTest` có 609 test, 0 fail. `assembleAdastestDebug` BUILD SUCCESSFUL.
- Còn chạy phone ABBA D13: A = S7 + gps_csv, B = A + `lane_model ufldv2s800_a13d2_htp`, gate như D1 ABBA. Lượt này chạy sau 2 run còn lại của H1.
- Hạn chế: chỉ có 45 frame dừng từ 4 lần dừng. Tỉ lệ agree 0.756 so với 0.711 có khoảng tin cậy rộng, nên chỉ đủ dùng làm gate "không xấu hơn", không chứng minh được cải thiện.

### H1 phone ABBA (`htp_perf`: A = S7, B = S7 + `high_performance`; nhãn a12; `score_abba.ps1 -Name H1`)
A1 và B1 chạy sáng 2026-11-21. B2 và A2 chạy chiều cùng ngày, sau khi owner mượn phone 11:15–15:50; thứ tự ABBA giữ nguyên.

| run | frame Hz | lane Hz | lead_agree | TTC MAE | false | real | G3 | G4 | top gap px | power mW | pin max °C | thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 9.21 | 3.07 | 0.774 | 1.200 | 0 | 1 | 0.889 | 8.60 | 52.7 | 2672 | 37.8 | MODERATE |
| B1 | 9.31 | 3.10 | 0.744 | 1.037 | 0 | 0 (mất 560) | 0.888 | 7.99 | 52.7 | 2709 | 37.9 | MODERATE |
| B2 | 7.83 | 2.61 | 0.757 | 1.026 | 1 (325.3) | 0 (mất 560) | 0.892 | 8.59 | 52.7 | 2483 | 38.3 | MODERATE |
| A2 | 7.32 | 2.44 | 0.760 | 1.504 | 0 | 0 (mất 560) | 0.888 | 9.36 | 58.0 | 2369 | 39.1 | MODERATE |

- **H1 NOT PASS** (tính tay: `score_abba.ps1` in `{}` + "NOT PASS (or incomplete)" cho H1). False B = 1 > A = 0, real B = 0 < A = 1. lead_agree B 0.751 vẫn ≥ A − 0.02 (0.747). Không đổi `htp_perf`.
- Cả 4 run đều MODERATE, frame Hz 7.3–9.3, so với 12.4 lúc screening.
  - Lý do: ngày nóng và chạy chuỗi dài. Ở FPS thấp như vậy, cảnh báo thật 560 s bị mất ở cả 2 arm.
  - Nhiệt độ như vậy làm kết luận về hiệu năng HTP không phân định được.

### D13 phone ABBA (amendment 13: A = S7 + gps_csv, B = A + `lane_model ufldv2s800_a13d2_htp`; pin bắt đầu 80 → 36 % cho cả H1 rest + D13; nhãn a12)
| run | frame Hz | lane Hz | lead_agree | TTC MAE | false | real | G3 | G4 | top gap px | power mW | pin max °C | thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 6.25 | 2.08 | 0.764 | 1.482 | 0 | 1 | 0.891 | 8.27 | 58.0 | 2198 | 39.5 | MODERATE |
| B1 | 6.26 | 2.09 | 0.781 | 1.042 | 0 | 0 | **0.916** | 7.65 | **5.3** | 2261 | 39.6 | MODERATE |
| B2 | 6.18 | 2.06 | 0.762 | 1.210 | 0 | 1 | **0.912** | 8.23 | **5.3** | 2270 | 39.3 | MODERATE |
| A2 | 5.72 | 1.91 | 0.766 | 1.825 | 1 (874.6) | 0 | 0.881 | 8.53 | 52.7 | 2253 | 39.5 | MODERATE |

Gate (`score_abba.ps1 -Name D13`): `battery_max<=40, real>=A, false<=A, ttc_mae<=A+0.10, lead_agree>=A-0.02, RxP>=A-0.01, G4<=A, G3>=A-0.02` đều true → **PASS**.

- B chạy `lane_backend` htp, sha 71ff14e1… khớp. A dùng 9028e7c5… (ship).
- So với D1 (amendment 12), lỗi đã được sửa:
  - D1 bị 5 cảnh báo sai ở cảnh xe bồn 427 s và cảnh nhánh rẽ 876 s; D2 có 0 cảnh báo sai.
  - Lane xa vẫn dài như CLRNet: top gap 55 → 5.3 px.
  - G3: B 0.914 so với A 0.886.
- Hạn chế:
  - Cả chuỗi chạy ở MODERATE, chỉ 5.7–6.3 FPS, thấp hơn mọi ABBA trước. Real 560 mất ở B1 và A2, tức cả 2 arm.
  - Mẫu cảnh báo nhỏ, mỗi arm 2 run. Nên chạy xác nhận lại vào ngày mát trước khi đổi default.
- **Đổi default sang D2 cần owner duyệt video A/B.** Default hiện vẫn là `ufldv2s800_htp`.

### Đổi default (2026-11-21, owner duyệt video A/B `ab_d13_h264.mp4`: "ở giữa chạy rất tốt tốt hơn nhiều so với A và gần bằng C rồi, rất tốt có thể chốt")
- `AppDefaults.LANE_MODEL` đổi từ `ufldv2s800_htp` sang `ufldv2s800_a13d2_htp`.
  - Dựa trên amendment 13: offline PASS 7/7, phone ABBA D13 PASS, owner đã xem video A/B.
- Rollback: chạy với extra `lane_model=ufldv2s800_htp`, hoặc revert commit này.
- Run headless không truyền `lane_model` cũng chuyển sang D2. Các ABBA sau này muốn arm A dùng student cũ thì phải truyền `lane_model` tường minh.
- Gradle `testAdastestDebugUnitTest`: 609 test, 0 fail. `assembleAdastestDebug`: BUILD SUCCESSFUL.
