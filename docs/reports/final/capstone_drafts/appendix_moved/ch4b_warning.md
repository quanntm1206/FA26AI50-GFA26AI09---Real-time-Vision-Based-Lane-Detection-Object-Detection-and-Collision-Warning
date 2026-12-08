# Appendix C (moved from Sections 4.3 and 4.4): detail of the warning research

This part holds the detail tables and notes that Section 4.3 and Section 4.4 summarise. Table C.12 lists every candidate in one row; the sections below carry the numbers behind those rows, in the order of the protocol. "Amendment N" is the key `amendment_N` of `docs/reports/app/app_fps_protocol_v1.json`. S0 is the shipped stack (v2m range, ekf_h TTC, on40 gate, geo_hold lead), S12 is S0 plus the map gate, and B12 is S0 plus S12 with margin m = 2, the replay base of amendment 68. An onset is the moment a lead's warning level rises from 0 to at least 1; level 1 is a visual warning at TTC of at most 2.7 s and level 2 (audible) at TTC of at most 1.5 s. Table identifiers below are Appendix C identifiers (C.1 to C.11).

**Table C.0.** Where is the detail of each family of rows in Table C.12?

| Family in Table C.12 | Amendments | Section here |
|---|---|---|
| KITTI false-warning candidates | 17-35 | C.4.1 |
| A73 suppressors and error analysis | 37-48 | C.4.2 |
| Onset gates S9-S16 | 49-63 | C.4.3 |
| Lane models and simulator | 53, 54, 56, 57 | C.4.4 |
| Combined test on the map-gate base | 68 | C.4.5 |
| CARLA collisions with the app pipeline | 65, 66b | C.4.6 |
| ETTC and CAMP | 66a, 67 | C.4.7, C.4.8 |
| New signals and tailgating tier | 69, 70 | C.4.9, C.4.10 |
| Closed-loop CARLA, version 1 | v1 protocol | C.4.11 |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final]

## C.1 KITTI false warnings and the phone-PC gap (amendments 17-36)

After the first FPS work, the main open KPI was the KITTI false-warning rate on the phone: 1.637 false warnings per minute at recall 0.709 against a target of at most 1.0. Of the 14 false onsets, 7 were on cars and 7 on vulnerable road users (VRU). The common gate for the candidates below was: false at most 1.0 per minute or 25 % lower than the base, recall at least 0.70, and missed events not above the base. Table C.1 lists the candidates. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_19.problem] Keys: amendment_25.gate.

**Table C.1.** Candidates for lowering KITTI false warnings on the phone (amendments 17-35)

| Amend. | Candidate (one change) | Registered gate | Result | Verdict |
|---|---|---|---|---|
| 17 | VRU-only persistence / range-slope / closing-speed rules (V1-V3) | false ≤ 1.0 /min or −25 %, recall ≥ 0.70 | V1 rejected: the offline level function under-recalled the app (0.636 against 0.709) | FAIL |
| 19 | U1: warn on the lower bound of the EKF-h TTC (z = 1.0) | same | U1 z = 1.0 failed; the report notes 0.701 /min but recall 0.400 | FAIL |
| 21 | U1 with smaller z, chosen on KITTI dev | fewest false with recall ≥ base − 0.02 | no result field; the report states that no z keeps recall within 0.02 on dev | NO-GO |
| 24 | Box jitter as the cause (EKF-h measurement noise) | stop if sigma_e ≤ 1.5 px | sigma_e of the phone is 1.092 px, so the rule stops the line | FAIL |
| 25 | `geo_hold` lead selection on KITTI | false ≤ 1.0 /min or −25 %, recall ≥ 0.70, missed ≤ 2 | false 1.637 /min unchanged; recall 0.709 → 0.827; precision 0.510 → 0.583; missed 2 → 1 | FAIL |
| 29 | ByteTrack-style tracker in the app (`bt`, `bt_k`) | precision ≥ A + 0.03, false ≤ A, recall ≥ A − 0.01 | Kotlin parity 1.0000 on 10,518 rows; on dev, `bt_k` gives 4.118 /min against 2.471 for the base; no phone run | not run on the phone |
| 33 | Box smoothing × warning-rule grid | false ≤ 1.0 /min or −25 %, recall ≥ 0.70 | selected M0 + VRU range gate 15 m; on 16 clips 1.520 /min (−7 %), recall 0.682 | FAIL (two gates) |
| 34 | ABBA G8: tracker `bt_k` on the new default | amendment-10 gate + frame rate ≥ 0.95 × A | B lost the real onset at 560 s; frame rate 5.72 Hz against 8.53 Hz; thermal state confounded | NOT PASS |
| 35 | Detector input 448×800 for hot runs | BDD val mAP50 ≥ 0.5673 | 0.5423 | FAIL |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_19.problem] Keys: amendment_21.candidates, docs/reports/app/final_kpi_v1.md#L54, docs/reports/app/final_kpi_v1.md#L56, amendment_24.result, amendment_25.result, amendment_29.offline_observed, amendment_29.decision, amendment_33.result, amendment_34.result, amendment_35.result.


Three descriptive amendments explain why these candidates failed. Amendment 23 ran the PC pipeline with `on40` on eight sequences and got 1.326 false per minute, equal to the phone, with precision 0.735 and recall 0.867 against 0.571 and 0.723 for the phone. Amendment 27 climbed from PC to phone over 16 clips: PC 0.935 per minute, PC with the phone detector 1.403, phone with `geo_hold` 1.637, phone default 1.637. Amendment 28 re-tracked the phone detections with ByteTrack and got 1.520 per minute, so the tracker accounts for about 0.23 per minute. No single stage explains the gap and no candidate reached the KPI. The one gate passed in this phase was the A73 ABBA of `geo_hold` (amendment 26): frame rate 12.16 and 11.93 Hz, lead agreement with the PC 0.766 and 0.797, TTC MAE 0.978 and 0.890 s, false onsets 0 and 0. The owner approved the A/B video and `geo_hold` became the default. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_23.result] Keys: amendment_27.result, amendment_28.result, amendment_26.result, apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:38.

Amendment 36 measured the frame-rate effect on the PC pipeline with no gate: at 10 Hz D-d gave 1.052 false per minute and recall 0.844, at 5 Hz 0.585 and 0.745. Fewer samples reduce false onsets and recall together, so a lower thermal frame rate cannot be read as an improvement. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_36.result.rows]

## C.2 A73 error analysis and the suppressors (amendments 37-48)

KITTI is not the road the app is meant for. From amendment 37 the false-warning work moved to real A73 drives with owner labels. The audit of amendment 37 also found that the hysteresis hold is counted in seconds, not frames, which corrected an earlier reading of the 5 Hz result. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.hysteresis]

**Baseline.** On the four development segments the owner labelled 107 onsets: 62 invalid per hour (Poisson 95 % 47.5 to 79.5), and in the city segment 100056 alone 53 of 82 onsets in 20 minutes were invalid. On comma2k19 (3.12 h, radar labels) the PC pipeline gave 5.12 false onsets per hour (2.93 to 8.32), and openpilot in its disengaged FCW mode gave 0 onsets. External fleet figures of about 0.07 per hour (IVBSS passenger cars) and 0.04 per hour (openpilot blog) are quoted in the false-warning report but use other definitions. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_45.rate] Keys: amendment_39d.result.ours.radar_4s, amendment_58.result_openpilot.fcw_c2k, docs/reports/app/fcw_false_warning_v37.md#L17-L18.

**Error analysis (amendment 45).** The owner grouped the 62 invalid onsets: 66 % oncoming vehicles or vehicles beyond a median strip, 27 % side-lane or road-edge vehicles, 6 % cut-ins or the ego changing lane. 94 % were vehicles from other lanes inside the ego-lane polygon on undivided city roads. No single-feature gate separated the groups: dropping onsets beyond 30 m removes 32 of 62 invalid and 1 of 36 valid threats, and dropping lateral offsets above 1.5 m removes 55 invalid and 21 valid threats (field `candidate_rules_vs_labels`). [src: docs/reports/app/fcw_false_warning_v37.md#L24] Keys: docs/reports/app/app_fps_protocol_v1.json#amendment_45.reading, docs/reports/app/app_fps_protocol_v1.json#amendment_45.

Table C.2 lists the suppressors and gates that followed. Each was registered with a zero-loss or near-zero-loss gate.

**Table C.2.** Suppressors and gates from the A73 error analysis (amendments 41-48)

| Amend. | Candidate | Registered gate | Result | Verdict |
|---|---|---|---|---|
| 41 | S2 ego-speed, S3 required deceleration, S4 driver braking, S5 looming; one at a time | dev: lowest false with recall ≥ 0.70; confirm once on 16 KITTI test sequences | only S2 (20 km/h) selected; on test 0.585 /min but recall 0.344 and missed 3 of 9 | FAIL |
| 42 | S6: suppress repeated onsets at standstill | amendment-41 rule; one KITTI test confirmation | 1.637 → 1.286 /min, recall 0.823 unchanged; post-hoc paired bootstrap interval for the difference [−0.979, 0.000] | PASS on the point estimate; interval touches 0 |
| 43 | Check of S6 on A73 dev; braking proxy; label kappa | choose r0 only if it removes more invalid and no more valid | S6 removes 0 invalid and 1 valid threat on A73 dev; the braking proxy is unusable (0 of 25 onsets braked) | descriptive; S6 not used on A73 |
| 44 | S3 under radar braking labels (comma2k19) | side benchmark | S3 removes radar-true onsets faster than false ones (true 19 → 5 → 1 → 1); hard-brake recall 1 of 4 against 2 of 4 | descriptive |
| 46 | Teacher CLRNet ego lane as the corridor | teacher excludes ≥ 50 % of invalid and keeps ≥ 90 % of valid threats | 39 % excluded, 53 % kept; no teacher ego pair on about half of the city frames | FAIL |
| 47 | Camera self-calibration plus IMU predicted path | drop ≥ 30 % of invalid and 0 valid threats | every point drops at least 12 valid threats (invalid dropped 54 of 62 at 1.5 m) | NOT PASS |
| 48 | Autonomous loop 48a-48d (lateral median, 1 s closing, "left and fast", sustained) | ≥ 19 of 62 invalid dropped and 0 of 36 valid threats lost; at most 4 iterations | four iterations, all NOT PASS; best 48c (m = 6, hw = 1.5): 19 of 62 invalid, 1 of 36 threats lost | NOT PASS, loop stopped |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_41.result.test_confirmation] Keys: amendment_42.result.kitti_test_confirmation, amendment_42.bootstrap_addendum, amendment_43.result_42c_dev, amendment_44.result, amendment_46.result.rule, amendment_47.result.verdict, amendment_48.loop_verdict.best_points.


Amendment 41 shows the cost of tuning on one dataset and confirming on another. S2 looked good on KITTI development data (false 0.412 per minute at unchanged recall) and collapsed on the test sequences, where recall fell from 0.823 to 0.344. Amendment 47 shows that calibration alone does not help: the calibrated camera separates the groups better than the app default (invalid dropped 45 → 54 at 1.5 m), but the single-frame lateral estimate of a monocular box bottom is too noisy for a zero-loss gate (median −2.13 m for invalid, +0.33 m for valid threats, with a standard deviation of 2.7 m for the valid threats). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_41.result.dev] Keys: amendment_41.result.test_confirmation, amendment_47.result.lateral_distribution.

Amendment 46 tested whether a better lane model would exclude the invalid leads. The CLRNet teacher placed 24 invalid leads (39 %) outside its ego lane, found no ego pair for 33 (53 %) and kept 19 of 36 valid threats (53 %) inside. The recorded reading is that the ego path on undivided Vietnamese city roads cannot come from lane markings alone. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_46.result.invalid_62] Keys: amendment_46.result.valid_threat_36, amendment_46.result.reading.

Amendment 48 was an autonomous search with a fixed maximum of four iterations and a fixed goal. It stopped at the maximum with the goal unmet. Its best zero-loss point (m = 9) dropped 12 of 62 invalid onsets and lost 0 of 36 valid threats, and became the S9 gate of the next section. The near-pass points all lose the same valid threat, onset 100056_0652029 (42 m, 9.9 m to the left, closing 14.3 m/s while the ego drove at 5.4 m/s). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_48.loop_verdict.best_points] Keys: amendment_48.loop_verdict.finding.

## C.3 Onset gates S9-S16 and the map-gate row (amendments 49-63)

Amendment 48 left one physically motivated separator: oncoming traffic on the left that closes faster than the ego speed. Amendment 49 registered it as the **S9** gate (block a new onset when the 1 s closing speed exceeds the ego speed plus 9 m/s and the lead lies more than 1 m to the left, with calibrated lateral position) and set three gates: g1 on a fresh development segment (0 valid threats lost), g2 on KITTI (recall not lower) and g3 once on the A73 test segments (0 valid threats lost). Table C.3 lists S9 and the gates that followed it, S10 to S16, with the S12 result at the end. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_49.gates.g1_fresh_dev] Keys: amendment_49.gates.g2_kitti, amendment_49.gates.g3_a73_test.

**Table C.3.** Onset gates S9 to S16 and the S12 map gate (amendments 49-63)

| Amend. | Candidate | Registered gate | Result | Verdict |
|---|---|---|---|---|
| 49 | S9 oncoming-left onset gate | g1 0 valid lost (fresh dev); g2 KITTI recall not lower; g3 A73 test once, 0 valid lost | dev replay: 7 of 62 invalid removed, 0 valid; g1 PASS (2 invalid removed); g2 PASS (S9 never fires on KITTI); g3 on two test segments (0.67 h): 2 valid threats lost, at ego speed 18-20 km/h | FAIL (g3), S9 not adopted |
| 50 | ByteTrack association on the labelled dev | 0 valid removed and ≥ 1 invalid removed | `bt`: 6 invalid and 5 valid threats removed; `bt_k`: 8 and 10 | FAIL |
| 51 | S10 viewpoint gate (front view and left of corridor) | 0 valid threats dropped on dev | 51b: dev loses 2-3 valid threats at every probability threshold; 51c narrow-road condition: still 1-3 lost, gain shrinks | NOT PASS |
| 52 | S11 expansion ratio plus viewpoint plus not converging | amendment-49 rule on dev | only expansion ratio ≥ 3.0 is loss-free, and it drops 1 of 62 invalid; it hits a threat on test segment b1 | NOT ADOPTED |
| 55 | S10v2: fine-tune the viewpoint classifier on 480 owner-labelled A73 crops | gate A: mean front precision ≥ 0.90 and ≥ old classifier | 0.274 (old classifier 0.190) | FAIL |
| 59 | S13 range persistence | LOSO score > 0, no segment loses ≥ 2 | 11.8 false /h; 23 of 87 valid threats lost; score −187 | FAIL |
| 59 | S14 standstill launch | same | 23.5 false /h; 5 of 87 lost (all in segment 082052); score −42 | FAIL |
| 59 | S13 + S14 + S12 combined | same | 10.4 false /h; 28 lost; score −233 | FAIL |
| 59 | **S12 map gate** | same | 24.2 false /h against 26.2; 6 invalid removed; 0 of 87 lost; score +6; margin m = 2 chosen in all 11 folds | **PASS (offline)** |
| 60 | E1: is the lead's lateral speed dominated by ego yaw? | median of valid threats ≤ 0.5 m/s and −25 %; AUC +0.05 | AUC raw 0.789, compensated 0.782; valid-threat median 0.22 → 0.225 m/s | NEGATIVE |
| 61 | S15: young-and-far track gate | stage 1 dev: 0 valid lost and ≥ 10 invalid removed | every grid point loses the same 2 valid threats | FAIL |
| 62 | KLT lateral motion inside the box (offline step) | AUC_klt ≥ AUC_box + 0.05; coverage ≥ 50 of 62; median ≤ 0.5 m/s | AUC 0.853 against 0.667; coverage 62 of 62; valid-threat median 0.447 m/s | PASS (go to the next step) |
| 63 | S16: direction-aware miss-distance gate on the KLT or box signal | stage 1: 0 valid removed and ≥ 10 invalid removed | every half-width removes at least 13 of 36 valid threats on dev | FAIL |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_49.progress.replay_on_labelled_dev] Keys: amendment_49.g1_result.verdict, amendment_49.g3_partial.verdict, amendment_50.result, amendment_51.51b_result.verdict, amendment_51.51c_result.verdict, amendment_52.result_R1_R3.verdict, amendment_55.result_A.gate_A, amendment_59.result_loso_final, amendment_60.result_E1.auc_invalid_vs_threat, amendment_60.result_E1.decision, amendment_61.result_stage1_dev.lost_threats, amendment_62.result.auc_invalid_vs_threat, amendment_62.result.median_abs_v_klt_valid_threat, amendment_62.result.decision, amendment_63.result_stage1.verdict.


**S9.** S9 is a clean case of overfitting to a small development set. It was selected on 62 invalid and 36 valid-threat onsets, passed its fresh-development check, and then lost two valid threats on the first test segments, at 18 to 20 km/h ego speed. At low speed a threat in the path with a noisy 1 s range slope can exceed ego speed plus 9 m/s. The remaining test segments were run for reference rates only. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_49.g3_partial.reading] Keys: amendment_49.g3_partial.verdict.

**S10 and S11.** The viewpoint gates tried to recognise an oncoming car by its appearance. They fail because the genuine oncoming threats are also front-view cars on the left (Section C.4.4). Fine-tuning the classifier raised mean front precision only from 0.190 to 0.274. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_54.result.G2_camera] Keys: amendment_54.result.verdict, amendment_55.result_A.gate_A.

**S13 to S16.** These gates remove invalid onsets by a rule on range, track age, standstill or lateral trajectory. S13 lowers the false rate from 26.2 to 11.8 per hour and costs 23 of 87 valid threats. The pattern repeats from amendment 41 to 63: a rule that removes many invalid onsets also removes real threats, because the camera quantities it needs (range, closing speed, lateral position) are noisy exactly at the onset. Amendment 62 is the one positive step: optical flow (KLT) inside the box separates the groups better than the box centre (AUC 0.853 against 0.667). Amendment 63 used it and failed, so a better signal is not enough when the gate is held to zero threat loss. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final]

## C.4 CARLA with real lane models (amendments 53, 54, 56, 57)

The error analysis said that the invalid onsets sit in the lane model's ego polygon. Four amendments asked whether CARLA can reproduce this failure and whether a better lane model removes it.

**Amendment 53.** The PC pipeline in CARLA used a geometric corridor and no lane model. Adding radar range and closing speed reduced false warnings by 43 % on the gate subset (7.25 → 4.14 per hour), against a gate of at least 50 % with a threat miss rate of at most 1 %. The miss rate was 81 % with and without radar. The verdict is FAIL. The lead was selected 2.05 s after the ground truth turned dangerous (median), with or without radar, so the bottleneck is path prediction, not range. The absolute miss rate is inflated by a ground truth that extrapolates constant velocity for 3 s, so only relative comparison is valid. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_53.result.gate_subset.camera_base] Keys: amendment_53.result.gate_subset.camera_radar_corridor_hw1, amendment_53.good_result_gate, docs/reports/app/carla_radar_tradeoff_v53.md#L6-L8, docs/reports/app/carla_radar_tradeoff_v53.md#L51.

**Amendment 54.** CARLA frames were run with the CLRNet lane model. G1 asked for at least three oncoming or adjacent false onsets to be reproduced. G2 asked that a camera gate removes at least half of them without more missed CCF (car crossing front) warnings. Table C.4 shows the results. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_54.result.G1] Keys: amendment_54.result.G2_camera.

**Table C.4.** CARLA with real lane models and the lane student (amendments 54, 56, 57)

| Step | Rule / gate | Result | Verdict |
|---|---|---|---|
| 54 G1 | ≥ 3 oncoming or adjacent false onsets reproduced | 19 false onsets, 10 oncoming or adjacent | PASS |
| 54 G2 | a camera gate removes ≥ 50 % of them with no more CCF misses | S9 removes 4 / 3 / 1 of 10 and CCF misses rise from 19 to 29 / 24 / 23; S10 removes 4 / 0 / 0 and blocks 12 / 11 / 8 of 19 in-time CCF warnings; S11 removes 0 | FAIL |
| 56 step 0 | painted line under ≥ 50 % of the invalid onsets (the lane model can reach the goal) | 46 of 62 = 74 % | PASS |
| 56 CARLA | deployed student on the same frames | 267 false onsets (276.5 /h) against 20 (20.7 /h) with CLRNet lanes | the student reproduces the real failure at scale |
| 56a | owner-val ego-pair match +10 points over baseline; G3 ≥ 0.8727; CULane F1 ≥ 0.7586 | +1.56 points (82.81 % against 81.25 %); G3 and F1 pass for every seed | FAIL |
| 56b | exploratory FCW replay, no decision | fine-tuned students lose 1-3 valid threats and add about 23 unlabelled onsets | exploratory |
| 57 | early stop at seed 17: (a) CARLA held-out oncoming / adjacent false −50 %, (b) owner val, (c) G3 and CULane | (a) 50 → 46, ratio 0.92; (b) 81.25 → 87.50 % ; (c) G3 0.9223, F1 0.7613 | FAIL on (a) |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_54.result.G1] Keys: amendment_54.result.G2_camera, amendment_54.result.verdict, amendment_56.step0_result.invalid_62, amendment_56.step1_result.camera_student, amendment_56.result_56a.gate, amendment_56.result_56b.reading, amendment_57.result_early_stop.


Three readings follow. First, CARLA with CLRNet lanes does not reproduce the real failure (20 false onsets) but CARLA with the deployed student does (267), so the lane model is the lever. Second, the lane-label fine-tune failed an underpowered gate: 64 validation frames, one frame equals 1.56 points, and 5 of the 12 baseline mismatches were frames the owner accepted. The protocol records this after the result without changing the verdict. Third, amendment 57 raised the A73 lane match without moving the oncoming false onsets on unseen CARLA maps (ratio 0.92). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_56.result_56a.gate_design_note] Keys: amendment_57.result_early_stop.reading.

## C.5 The combined test on the map-gate base (amendment 68)

**Amendment 68 (parity and the combined test).** Amendment 68 asked whether any earlier fix on top of S12 (B12), or a calibrated corridor (H1), could improve it. A lane-free Python mirror of the lead selection reproduced only 0.563 of the app's lead rows, because the A73 runs had lanes on. The lane-aware mirror matched 0.99983. All arms were scored by LOSO against B12, with unlabelled new onsets counted pessimistically and optimistically (Table C.5). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.addendum_68a.finding] Keys: amendment_68.addendum_68a.change.

**Table C.5.** Amendment 68: arms on the B12 base, LOSO against B12

| Arm (one change on B12) | False /h (pessimistic) | Invalid removed (pess. / opt.) | Valid threats lost | LOSO score (pess. / opt.) | Verdict |
|---|---|---|---|---|---|
| H1m calibrated corridor, fixed set | 24.9 | −2 / 10 | 5 | −52 / −40 | FAIL |
| H1s calibrated corridor, per segment | 26.2 | −6 / 10 | 5 | −56 / −40 | FAIL |
| R13 range persistence (S13) | 11.4 | 38 / 38 | 24-25 | −202 / −212 | FAIL |
| R14 standstill launch (S14) | 21.8 | 7 / 7 | 5 | −43 / −43 | FAIL |
| R15 young-and-far track (S15) | 21.5 | 8 / 8 | 5 | −42 / −42 | FAIL |
| R16 miss distance (S16) | 11.8 | 37 / 38 | 32 | −283 / −282 | FAIL |
| RE ETTC (amendment 66a) | 55.1 | −92 / −1 | 9-11 | −202 / −91 | FAIL |
| RC CAMP three-tier (amendment 67) | 44.4 | −60 / 1 | 11-13 | −170 / −129 | FAIL |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.pessimistic_level1] Keys: amendment_68.result_offline.optimistic_level1.

The base B12 had 72 invalid onsets in 2.98 h (24.2 per hour) and 87 valid threats. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.base_B12]

Every arm fails even under the optimistic counting, so the owner labelling of the 272 unlabelled clusters was not needed: a label cannot restore a lost valid threat. The audible-tier arm RT was chosen as "no change" in 11 of 11 folds and passes only vacuously. In CARLA, S12 never fires (no GPS, no OSM) and the onsets equal amendment 66b in 336 of 336 episodes. The protocol verdict is that B12 cannot be improved by any fix of amendments 59-67 or by the calibrated corridor. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.labels_decision] Keys: amendment_68.result_offline.audible, amendment_68.result_carla.result, amendment_68.result_offline.verdict.

## C.6 CARLA collisions with the app pipeline, no ego reaction (amendments 65 and 66b)

Amendments 65, 71 and 72 form a line of work on the app pipeline in CARLA, separate from the closed-loop study of Section 4.4. The ego does not react in pass 1, and the question is how much warning time the app gives before a collision. In a second pass a brake 1.2 s after the audible onset tests avoidance.

**Amendment 65 (setup and gate).** The owner asked for imminent cases simulated as real collisions. Four families were registered: LBRAKE (a lead that brakes hard, car and motorcycle), REVEAL (a lead cuts out and uncovers a stopped car), CUTIN and PED (a crossing pedestrian). The gate, on warnable episodes: G1 audible lead of at least 1.2 s in at least 80 %, G2 level-1 lead of at least 2.0 s in at least 80 %, G3 pass-2 avoided share of at least 70 %. Deviations registered before the first system number: Town13 was not installed, so the highway families moved to Town04; a crash is the collision sensor or a ground-truth gap of at most 0.5 m; a following car becomes a threat when it brakes; a pedestrian when it starts to move. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.families] Keys: amendment_65.gate, amendment_65.addendum_65a.reason, amendment_65.addendum_65b.crash, amendment_65.addendum_65b.threat_start, amendment_65.addendum_65c.threat_start_ped.

**Amendment 65 (result).** 336 episodes were planned and 324 were valid, and all 324 ended in a crash. 123 were warnable: PED 92, MOTOb 16, CCRb 8 and REVEAL 7. The result was FAIL on every gate, on the PC path and on the phone. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_pc.capture]

**Table C.6.** CARLA collisions, app pipeline, no ego reaction (amendment 65)

| Path | G1 (audible ≥ 1.2 s) | G2 (level 1 ≥ 2.0 s) | G3 (avoided) | Median lead time, level 1 / audible |
|---|---|---|---|---|
| PC replay | 0 / 123 | 0 / 123 | 0 / 123 | LBRAKE 1.00 / 0.65 s (8 of 24 matched); REVEAL 0.30 / 0.30 s (5 of 7); PED none matched |
| Phone, A73 on battery | 0 / 123 | 0 / 123 | uses the PC onset | LBRAKE 1.0 / 0.6 s (13 of 24 matched); REVEAL 0.4 / 0.4 s (5 of 7); PED none |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_pc.gate] Keys: amendment_65.result_pc.lead_times, amendment_65.result_phone.gate, amendment_65.result_phone.lead_times.

The PC-phone parity test also failed. All 13 episodes warned on both had audible onsets within 0.3 s, but the number of warned LBRAKE episodes differed (13 on the phone, 8 on the PC), because the PC replica picked the nearest lead in the corridor and the app uses `geo_hold`. An oracle with the same thresholds on ground-truth TTC gives a median lead of only 1.4 s (level 1) and 1.0 s (audible) for LBRAKE, and 2.3 and 1.45 s for REVEAL. Even a perfect TTC estimate cannot meet G1 or G2 with thresholds of 2.7 and 1.5 s, so the gate tests the threshold design as much as perception. In pass 2, 51 episodes had an audible onset, and in 48 of 49 highway episodes the brake at onset plus 1.2 s came after the pass-1 crash time. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_phone.parity] Keys: amendment_65.result_pc.oracle_reference, amendment_65.result_pc.pass2.

**Amendment 66b: a setup error.** The lead's lateral position used the principal-point row (360 px) as horizon, but the CARLA camera is pitched 3 degrees down, so the true horizon is at 326.46 px. Far targets got a lateral offset of 5 to 20 m and became the lead only near impact. Amendment 66b re-ran the 324 episodes with the corrected horizon, as a setup correction with no gate, leaving the amendment 65 numbers as recorded. G1, G2 and G3 were still 0 of 123. REVEAL improved (level 1 0.3 → 1.0 s, audible 0.3 → 0.9 s), LBRAKE did not (1.0 and 0.65 s). This is also the S12 default in CARLA, because S12 never fires there. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.why] Keys: amendment_66.66b_horizon_correction.reporting, amendment_66.result.66b, amendment_68.result_carla.result.

## C.7 ETTC (amendment 66a)

**ETTC (amendment 66a).** ETTC is the TTC under constant relative acceleration. The rule used the least-squares slope of the track's TTC over the last W seconds (W = 0.5 or 1.0 s) as the derivative. The gate had two parts: CARLA test G1 and G2 at least 0.15 above the amendment 66b base, and, on A73, level ≥ 1 invalid per hour at most 1.10 × S0 (26.21 → at most 28.83) and audible invalid per hour at most 1.10 × 9.75. The A73 part failed for both W without any CARLA run being needed. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.66a_ettc.gate]

**Table C.7.** ETTC on the A73 (amendment 66a)

| W (s) | Level ≥ 1 invalid per hour (limit 28.83) | Audible invalid per hour (limit 10.72) | Valid threats caught (S0: 87) |
|---|---|---|---|
| 0.5 | 67.88 | 16.13 | 82 |
| 1.0 | 56.46 | 16.47 | 78 |

Source: The verdict is FAIL: the derivative of a monocular TTC is too noisy on real drives. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.result.66a] Keys: amendment_66.result.verdict.

## C.8 CAMP inverse-TTC model (amendment 67)

**CAMP inverse-TTC model (amendment 67).** The CAMP FCW model of Kiefer et al. [Kiefer2003] uses three lead states (stationary, moving, braking) and an inverse-TTC style threshold, because accurate lead deceleration is hard to sense. It was ported with the published parameters, in two arms: C0 with lead acceleration zero and C1 with lead acceleration estimated from the slope of the lead speed. The gate was CARLA test G1 at least +0.15 over the 66b base and A73 audible invalid per hour at most 10.72, with imminent threats caught not below S0. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.model] Keys: amendment_67.arms, amendment_67.gate.

**Table C.8.** CAMP inverse-TTC model (amendment 67)

| Check | Gate | C0 | C1 | Verdict |
|---|---|---|---|---|
| CARLA test G1 share (audible ≥ 1.2 s), base 0 / 62 | base + 0.15 | not selected on dev | 5 / 62 = 0.08 | FAIL |
| A73 audible invalid per hour | ≤ 10.72 | 38.65 | 77.29 | FAIL |
| A73 level ≥ 1 invalid per hour (S0 26.2) | reported | 46.04 | 87.71 | reported |
| A73 valid threats caught (S0 87) | reported | 76 | 71 | reported |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.result.carla] Keys: amendment_67.result.a73, amendment_67.result.gate.

The CAMP model did lift the median audible lead on lead hard braking in CARLA from 0.65 to 1.3 s. But it alerts at about 59 m for a stopped lead at 50 km/h, which in Vietnamese mixed traffic quadruples the audible false rate. Its parameters come from a US closed-course study with passenger cars and were not refitted. For RQ2, an earlier warning costs false warnings that the rules cannot afford. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.result.carla] Keys: amendment_67.result.reading.

## C.9 New signals (amendment 69)

After amendment 68, no filter on the box and the TTC improved S12. Amendment 69 therefore tried four signals that do not depend on the box or the TTC. Each was an arm on the B12 base, with its gate registered before any number, scored by LOSO as in amendment 68. Table C.9 lists the arms. [src: docs/reports/app/new_signals_v69.md#L9-L10]

**Table C.9.** New signals (amendment 69)

| Arm | Signal | Registered gate | Result | Verdict |
|---|---|---|---|---|
| 69a | OSM context: lane count (S17u: block oncoming on multi-lane two-way roads) and traffic signals (S17s: block near a red light at low speed) | LOSO score > 0, no segment loses ≥ 2 | S17u: 0 removed, 0 lost, score 0 (the extract tags lane count on only 4,075 of 63,763 ways, 6 %). S17s: 0 removed, 5 lost (worst segment 2), score −50 | FAIL |
| 69b | Driver already reacting (S18: block a new onset when the ego has been decelerating; S4: instantaneous braking) | same | S18: 2 removed, 1 lost, score −8. S4: 0 removed, 0 lost, score 0 | FAIL |
| 69c | Tailgating (headway) tier, visual only | A73 ≤ 6 onsets per hour and ≥ 80 % of warnable CARLA LBRAKE episodes with the tier on ≥ 1.2 s before impact | LOSO chose h = 0.6 s in 11 of 11 folds: A73 2.01 per hour (met), CARLA 0 of 24 (not met) | FAIL |
| 69d | Brake-light classifier (YOLO11n-cls, 96 px, seed 17, trained on CARLA crops) | F1(on) ≥ 0.90 on CARLA car test and ≥ 0.80 on A73 cars | CARLA car test F1 0.6074 (precision 0.4374, recall 0.9936); A73 car F1 0.2105 (2 of 15 lit lights found; Wilson 95 % interval 0.04-0.38 for recall) | FAIL |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69a_69b.loso_vs_B12] Keys: amendment_69.result_69a_69b.osm_context, amendment_69.result_69c.loso, amendment_69.result_69d.scores, amendment_69.result_69d.gate.


**69a and 69b.** The map signal fails on data coverage, not on the algorithm: lane counts exist for 6 % of the ways, and only two of the 11 segments have a two-way road with three or more lanes. A near-signal onset at low speed on the A73 is a real threat (a stopped car ahead). A driver who has begun to brake has not necessarily removed the hazard: S18 lost one real threat to remove two false ones. No unlabelled onsets arose, so the pessimistic and optimistic counts coincide. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69a_69b.osm_context] Keys: amendment_69.result_69a_69b.loso_vs_B12.

**69c: a gate with a design flaw.** The headway tier is the one signal here that warns early where TTC cannot: 6.4 s before impact (median) at an 8 m gap. The registered gate, however, was measured on the warnable LBRAKE episodes, which all have a 20 m gap, where the headway at 50 km/h is about 1.41 s, above every candidate threshold. The tier cannot fire there. The protocol records this as a design flaw of the gate, reported and not changed after the number. At thresholds h of 0.6, 0.8 and 1.0 s the tier was on at least 1.2 s before impact in 4, 16 and 21 of 24 episodes with an 8 m gap, at 2.01, 7.05 and 12.42 onsets per hour on the A73. Amendment 70 re-registered the idea. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69c.reading] Keys: amendment_69.result_69c.descriptive_all_lbrake, amendment_69.result_69c.a73_pooled_rate_per_h.

**69d: brake light.** The training data were generated in CARLA, where lead brake lights are labelled automatically. An addendum registered before the F1 score found that CARLA 0.9.16 renders no brake light on two-wheelers (tail redness of a Yamaha 5.88 with and without braking in daylight; a car 5.94 to 6.55). The classifier was therefore trained and scored on cars only, with unchanged gate thresholds. Its validation top-1 is 0.952, but on the CARLA test it called 602 of 1,440 lit-off crops "on". It learned the scene, not the light. The arm that would raise level 1 to audible on brake light was not run. Two-wheeler brake lights, the main vehicle type in Vietnam, remain unchecked. [src: docs/reports/app/new_signals_v69.md#L67-L68] Keys: L71-L72, docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69d.model, docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69d.scores, docs/reports/app/app_fps_protocol_v1.json#amendment_69.result_69d.gate.

## C.10 Tailgating tier (amendment 70)

Amendment 70 is a confirmation on data never used for the tier. The rule is fixed with no grid: the tier is on when headway (range divided by ego speed, with range from V2-M) is at most 0.8 s, ego speed exceeds 30 km/h and the condition holds for at least 1.0 s. The value h = 0.8 s and the cap of 8 per hour were chosen after the 69c numbers were seen. For that reason 69c was not re-scored as evidence, and the confirmation used the four A73 development segments that 69c had not used and a new CARLA capture with other speeds, gaps and seed (72 episodes). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.rule] Keys: amendment_70.why, amendment_70.data.

**Table C.10.** Tailgating tier, confirmation on unseen data (amendment 70)

| Gate | Rule | Result | Verdict |
|---|---|---|---|
| G_A73 | tier onsets per hour on the 4 dev segments ≤ 8 | 4 onsets in 1.33 h = 3.00 per hour (Poisson 95 % 0.82-7.68) | PASS |
| G_tailgate | share of colliding episodes with GT headway ≤ 0.7 s whose tier was on at t_c − 1.2 s ≥ 0.8 | 26 / 36 = 0.722 (median first on 6.1 s before impact) | FAIL |
| G_safe | share of episodes with GT headway ≥ 1.2 s whose tier was on before the lead brakes ≤ 0.2 | 0 / 24 | PASS |
| **Overall** | all three | G_tailgate fails | **FAIL** |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.G_A73] Keys: amendment_70.result.G_tailgate, amendment_70.result.G_safe, amendment_70.result.gate.

The descriptive split explains the failure. For cars the tier was on at t_c − 1.2 s in 12 of 12 episodes. For motorcycles it was on in 14 of 24: 2 of 8 at 40 km/h with a 5 m gap (6 never on), 8 of 8 at 60 km/h with a 5 m gap, and 4 of 8 at 60 km/h with an 8 m gap, where it came on 4.8 to 6.6 s before impact and went off again before t_c − 1.2 s. The mono range of a narrow two-wheeler is the limiting factor. The tier shipped visual only, off by default, and the footer discloses the failed gate. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.descriptive] Keys: amendment_70.result.reading, prototype_v2_alerts.tiers.tailgate, apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TailgateTier.kt:5-6.

## C.11 Closed-loop CARLA, version 1 (Town04)

The first version used the Town04 highway spawns and the same frozen rule E4 (box-scale TTC below 3.5 s for 2 frames, Section 4.4), which was selected with a tie-break override (amendment 1 of the v1 protocol) after no candidate met the false-warning bound. The deviation log says that the rule was expected to fail the FA gate and was tested once anyway. After the test, amendment 2 of the v1 protocol changed the scoring (a crash must be avoided by braking and without collision), and amendment 3 of the v1 protocol added post-hoc hazard-start rules, invalid early-brake runs and the exclusion of pedestrians from the avoidance denominators. The v1 counts were superseded, with no new captures. [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_protocol_v1.json#splits] Keys: offrepo:deviations_v1.json#deviations.

On rear-end cases at or below 50 km/h, 18 of 22 episodes were avoided under scoring v2 (rate 0.818). Under the conservative rescoring of amendment 3 of the v1 protocol it is 15 of 22 (0.682, Wilson 95 % 0.473 to 0.836), where 3 runs counted as invalid are counted as failed. False warnings were 2.05 per 10 minutes in CARLA (6 onsets in 29.31 min, interval 0.75 to 4.46) and 7.33 per 10 minutes on a 30-minute A73 test (32 onsets, of which 22 false, 10 unclear and none a true hazard; 18 of the false onsets were far vehicles). The gate was FAIL. A first examiner review scored the v1 methodology 4.5 of 10, and v2 was written to replace it with controlled scenarios. [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json#gate.rear_le50_avoid] Keys: offrepo:score3_test_highway_b1.0.json#summary.REAR_le50.denom_conservative, fa_carla_v2, fa_a73_test, gate.overall, offrepo:crash_protocol_v2.json#why.

**Table C.11.** Closed-loop collision avoidance, version 1 (Town04)

| Scoring | Rear-end ≤ 50 km/h avoided | Rate (Wilson lower bound) | False per 10 min (95 % interval) | Gate |
|---|---|---|---|---|
| scoring v2 | 18 / 22 | 0.818 | 2.05 [0.75, 4.46] | FAIL |
| rescoring of amendment 3 of the v1 protocol (3 invalid runs counted as failed) | 15 / 22 | 0.682 ([0.473, 0.836] Wilson 95 %) | 2.05 [0.75, 4.46] | FAIL (rear-end below 0.80) |

Source: [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json#gate]

## C.12 All candidate rows

**Table C.12.** Which candidate fixes passed their registered gate? (all 43 rows)

| Candidate (amendment) | Registered rule and gate | Result | Verdict |
|---|---|---|---|
| VRU persistence, range-slope and closing-speed rules, V1-V3 (17) | false ≤ 1.0 /min or −25 %; recall ≥ 0.70 | offline level function under-recalled the app: 0.636 against 0.709 | FAIL |
| Lower bound of the ekf_h TTC, z = 1.0 (19) | same | 0.701 /min but recall 0.400 | FAIL |
| Lower bound with smaller z (21) | fewest false with recall ≥ base − 0.02 | no z keeps recall within 0.02 on dev | NO-GO |
| Box jitter as the cause (24) | stop if sigma_e ≤ 1.5 px | sigma_e 1.092 px | FAIL, line stops |
| geo_hold lead on KITTI (25) | false ≤ 1.0 /min or −25 %; recall ≥ 0.70; missed ≤ 2 | false 1.637 /min unchanged; recall 0.709 to 0.827; missed 2 to 1 | FAIL on KITTI; adopted after a passed A73 ABBA (26) |
| ByteTrack-style tracker, bt and bt_k (29) | precision ≥ A + 0.03; false ≤ A; recall ≥ A − 0.01 | dev false 4.118 /min against 2.471 | not run on the phone |
| Box smoothing × rule grid (33) | false ≤ 1.0 /min or −25 %; recall ≥ 0.70 | 1.520 /min (−7 %), recall 0.682 | FAIL (two gates) |
| ABBA with bt_k on the new default (34) | amendment-10 gate; frame rate ≥ 0.95 × A | real onset at 560 s lost; 5.72 Hz against 8.53 Hz | NOT PASS |
| Detector input 448×800 for hot runs (35) | BDD val mAP50 ≥ 0.5673 | 0.5423 | FAIL |
| S2 ego speed, S3 required deceleration, S4 driver braking, S5 looming (41) | dev: fewest false with recall ≥ 0.70; one KITTI test confirmation | only S2 (20 km/h) selected; test recall 0.823 to 0.344, 3 of 9 missed | FAIL |
| S6 repeated onsets at standstill (42, 43) | rule of amendment 41; one KITTI test confirmation | 1.637 to 1.286 /min, recall unchanged, paired interval [−0.979, 0.000]; on A73 dev removes 0 invalid and 1 valid | PASS on the point estimate; not used |
| S3 under radar braking labels (44) | side benchmark | removes radar-true onsets faster than false (19 to 5 to 1 to 1) | descriptive |
| Teacher CLRNet ego lane as corridor (46) | excludes ≥ 50 % of invalid; keeps ≥ 90 % of valid threats | 39 % excluded; 53 % kept | FAIL |
| Camera self-calibration + IMU predicted path (47) | drops ≥ 30 % of invalid and 0 valid | every point drops ≥ 12 valid threats | NOT PASS |
| Autonomous search 48a-48d (48) | ≥ 19 of 62 invalid dropped, 0 of 36 valid lost; ≤ 4 iterations | best: 19 of 62 invalid, 1 of 36 lost | NOT PASS, stopped |
| S9 oncoming-left onset gate (49) | g1 fresh dev 0 valid lost; g2 KITTI recall not lower; g3 A73 test once, 0 lost | g1, g2 pass; g3: 2 valid threats lost on 0.67 h at 18-20 km/h | FAIL (g3) |
| ByteTrack association on labelled dev (50) | 0 valid removed, ≥ 1 invalid removed | bt 6 invalid / 5 valid removed; bt_k 8 / 10 | FAIL |
| S10 viewpoint gate (51) | 0 valid threats dropped on dev | 2-3 valid lost at every threshold | NOT PASS |
| S11 expansion ratio (52) | rule of amendment 49 on dev | loss-free only at ratio ≥ 3.0, which drops 1 of 62 invalid | NOT ADOPTED |
| S10v2 viewpoint classifier fine-tuned on 480 crops (55) | mean front precision ≥ 0.90 and ≥ old | 0.274 against 0.190 | FAIL |
| S13 range persistence (59) | LOSO score > 0; no segment loses ≥ 2 | 11.8 false /h; 23 of 87 lost; score −187 | FAIL |
| S14 standstill launch (59) | same | 23.5 false /h; 5 of 87 lost; score −42 | FAIL |
| S13 + S14 + S12 combined (59) | same | 10.4 false /h; 28 lost; score −233 | FAIL |
| E1 lateral speed dominated by ego yaw (60) | valid-threat median ≤ 0.5 m/s and −25 %; AUC +0.05 | AUC 0.789 raw, 0.782 compensated | NEGATIVE |
| S15 young-and-far track (61) | dev: 0 valid lost, ≥ 10 invalid removed | every grid point loses the same 2 valid threats | FAIL |
| KLT lateral motion inside the box (62) | AUC +0.05; coverage ≥ 50 of 62; valid-threat median ≤ 0.5 m/s | AUC 0.853 against 0.667; coverage 62 of 62; median 0.447 m/s | PASS (signal step only) |
| S16 miss-distance gate on KLT or box (63) | dev: 0 valid removed, ≥ 10 invalid removed | every half-width removes ≥ 13 of 36 valid threats | FAIL |
| Radar range and closing speed in CARLA (53) | false −50 %; threat miss ≤ 1 % | −43 % (7.25 to 4.14 /h); miss 81 % with and without radar | FAIL |
| Camera gates S9, S10, S11 in CARLA (54) | remove ≥ 50 % of 10 oncoming or adjacent false onsets, no more CCF misses | S9 removes 4 / 3 / 1, CCF misses rise 19 to 29 / 24 / 23; S10 removes 4 / 0 / 0; S11 0 | FAIL |
| Lane student fine-tuned on owner ego pairs (56a, 56b) | +10 points ego-pair match; G3 ≥ 0.8727; CULane F1 ≥ 0.7586 | +1.56 points (82.81 % against 81.25 %); G3 and F1 pass | FAIL |
| Lane fine-tune, early stop at seed 17 (57) | held-out CARLA oncoming or adjacent false −50 %; owner val; G3 and CULane | 50 to 46 (ratio 0.92); owner val 81.25 to 87.50 % | FAIL on (a) |
| Calibrated corridor H1 on the map-gate base (68) | LOSO score > 0, no segment loses ≥ 2 | 5 valid lost; score −52 / −40 (pessimistic / optimistic) | FAIL |
| S13-S16 re-run on the map-gate base (68) | same | 5 to 32 valid lost; scores −42 to −283 | FAIL |
| ETTC, constant relative acceleration (66a) | A73 level-1 false ≤ 28.83 /h; audible ≤ 10.72 /h | 56.46-67.88 /h; audible 16.13-16.47 /h; 78-82 of 87 caught | FAIL |
| CAMP three-tier inverse-TTC model (67) | CARLA G1 +0.15; A73 audible invalid ≤ 10.72 /h | G1 5 / 62; audible invalid 38.65 and 77.29 /h | FAIL |
| OSM lane count and traffic signals, S17u / S17s (69a) | LOSO score > 0 | lane count on 6 % of ways: 0 removed; signals: 0 removed, 5 lost | FAIL |
| Driver already braking, S18 / S4 (69b) | same | S18 removes 2, loses 1 (score −8); S4 0 and 0 | FAIL |
| Headway tier (69c) | A73 ≤ 6 /h; ≥ 80 % of CARLA braking-lead cases ≥ 1.2 s before impact | A73 2.01 /h; CARLA 0 of 24 (design flaw of the gate) | FAIL |
| Tailgating tier, confirmation on unseen data (70) | A73 ≤ 8 /h; ≥ 0.8 of tailgating collisions covered | A73 3.00 /h; 26 / 36 = 0.722 | FAIL |
| Brake-light classifier (69d) | F1 ≥ 0.90 on CARLA cars; ≥ 0.80 on A73 cars | 0.6074 and 0.2105 | FAIL |
| Rider height prior (73) | range error gate; A73 no harm, 0 valid lost | range passes; 1 valid lost; false 24.20 to 25.88 /h | FAIL (G2) |
| Imminent tier (64) | c1-c4 (Section 4.4.3) | c3 0.90 s against ≥ 1.0 s; c4 kappa 0.0 | FAIL |
| S12 map gate (59) | LOSO score > 0; no segment loses ≥ 2 | 6 invalid removed; 0 of 87 lost; score +6 | PASS offline; ABBA failed (Section 4.3.4) |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final]
