## 4.3 Why the phone warns falsely and what fixes it (RQ3)

The phone warns falsely mainly because vehicles that are not in the ego path fall inside the ego-lane polygon, and almost no registered fix removes them without also removing real warnings. One candidate, the offline map gate (S12), does so, by a small amount. This section gives the record, the cause, the candidate fixes with their fate, and the one positive result.

### 4.3.1 The question, the record and how to read it

RQ3 asks which context signals reduce false warnings without losing real threats. The evidence is the registered protocol file, which holds amendments 1 to 76 (it has no key for amendment 40, and amendment 39 appears only as addenda). Each amendment states its candidate, data, metric, gate and decision rule before its first number exists [src: docs/reports/app/app_fps_protocol_v1.json#amendment_75.registered]. Section 3.4 owns the method; only what is needed to read the tables follows.

An *onset* is the moment a lead's warning level rises from 0 to at least 1: level 1 is visual (TTC of at most 2.7 s), level 2 is audible (TTC of at most 1.5 s). On the A73 drives the owner labelled each onset on video with the IVBSS field-test definition [IVBSS-FOT]: *valid* when a vehicle is in the actual or intended forward path, *invalid* otherwise, plus a flag for whether a threat developed. There are 4 development segments (1.33 h) and 11 test segments (2.98 h, 87 valid-threat onsets). Candidates are selected by LOSO: a grid point is chosen on 10 test segments and scored on the held-out one, with score = invalid onsets removed − 10 × valid threats lost, required to be above 0, and no held-out segment may lose two or more valid threats. The factor 10 says that a lost real warning is ten times worse than a removed false one. A candidate that passes offline goes to an ABBA run on the phone. Differences use a paired bootstrap over segments, rates use exact Poisson intervals, and a difference is claimed only when its interval excludes 0 under both countings of unlabelled onsets (pessimistic: invalid; optimistic: neutral).

Two limits apply. All labelled data come from one phone, one driver, one city (Ho Chi Minh City) and daytime, and the owner labelled the development onsets and half of the comparison clusters. On the comparison clusters of Section 4.5, a second person labelled the other half and the owner reviewed it (review concordance on valid versus invalid, kappa 0.99) but not on the valid-threat flag (kappa 0.07), so every metric that uses the threat flag depends on the labeller [src: docs/reports/final_RP_data/a75_labels/agreement_75f.json]. CARLA results are simulation: they bound what the pipeline can do and do not validate it as a collision-avoidance product.

Most keys end in FAIL or in a recorded negative. Five carry PASS in the categorised record, and only two changed an app default: the geo_hold lead (after a passed ABBA) and S12 (after a failed ABBA, Section 4.3.4). Table 4.3.1 in Section 4.3.3 indexes every candidate; Appendix C holds the detail.

### 4.3.2 Where false warnings come from

False warnings come from vehicles in other lanes that the lane model places inside the ego path. A phone-versus-PC gap exists but is not the main cause.

The first target was KITTI. On 16 phone clips the shipped stack gave 1.637 false warnings per minute at recall 0.709 against a registered target of at most 1.0; with the on40 gate off the same clips gave 2.69 per minute [src: docs/reports/app/app_fps_protocol_v1.json#amendment_16.finding]. The PC pipeline gave 0.935 per minute, the PC with the phone detector 1.403 and the phone 1.637, so, in this ladder, the detector accounts for about 0.47 per minute and the rest of the phone path for about 0.23; a later attribution (amendment 28) splits the rest differently, see Section 4.2 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_27.result]. No single stage explains the gap, and none of the nine KITTI candidates in Table 4.3.1 reached the target. KITTI is also not the road the app is meant for, so the work moved to A73 drives with owner labels.

On three of the four development segments (1.0 h of the 1.33 h) the owner labelled 107 onsets, of which 62 were invalid; in the city segment 100056 alone, 53 of 82 onsets in 20 minutes were invalid [src: docs/reports/app/app_fps_protocol_v1.json#amendment_45.rate]. On the 11 test segments S0 (the stack without the map gate, Section 3.2) gives 26.21 false level-1 onsets per hour (Poisson 95 % CI 20.72 to 32.71). For scale, the PC pipeline on comma2k19 (3.12 h, radar labels, a different label definition) gave 5.12 per hour [2.93, 8.32].

The owner grouped the 62 invalid onsets (Figure 4.3.1): 66 % were oncoming vehicles or vehicles beyond a median strip, 27 % vehicles in a side lane or on the road edge, 6 % cut-ins or the ego changing lane. In 94 % the vehicle belonged to another lane but lay inside the ego-lane polygon of the student lane model, mostly on city roads [src: docs/reports/app/app_fps_protocol_v1.json#amendment_45.reading]. In 46 of the 62 (74 %) a painted line separates the lead from the ego path [src: docs/reports/app/app_fps_protocol_v1.json#amendment_56.step0_result.invalid_62]. The image therefore holds the information needed to exclude them; the lane model does not use it. S12 (Section 4.3.4) acts only on divided roads, which is why it removes few invalid onsets on the test segments: most invalid onsets lie on undivided city roads.

![Figure 4.3.1. Where do invalid onsets come from? Owner grouping of the 62 invalid onsets on the three labelled A73 development segments (1.0 h).](charts/fig_rootcause.png)

Source: owner error analysis [src: docs/reports/app/fcw_false_warning_v37.md#L24].

A single feature cannot replace the lane. Ignoring leads beyond 30 m removes 32 of 62 invalid onsets and 1 of 36 valid threats; ignoring lateral offsets above 1.5 m removes 55 invalid and 21 valid [src: docs/reports/app/app_fps_protocol_v1.json#amendment_45.candidate_rules_vs_labels]. Camera range, TTC and lateral position are too noisy at onset: one valid threat had a range of 28.6 m and a TTC of 1.2 s while the ego drove at 8.2 m/s.

### 4.3.3 Candidate fixes and their fate

Of 43 registered candidate rows, only S12 lowered false onsets with 0 valid threats lost on the test segments. Every rule that relied on camera quantities alone, without the map, failed its offline gate on the A73 data (one KITTI rule, S6, passed on its point estimate and was not used). Fourteen of the rows were scored on the 11 test segments (S9 in amendment 49; S13, S14, their combination and S12 in 59; the map-gate base re-runs in 68; ETTC in 66a; CAMP in 67; OSM lane count and signals in 69a; driver braking in 69b; headway in 69c; tailgating in 70; the rider prior in 73); the others were scored on KITTI, the development segments or CARLA. This count is read from the Result column of the table, and several rows bundle more than one rule. Table 4.3.1 lists all of them in five families: KITTI rules, A73 suppressors, onset gates and signals, lane and calibration, and earlier warning with new signals.

**Table 4.3.1.** Which candidate fixes passed their registered gate?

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

Source: protocol keys per row in Appendix C [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final].

Figure 4.3.2 puts the candidates on one plane. On the test segments, apart from S12, none lies on the positive side of the score = 0 line: the gates with the largest removal (range persistence, miss distance) lose 23 to 32 of 87 valid threats.

![Figure 4.3.2. Does any candidate remove invalid onsets without losing valid threats? Invalid onsets removed against valid threats lost on the 11 A73 test segments; the line is score = 0.](charts/fig_tradeoff.png)

Source: LOSO results of the candidates scored on the test segments [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.pessimistic_level1].

Three failures are instructive. First, development results do not transfer. The ego-speed suppressor looked good on KITTI development data (0.412 false per minute at unchanged recall) and on the test sequences recall fell from 0.823 to 0.344 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_41.result.test_confirmation]. The oncoming-left onset gate was selected on 62 invalid and 36 valid-threat onsets, passed a fresh development check and the KITTI check, and then lost two valid threats on the first A73 test segments, at 18 to 20 km/h ego speed: at low speed a threat in the path with a noisy 1 s range slope can exceed the ego speed plus 9 m/s [src: docs/reports/app/app_fps_protocol_v1.json#amendment_49.g3_partial.reading]. A development set of 36 valid threats cannot certify a zero-loss gate; the first test segments exposed the loss. The same 11 test segments were then scored for several later candidates (S12 to S14, ETTC, CAMP, the rider prior), so the test set is reused and the best of the candidates is optimistic.

Second, a learned viewpoint does not help. The gates tried to recognise an oncoming car by its appearance. They fail because genuine oncoming threats are also front-view cars on the left: the development set loses two to three valid threats at every probability threshold, and fine-tuning the classifier on 480 owner-labelled crops raised mean front precision only from 0.190 to 0.274 against a gate of 0.90 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_55.result_A.gate_A]. A cleaner signal is not enough either. Optical flow inside the box separated invalid from threat onsets more clearly than the box centre (AUC 0.853 against 0.667, coverage 62 of 62), yet the direction-aware gate built on it removed at least 13 of 36 valid threats at every half-width [src: docs/reports/app/app_fps_protocol_v1.json#amendment_63.result_stage1.verdict].

Third, nothing improves the map gate. On the map-gate base the calibrated corridor, the range, standstill and young-track gates, the miss-distance gate and both earlier-warning rules all fail under the pessimistic and the optimistic counting of 272 unlabelled clusters, so labelling them was unnecessary: a label cannot restore a lost valid threat [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_offline.labels_decision]. The pattern across the table is stable. A rule that removes many invalid onsets also removes real threats, because range, closing speed and lateral position are noisiest exactly at the onset. The lane-model attempts are in Section 4.3.5.

### 4.3.4 The one positive result: the map gate S12

S12 is the only candidate that lowered false onsets without losing a valid threat, and the only one conditioned on a map rather than on image features alone (it still uses the lead's closing and lateral speed from the camera). It uses an offline OpenStreetMap extract. The phone's 1 Hz GPS is matched to the nearest highway way within 15 m and 30 degrees of heading. A road is *divided* if it is a one-way way with a parallel opposite one-way way within 40 m. S12 blocks a new onset when the road is divided, the lead's 1 s closing speed exceeds the ego speed plus a margin m, and its lateral speed is below 0.5 m/s [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.S12_osm_divided]. A vehicle on the other carriageway cannot enter the ego path, so a warning on it is invalid. The map table covers the Ho Chi Minh City area; outside it, or without GPS, S12 never blocks [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:40-45].

**Table 4.3.2.** Does the map gate lower false warnings without losing valid threats?

| Quantity (A73) | S0 | S12 | S12 − S0 (paired bootstrap 95 %) |
|---|---|---|---|
| False level ≥ 1 per hour, 11 test segments (Poisson 95 %) | 26.21 [20.72, 32.71] | 24.20 [18.93, 30.47] | −2.02 [−3.84, −0.42] |
| False audible per hour, 11 test segments | 9.75 [6.53, 14.0] | 8.40 [5.44, 12.4] | −1.34 [−2.87, 0.0] |
| Valid threats lost, of 87 | 0 | 0 | 0 [0.0, 0.0] |
| Invalid onsets, of 78 for S0 | 78 | 72 | 6 removed; LOSO score +6; margin m = 2 chosen in 11 of 11 folds (so the leave-one-segment-out check covers only the choice of m; the other S12 parameters were not re-tuned or varied) |
| Alarm PPV, level ≥ 1 (Wilson 95 %) | 0.527 [0.45, 0.60] | 0.547 [0.47, 0.62] | not tested |
| ABBA, segment 084053, false onsets per run | A: 7.5 | B: 8.0 | gate failed; the two A runs differ (4 and 11) |
| ABBA, real threats caught per run | A: 2.0 | B: 1.5 | gate failed; first B run had 0 blocks and still lost one |

Source: S0 is counted as in amendment 58 (26.2 per hour), not as in the 26.9 per hour of the A73 comparison of Section 4.5 [src: docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.result.b_poisson].

The reduction is small: 6 of 78 invalid onsets. The level-1 interval excludes 0, but its upper bound lies 0.42 from 0, so we call the reduction borderline. The audible reduction reaches 0 and is not conclusive. About half of all warnings are valid (PPV 0.53 to 0.55). On comma2k19 S12 is off because the extract covers Vietnam only; a descriptive run with a California extract removed no onset (35 onsets, 5.12 false per hour before and after), as registered, because the remaining false onsets are not oncoming traffic [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.addendum_59c_s12_comma2k19.result.reading]. The competitors in the same LOSO run lowered the false rate further and failed on losses: the range-persistence gate to 11.8 per hour with 23 of 87 valid threats lost, the standstill-launch gate to 23.5 per hour with 5 lost, and their combination with S12 to 10.4 per hour with 28 lost [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final].

The device test did not confirm the effect. The Kotlin port passed parity (246 of 246 gate decisions and 22 of 22 blocks identical on 11 phone runs). The ABBA ran on one segment: battery (at most 34.7 °C) and frame rate (B/A 0.992) passed, the outcome gates failed (Table 4.3.2), and the raw runs show why. The run-to-run variation of the live app exceeds the effect of S12, which blocks 0 to 6 onsets per 20 minutes [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.step7_abba_result.reading]. The registered decision was no default change. No gate was relaxed after its result was seen, with one disclosed exception: S12 was made the app default although its ABBA run failed, by owner decision (amendment 59). No A/B video was made, and the protocol records the override [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.default_change_s12.deviation]. The default therefore rests on the offline LOSO result, which is borderline, and on a disclosed owner decision, not on a passed device gate.

### 4.3.5 Lane model and simulator parity

The lane model is the lever, but neither a fine-tuned lane student nor CARLA produced a fix. Rows for these steps are in Table 4.3.1.

CARLA reproduces the failure only with the deployed student. With CLRNet lanes the frames give 20 false onsets (20.7 per hour); with the student on the same frames, 267 (276.5 per hour) [src: docs/reports/app/app_fps_protocol_v1.json#amendment_56.step1_result.camera_student]. An earlier CARLA run had no lane model at all, only a geometric corridor. Adding radar range and closing speed cut false warnings by 43 % (7.25 to 4.14 per hour) against a gate of 50 %, and the miss rate stayed at 81 % with and without radar. The lead was chosen a median 2.05 s after the ground truth turned dangerous, so the bottleneck is path prediction, not range. The absolute miss rate is inflated by a ground truth that extrapolates constant velocity for 3 s, so only relative comparison is valid [src: docs/reports/app/carla_radar_tradeoff_v53.md#L6-L8]. No camera gate removed half of the oncoming or adjacent false onsets without more missed crossing-car warnings.

Two fine-tunes of the student on owner-labelled ego pairs failed. The first raised the owner-validation ego-pair match by 1.56 points (82.81 % against 81.25 %) against a gate of +10 points. The gate was underpowered: 64 validation frames, one frame equals 1.56 points, and 5 of the 12 baseline mismatches were frames the owner accepted. The protocol records this after the result and leaves the verdict unchanged [src: docs/reports/app/app_fps_protocol_v1.json#amendment_56.result_56a.gate_design_note]. The second raised the A73 match to 87.50 % without moving the oncoming false onsets on unseen CARLA maps (50 to 46, ratio 0.92) [src: docs/reports/app/app_fps_protocol_v1.json#amendment_57.result_early_stop.reading].

Replays need the lane model. A lane-free Python mirror of the lead selection reproduced only 0.563 of the app's lead rows; the lane-aware mirror matched 0.99983 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.addendum_68a.finding]. In CARLA, S12 never fires (no GPS, no map), so the onsets with and without it are identical in 336 of 336 episodes; CARLA therefore says nothing about S12 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.result_carla.result].

One input to the polygon test is range, and two-wheeler range is biased far (Section 4.4.1). The detector labels the two-wheeler lead as "rider" in 97 % of CARLA rows, and that class used the KITTI Cyclist height prior of 1.761 m, which includes the bicycle, while the BDD-trained detector boxes only the person. The one-change test gave the class its own prior, calibrated on real KITTI Cyclist matches (Table 4.3.3).

**Table 4.3.3.** Does a rider-specific height prior reduce the range bias without harming A73 warnings?

| Gate | Rule | Result | Verdict |
|---|---|---|---|
| Calibration | KITTI Tracking Cyclist matches | 425 matches in 6 sequences; H_rider = 1.504 m (bootstrap 95 % [1.41, 1.59]); old 1.761 m prior gave +17 % median range error | descriptive |
| G1 range | median signed range error of rider rows minus car rows ≤ 0.10 in the < 10 m and 10-20 m bins | < 10 m: 0.312 to 0.055; 10-20 m: 0.290 to 0.088; 20-40 m: 0.313 to 0.124 (descriptive) | PASS |
| G2 no harm on A73 | false level ≥ 1 and audible ≤ 1.10 × base; 0 valid lost | false level ≥ 1 24.20 to 25.88 /h; audible 8.40 to 8.74 /h; 1 valid threat lost (segment 132657); +5 false onsets | FAIL |
| Control | identity rewrite, scale 1.0 | reproduces the base exactly | the loss is caused by the prior |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.G2_no_harm_A73].

The prior is not used. A correct, shorter rider range lets more rider tracks inside the on40 gate and lowers the S12 closing estimate, because both scale with range. Range-based gates tuned on the biased range would need retuning, which is a new registration [src: docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.reading].

> **Findings.** (RQ3)
> - Most false warnings are vehicles in other lanes inside the ego-lane polygon: 94 % of 62 labelled invalid onsets, and 46 of 62 have a painted line between lead and ego path.
> - Of 43 registered candidates, only the map gate S12 passed its gate (score +6; 6 of 78 invalid onsets removed, 0 of 87 valid threats lost; the 95 % upper bound of the loss rate is about 3.4 %, and the 87 rest on a threat flag with low agreement between labellers). The 6 removals against 0 added give an exact sign test p = 0.03 if the onsets were independent, which they are not, and no correction for the many candidates is applied; one valid threat reclassified as lost would turn the score to −4. A post-hoc bootstrap gives −2.02 [−3.84, −0.42] false level-1 onsets per hour, a borderline effect, as the best of the 14 rows of Table 4.3.1 (of 43) scored on the reused test segments. The audible effect is inconclusive and the ABBA run failed, so the app default rests on an owner decision.
> - The registered targets are missed: 24.2 false warnings per hour on the A73 against at most 1 (A1) and 1.637 per minute on the phone KITTI replay against at most 1.0 (K1).
> - Rules built on range, TTC, lateral position, viewpoint or driver reaction failed because these quantities are noisiest at onset, and zero-loss gates tuned on 36 development threats did not transfer to the test segments.

## 4.4 Limits of warning time and closed-loop simulation (RQ2)

The remaining limit is the warning threshold more than perception. Even an oracle that knows the true TTC warns too late for the NHTSA lines at the app thresholds, warning earlier costs false warnings the rules cannot afford, and a closed-loop simulation avoids rear-end crashes only with a threshold the false-warning gate does not accept.

### 4.4.1 Does the warning arrive in time?

The app pipeline was replayed in CARLA with the ego not braking. Of 336 planned episodes, 324 were valid and all ended in a crash; 123 were warnable. The registered gates asked for an audible lead of at least 1.2 s and a level-1 lead of at least 2.0 s in 80 % of warnable episodes, and an avoided share of at least 70 % when the ego brakes 1.2 s after the audible onset. All three failed (0 of 123), on the PC replay and on the phone (Appendix C). An oracle with the same thresholds and the true TTC gives a median lead of only 1.4 s (level 1) and 1.0 s (audible) for a hard-braking lead, so the gate tests the threshold design as much as perception [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_pc.oracle_reference].

The NHTSA NCAP audit then asked the question directly. Three NCAP FCW scenarios were run in CARLA at 72.4 km/h, 7 trials each (7 daytime weather presets), ego not braking. The NHTSA lines [NHTSA-NCAP] are TTC of 2.1 s (stopped lead), 2.0 s (slower lead) and 2.4 s (decelerating lead); a scenario passes when at least 5 of 7 trials meet the line with the audible warning. The expected FAIL was written before the numbers [src: docs/reports/app/app_fps_protocol_v1.json#amendment_71.expectation_stated_before]. Every scenario failed, 0 of 7 each (Table 4.4.1). The audible warning fires about 1 s before impact, half of the line. For the stopped lead even level 1 comes at 1.31 s, because the on40 gate caps the earliest warning at 40 m divided by 20.1 m/s, about 2.0 s, and the far-range estimate adds delay. The gate that removed false warnings in Section 4.3 caps warning time at highway speed.

**Table 4.4.1.** Where is warning time lost against the NHTSA NCAP lines?

| Item | NHTSA line | Audible: trials passing; median true TTC at onset [range] | Level 1: trials passing; median |
|---|---|---|---|
| NCAP stopped lead (amendment 71) | 2.1 s | 0 / 7; 1.07 s [1.02, 1.13] | 0 / 7; 1.31 s |
| NCAP slower lead | 2.0 s | 0 / 7; 1.01 s [0.93, 1.47] | 5 / 7; 2.22 s |
| NCAP decelerating lead | 2.4 s | 0 / 7; 0.88 s [0.85, 0.99] | 1 / 7; 1.82 s |
| Ladder, oracle R2, n = 31 collisions (72) | 2.4 s | median lead 1.0 s | median lead 1.4 s |
| Ladder, app R0, n = 31 | 2.4 s | median lead 0.0 s | median lead 0.0 s |
| Loss d_rule / d_perc / d_est, pooled | against 2.4 s | 1.4 s / 0.6 s / 0.0 s | not applicable |
| Loss d_perc, cars (n = 15) / two-wheelers (n = 16) | against 2.4 s | 0.0 s / 1.0 s | not applicable |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.pooled_median_components_s].

An oracle ladder then splits the audible shortfall on the 31 warnable valid collisions into threshold design (d_rule), perception, meaning detection, lead selection and range (d_perc), and TTC estimation with hysteresis (d_est). The registered hypothesis was that the threshold design is the largest component, supported only if the bootstrap interval of its difference to each other component excludes 0. It is supported: the difference to perception has median 0.8 s [0.4, 1.4] and to estimation 1.4 s [1.2, 1.4] [src: docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.H72]. Threshold design is the largest loss and perception the second; the pooled median loss of estimation is 0.0 s, and 0.3 s for cars. That the threshold is the largest loss follows from a 1.5 s audible threshold against NHTSA lines of 2.0 to 2.4 s and was expected when the rule was registered; the informative result is the perception loss, 1.0 s for two-wheelers against 0.0 s for cars. For two-wheelers the app's lead is never within 30 % of the true gap at the audible moment, because monocular range of a narrow two-wheeler is biased far: +73 % below 10 m, +39 % at 10 to 20 m and +30 % at 20 to 40 m, against +35 %, +12 % and −2 % for cars [src: docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.range_error_median_signed_rel].

![Figure 4.4.1. How much warning time does each stage lose? Median audible lead of the oracle, the oracle with perception and the app, against the NHTSA lines.](charts/fig_ncap.png)

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.pooled_median_lead_s].

### 4.4.2 Warning earlier: ETTC and CAMP

Because the threshold is the largest loss, two registered attempts tried to warn earlier. ETTC is the TTC under constant relative acceleration, with the slope of the TTC over the last 0.5 or 1.0 s as derivative. CAMP is the three-state inverse-TTC model of Kiefer et al. [Kiefer2003], ported with its published parameters. Both failed on the A73. ETTC raised false level-1 onsets to 56.5 to 67.9 per hour against a limit of 28.83 and caught 78 to 82 of 87 valid threats, because the derivative of a monocular TTC is too noisy [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.result.66a]. CAMP lifted the median audible lead on a hard-braking lead from 0.65 to 1.3 s, but alerted at about 59 m for a stopped lead at 50 km/h and gave 38.65 to 77.29 audible false onsets per hour against a limit of 10.72 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.result.carla]. Its parameters come from a US closed-course study with passenger cars and were not refitted. An earlier warning costs false warnings that the rules cannot afford.

### 4.4.3 The imminent tier and its failed gate

The A73 drives hold about 30 valid-threat onsets per hour, against 0.15 to 0.2 FCW alerts per hour in the IVBSS light-vehicle trial. The registered answer was two tiers: an advisory tier (visual, the current rule) and a stricter imminent tier (audible). The owner relabelled all valid-threat onsets as imminent (without a driver reaction within about 2 s a collision or a hard brake would be needed) or advisory, with the earlier label and the system level hidden: 5 imminent and 123 advisory of 128 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.labels]. Four gates were registered. Two were met: every imminent threat was caught (1 of 1 on the test segments) and the audible false rate was 9.75 per hour [6.53, 14.00], below the limit of 13.1. Two were not met: the median TTC at the audible onset of caught imminent threats was 0.90 s against at least 1.0 s, and intra-rater kappa on a 20 % relabel was 0.0 against at least 0.6. The kappa is 0 because the retest sample held a single imminent threat, which the owner relabelled as advisory (raw agreement 0.962, n = 26) [src: docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.retest]. Imminent threats are too rare for either the rule selection or the kappa test to be powered, so no claim about imminent warnings on real roads is possible. The prototype ships both tiers with the failed gate disclosed in the app footer, and no threshold changes with the tier [src: docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.disclosed].

### 4.4.4 Closed-loop collision avoidance in CARLA

In the closed loop the ego brakes on the warning, so the question is whether the warning-and-brake loop avoids the crash. This study has its own protocol (version 2.1) and a rule frozen from the first run: a box-scale TTC below 3.5 s for 2 frames, no range gate, lead taken from the lane and a strict corridor. It is not the 2.7 s and 1.5 s rule of the app, and it runs on the PC pipeline, in simulation. Each episode runs twice; in pass 2 the ego brakes at full command 1.2 s after the first warning (a fixed reaction time). An episode is avoided when it braked and did not collide. The primary gate asks for an avoidance rate of at least 0.80 on rear-end cases at or below 50 km/h with a Clopper-Pearson lower bound of at least 0.70; a second gate asks for at most 1.0 false warning per 10 minutes. Each test set is captured once and scored once [src: offrepo:crash_protocol_v2.json#success]. A first version in Town04 failed its gates and is in Appendix C. The v2 protocol (its amendment 3) moved the highway tests to straight Town13 segments after Town06 gave spurious terrain collisions.

The first scored run gave 0 of 22 avoided. The cause was a defect in the capture code: in pass 2 the ego's constant-velocity controller was disabled only during warm-up, so it kept holding the speed and overwrote the brake command (median deceleration about 0.58 m/s²). The fix always disables it when a brake schedule is set. It changes the capture, not the rule under test, and it was found after seeing a failed result, which we state here [src: offrepo:cv21d_summary.json#REAR_le50]. After the fix the same 22 rear-end episodes gave 22 of 22 avoided (lower bound 0.846), and all 34 highway pass-2 episodes were avoided, with a median deceleration of 6.52 m/s². The primary gate is met under its registered criterion (Table 4.4.2).

**Table 4.4.2.** Does a warning-and-brake loop avoid rear-end crashes with an acceptable false-warning rate?

| Variant (protocol v2.1, Town13) | Rear-end ≤ 50 km/h avoided | Avoidance rate (Clopper-Pearson lower bound) | False per 10 min [95 % CI] | Gate |
|---|---|---|---|---|
| cv21c, first capture (controller defect) | 0 / 22 | 0.0 | 1.41 [0.73, 2.46] | FAIL |
| cv21d, frozen rule E4 | 22 / 22 | 1.0 (0.846) | 1.41 [0.73, 2.46] | avoidance met; false-warning gate not met |
| cv21d, E4 + 30 m lead-range gate R30 (post hoc) | 22 / 22 | 1.0 (0.846) | 0.938 [0.405, 1.848] | PASS, with R30 chosen post hoc |
| R30 tune half / hold-out half (10 + 10 episodes) | not applicable | not applicable | 1.641 / 0.234 [0.006, 1.306] | not independent |

Source: [src: offrepo:cv21d_summary.json#gate].

The frozen rule gives 1.41 false warnings per 10 minutes (12 onsets in 85.3 min, pooled over Town13 because the other town captures failed), above the limit of 1.0; 11 of the 12 were in the following scenario. A single added gate on the lead range of 30 m takes the rate to 0.938, and only then does the summary read PASS. The 30 m was chosen as the smallest change that brings the rate below 1.0, after the 1.41 was known and on the same 20 episodes. It is therefore a post-hoc amendment candidate and not a pre-registered result; the protocol file was not edited. A split of the episodes into 10 and 10 shows how little the number bears: 1.641 per 10 minutes on the half used for choosing and 0.234 on the other half (1 onset), which is not independent because the split came after the choice [src: offrepo:p1_fa_holdout_E4R30.json#holdout_E4_R30]. The closed-loop gate therefore reads: avoidance met under the frozen rule, false warnings met only under a rule chosen after the first look, in one map. It does not show that A73 false warnings are solved; the app carries a range gate of the same kind (the on40 gate), whose cost in warning time is in Section 4.4.1.

![Figure 4.4.2. Does the closed loop avoid collisions, and at what false-warning rate? Avoidance rate with lower bound and false warnings per 10 minutes against the limit of 1.0, by variant.](charts/fig_carla.png)

Source: [src: docs/reports/final/capstone_drafts/charts/data_carla.csv#L1-L9].

Pedestrians cannot be claimed. The three pedestrian maps have the validity verdict SET_TECH_FAIL (invalid fractions 0.208, 0.25 and 0.208) because of an impact-point error at 40 km/h, and the full set was not re-captured after a fix. The lead warning on pedestrian episodes is almost always absent, and the median true TTC at the warning is below 1.2 s [src: offrepo:cv21d_summary.json#P4_PED_status]. The limits are those of the protocol: simulated imagery, one ego vehicle model, scripted actors, a fixed reaction time whose citation could not be verified, a pooled false-warning set of 85.3 min on one map, and a rule evaluated on the PC pipeline and not on the phone.

> **Findings.** (RQ2)
> - The threshold design is the largest loss of warning time: 0 of 7 trials pass in each NCAP scenario, and an oracle with the true TTC loses 1.4 s to the threshold, against 0.6 s to perception and 0.0 s to estimation.
> - Earlier warning with the same sensors costs false warnings that the rules cannot afford: ETTC and CAMP failed their A73 gates, and the imminent tier failed its gates on timing and rater agreement, with only 5 imminent threats in 128.
> - In simulation a 3.5 s threshold avoids 22 of 22 rear-end crashes up to 50 km/h (lower bound 0.846), but its false-warning rate is 1.41 per 10 minutes under the frozen rule (0.938 only after a post-hoc gate), and pedestrians are not claimable. The episodes were captured again after the first scored run failed on a capture defect, and the rule tested is the 3.5 s threshold of the PC pipeline, not the app's rule.
