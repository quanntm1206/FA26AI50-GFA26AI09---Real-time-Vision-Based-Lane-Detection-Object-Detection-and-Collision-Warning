# Appendix D. Terms, names and known discrepancies

## D.1 Names used in the body

Table D.1. Which internal names appear in the body, and what do they mean?

| Name | Meaning |
|---|---|
| Distance and TTC names | report name = module name: B1 = D0, V2-M = D1, FUc = D2 with the ground cue, LS-5 = T1, EKF-h = T2, T3 = T2 plus the KLT scale cue; L1, L2 (learned heads), OX-M, OX-S and T-M (learned TTC cues) are research rungs outside the app |
| Local labels | G1-G4, A1/A2, B1/B2, L1/L2, R0-R30 and V1/V2 name different things in different sections (gates, runs, rungs, levels, ablation rows); each section defines its own |
| S0 / shipped stack | range v2m, TTC ekf_h, on40 gate and geo_hold lead selection, without a map gate |
| S12 / map gate | offline OpenStreetMap divided-road gate that suppresses onsets on vehicles across a median |
| on40 gate | leads farther than 40 m are ignored |
| v2m | range from the vehicle-size prior and the image height of the box (V2-M) |
| ekf_h | extended Kalman filter on the log image height, which gives TTC |
| geo_hold | lead selection inside the ego-lane polygon with a hold on the previous lead |
| D-d | the phone detector (D-b recipe plus A73 fold-A labels), TFLite fp16 544x960 |
| tier A / tier B | a system run with its own warning rule / with its detections fed into our rule |
| LOSO / ABBA | leave-one-segment-out selection / on-device test in order A1, B1, B2, A2 |
| OURS, OURS_PC, NAIVE | the shipped pipeline replayed from phone runs / its PC replay in the tier B path / the raw box-scale TTC baseline |
| V1, V2 | ablation variants: OURS phone runs with the corridor lead / OURS_PC runs with the geo_hold lead |

## D.2 Glossary

Table D.2. What do the other terms of the report mean?

| Term | Definition |
|---|---|
| a13d2 | UFLDv2 student after amendment 13 (ignore-rule pseudo-labels) |
| A73 | Samsung Galaxy A73 (SM-A736B), the single target phone: Snapdragon 778G SM7325, Adreno 642L GPU, Hexagon 770 HTP v68 |
| ABBA | On-device test with run order A, B, B, A (A = default, B = candidate) to spread drift and heat over both arms |
| adaptive (schedule) | Detector keyframes: every 3rd frame without a lead, every 2nd with a lead, every frame when TTC at most 4.0 s or range at most 15 m |
| addenda 75a to 75f | Later registrations under amendment 75: onset-counting fix (75a), labelling by a random prefix of clusters (75b), Lyne-ADAS on the phone (75c), nuisance flag and strict PPV (75d), owner review of the second labeller (75e), import of the review and agreement (75f) |
| ADVISORY / IMMINENT / TAILGATE | Alert tiers: level 1 (yellow, chime) / level 2 (flashing red, pulse burst) / headway tier (visual only, off by default) |
| amendment 75 | Registered protocol amendment that defines the comparison of OURS with open-source ADAS projects |
| amendment N | key `amendment_N` of the registered protocol app_fps_protocol_v1.json; a dated, self-registered extension |
| Amendment N | A written change to `app_fps_protocol_v1.json`, registered with its gate before the run it governs |
| AP7 | pooled AP50 over 7 classes on A73, conf >= 0.25, IoU 0.5, remap on |
| B12 | S0 + S12 with m = 2; replay base of amendments 68-73 |
| ByteTrack | Two-stage score-matching tracker with a Kalman model; PC tracker and phone candidate (not adopted) |
| C13 to C16 | line-type classifier versions; C16 = shipped |
| CAMP | 3-tier inverse-TTC FCW model of Kiefer et al., arms C0 / C1 (amendment 67) |
| CCRs, CCRm, CCRb, MOTO | car-to-car rear stationary / moving / braking, and motorcycle lead, scenario codes of the crash study |
| claims rule | "X better than Y" only if the paired bootstrap 95 % interval (10,000 resamples, seed 75) excludes 0 |
| comma2k19 | Public driving dataset with radar; Chunk_1, 188 one-minute segments used as a radar-label side benchmark |
| CULane F1 | Official lane F1 (IoU 0.5, width 30) |
| cv21c / cv21d | first scored v2.1 run (capture defect) / run after the fix of commit 87ce7f4 |
| D-b / D-d | YOLO11n phone detectors (E5): D-b on BDD100K; D-d also on A73 fold A frames repeated 10 times; D-d is shipped |
| D-b, D-d | phone detector YOLO11n (BDD RFS); D-d adds A73 fold A labels |
| D-d, v2m, ekf_h, on40, geo_hold, S12 | Components of the shipped pipeline (detector, range, TTC filter, range and closing gate, lead selection, onset gate) |
| D1 | PC detector: YOLOv8s fine-tuned at 960 with repeat-factor sampling; teacher of the phone models |
| D1, D4, D4-7c, R1, R5 | detector chain: D1 = YOLOv8s at 960 + RFS; D4 = A73 fine-tune (10 classes); D4-7c = seven classes; R1 = D4-7c recipe at 1280; R5 = drop pedestrian + bicycle |
| det_rate | Detections per second over minutes 5-20; gate of at least 5 |
| E1 | integrated-pipeline KITTI study of the ego corridor |
| E4 | closed-loop rule: box-scale TTC < 3.5 s for 2 frames, no range gate, lead lane + strict corridor |
| E5 | Experiment that trained four nano phone detectors with the D1 recipe |
| ekf_h / EKF-h | extended Kalman filter on [ln scale, 1/TTC] per track |
| ETTC | TTC under constant relative acceleration (amendment 66a) |
| F0 ... F13 | Frame-rate campaign variants (F0 = CLRNet on CPU baseline; F11 = lane on HTP; F12 = thermal policy app_v9; F13 = smoother v2 + lane spacing by speed, the shipped base) |
| F11U | F11 with the thermal cap removed (ceiling, 1 run, report only) |
| false per hour | Radar-false (or owner-invalid) onsets divided by exposure hours, exact Poisson 95 % interval |
| FCW | forward collision warning |
| fold A / fold B | two session-group folds of the 597 A73 and dashcam eval frames |
| Fold A / fold B | Two halves of the human-labelled A73 frames; D-d trains on A, is evaluated on B |
| fp16 | 16-bit floating point export of the detector (TFLite fp16, GPU delegate with precision loss allowed) |
| FUc, L1, L2, T3, D5 | distance cue fusion; learned residual head; camera-invariant head; EKF-h plus KLT scale cue; v13 road-plane + size distance method |
| G1 (parity) | Lane parity gate, phone against PC replica, at least 0.95; "tolerant" version in amendment 1c |
| G1, G2, G3 (CARLA) | audible lead >= 1.2 s, level-1 lead >= 2.0 s, pass-2 avoided >= 70 % (amendment 65) |
| G3 | Lane-event agreement with the CLRNet reference (events), or per-frame agree rate (G3_frame) |
| G3 (phone) | share of frames where phone ego lanes agree with CLRNet |
| geo_hold | Lead selection: lane polygon first, flat-road geometric corridor ( |
| GMC | camera-motion compensation in BoT-SORT |
| GridSample | Sampling op in CLRNet's refinement head; fed by coordinate arithmetic that int8 destroyed |
| GT1, GT3c, GT4, GT4w2, GT4s | A73 object truth versions (human review; + agent verdicts; + W2 verdicts; sure-only) |
| H1 | calibrated corridor (camera self-calibration for the lead selection), amendment 68 |
| H_rider | own height prior of the class "rider" (1.504 m, amendment 73) |
| headway tier (tailgating) | visual tier when range / ego speed <= 0.8 s, speed > 30 km/h, held >= 1.0 s (amendment 70) |
| Hexagon HTP | Qualcomm Hexagon Tensor Processor; runs the lane student through ONNX Runtime QNN |
| imminent / advisory tier | audible stricter tier / visual tier; owner tier labels of amendment 64 |
| INT-01, RT-01, TRK-01 | registered gates: parallel pipeline fps, detector latency, tracking |
| IVBSS | Integrated Vehicle-Based Safety Systems field test; its FCW definition is the owner-label standard for a valid threat; its alert pulse pattern is the model for the imminent sound |
| IVBSS owner labels | warning onsets judged valid or invalid by one person on video using the IVBSS definition (vehicle on actual or intended path) |
| KITTI ladder | Descriptive comparison on 16 KITTI clips that swaps one pipeline part at a time from PC to phone (amendments 27, 28) |
| KLT | Kanade-Lucas-Tomasi optical flow inside the lead box, used as a lateral-motion signal (amendment 62) |
| L3 / R1 / G5 | Campaign gates: no CRITICAL thermal sample (L3); lane results per second at least 1.16 (R1); lane backend is the HTP on every run (G5) |
| lane_every = speed | Lane model runs once per about 3 m of travel (2-8 frames) |
| LaneCleaner / LaneSmoother | Post-processing of the live lanes (drop sideways excursions; EMA smoothing) |
| LBRAKE, REVEAL, CUTIN, PED | CARLA families of amendment 65: lead hard brake, cut-out reveal, cut-in, pedestrian |
| level 1 / level 2 (audible) | visual warning at TTC <= 2.7 s / audible warning at TTC <= 1.5 s |
| level 1, level 2 | Caution and imminent warning levels (OURS thresholds 2.7 s and 1.5 s TTC) |
| LiteRT / TFLite | On-device runtime and model format used for the detector (GPU delegate); names as used in the app and protocol |
| LOSO | Leave-one-segment-out selection of a parameter over the 11 owner-labelled A73 segments |
| LS-5 | least-squares fit of ln h over 5 frames |
| LVS, LVM, LVD | NHTSA NCAP FCW scenarios: lead stopped / slower / decelerating |
| LYNE_PHONE | The Lyne-ADAS L1 pipeline run on the Galaxy A73 (addendum 75c) |
| mAP50 / AP7 | Mean average precision at IoU 0.5 (seven classes) / AP over seven classes on the A73 folds |
| NAIVE | Simple mono forward collision warning baseline in the same APK (raw box-scale TTC, no EKF) from amendment 74 |
| NHTSA | US National Highway Traffic Safety Administration; source of the auditory design guidance |
| NMS | non-maximum suppression |
| NONE / LIGHT / MODERATE / SEVERE | Android thermal status levels |
| nuisance | optional flag (amendment 75d): valid warning that was unnecessary (lead far, not closing) |
| nuisance per hour | Onsets flagged by the owner as unnecessary (valid, no threat, lead far or not closing) per hour (75d) |
| on40 | TTC gate of the shipped stack (range history and 40 m limit) |
| onset | Rising edge of the lead warning level (level 0 to level >= 1; level 2 counted separately) |
| OP, FP | openpilot v0.11.2 and flowpilot f2 supercombo model; lead x and speed fed into our rule (tier B) |
| oracle ladder R2 / R1 / R0 | perfect-perception oracle / oracle needing a detected lead within 30 % of the true gap / the app; components d_rule, d_perc, d_est |
| OURS | The shipped system = S12 stack (S0 plus the S12 onset gate), as arm of amendments 74 and 75 |
| OURS, NAIVE | shipped pipeline / plain monocular FCW baseline in the same APK (amendment 74) |
| OURS, OP, FP, VCA, LYNE, OADAS, SDI | OURS = shipped pipeline; OP = openpilot v0.11.2; FP = flowpilot; VCA = Vehicle-CV-ADAS; LYNE = Lyne-ADAS; OADAS = open-adas; SDI = self-driving-ish |
| OURS, OURS_PC | The shipped pipeline; OURS_PC is its PC replay in the tier B path |
| Owner labels | Single-rater labels (valid / invalid, threat developed, tier) by the project owner |
| pass 1 / pass 2 | CARLA capture without ego reaction / with a brake 1.2 s after the first warning |
| PASS_conditional | amendment 12c: exactly one failed gate within 5 % relative |
| pessimistic / optimistic / estimate | Unlabelled onsets counted invalid / counted neutral / ratio estimate from the labelled sample (75b) |
| pessimistic / optimistic counting | unlabelled onsets counted invalid / counted neutral |
| PPV (alarm) | valid / (valid + invalid) warnings; strict PPV also counts neutral labelled onsets |
| PPV, strict PPV | Valid threat divided by valid threat plus invalid; strict PPV also counts neutral labelled onsets in the denominator (75d) |
| PTQ | Post-training quantisation (no retraining), with calibration images |
| QDQ | Quantize-Dequantize ONNX format; here u16 activations with u8 per-channel weights for the student |
| QNN | Qualcomm AI Engine Direct; ONNX Runtime execution provider used for the HTP |
| R30 | 30 m lead-range gate added to E4 after the false-warning number was known (post-hoc candidate) |
| radar-true onset | Onset with radar TTC <= 4.0 s within [t - 0.5, t + 1.5] s (comma2k19 radar label) |
| REAR_le50 | rear-end cases at or below 50 km/h, the primary closed-loop gate set |
| remap | post-prediction rule: rider called pedestrian or motorcycle called bicycle corrected (Vietnamese video only) |
| replay_pipeline | Decoder converts frame N+1 while frame N is processed (one latest-frame slot) |
| RFS | Repeat-Factor Sampling (LVIS); here t = 0.2 |
| S0 | Measured TTC stack: range v2m, TTC ekf_h, gate on40 (plus geo_hold lead), made the default by amendment 16 |
| S12 | Onset gate that blocks a new lead warning on a divided road when the lead closes faster than the ego can drive towards it (offline OSM table, GPS, m = 2 m/s) |
| S2-S6, S9-S11, S13-S16, S17u/s, S18 | candidate onset gates (speed, required deceleration, braking, looming, standstill, oncoming-left, viewpoint, expansion ratio, range persistence, standstill launch, young-and-far track, miss distance, OSM context, driver reacting) |
| SET_TECH_FAIL | validity verdict of a CARLA set with too many technically invalid episodes (pedestrian maps) |
| silver pool, embargo | auto-labelled training frames; 850 never-opened frames |
| SimpleTracker | Greedy IoU (at least 0.3) association with no motion model; the phone tracker |
| SQNR | Signal-to-quantisation-noise ratio between int8 and fp32 tensors (dB) |
| Student (lane) | UFLDv2-style row-anchor ResNet-18 distilled from CLRNet-R18; D2 (`a13d2`) = fine-tune with ignored uncertain pseudo-label slots (amendment 13) |
| T10 / T15 | Frame-rate targets: mean FPS over minutes 5-20 of at least 10 / over minutes 0-5 of at least 15 |
| Thermal policy app_v9 / v10 | Frame-rate caps by Android thermal status (20 / 17 / 12 / 5 FPS at NONE / LIGHT / MODERATE / SEVERE); v10 raises the MODERATE headroom step from 5 to 10 FPS |
| tier A (native) | A system run with its own models and its own warning rule at repository defaults |
| tier A / tier B | amendment 75 comparison: A = each system's own models and rule; B = its detections or range fed into our warning rule |
| Tier A / tier B | External comparison: A = each system's own models and rule; B = its detections and range fed into our rule |
| tier B (same rule) | A system's detections or range fed into our warning rule (corridor 1.75 m, on40, ekf_h, levels 2.7 s and 1.5 s) |
| TTC | time to collision; under constant relative velocity, 1/(d ln h / dt) from box height h |
| u8 / u16 | Unsigned 8-bit / 16-bit activation quantisation |
| v2m / V2-M | height prior fitted per class against distance to the nearest face of the 3D box |
| valid / invalid onset | IVBSS definition: a vehicle is in the actual or intended forward path (valid) or not (invalid); extra flag whether a threat developed |
| valid threat lost | a labelled real threat whose onset is removed by a gate |
| VCA, LYNE, SDI, OADAS | Vehicle-CV-ADAS, Lyne-ADAS, self-driving-ish, open-adas; suffix _A = tier A run |
| warn_rate | Report column tested by T10 (protocol name `fps_5_20min`); a frame rate of the warning path, not a warning count |
| warnable | CARLA episode with at least 2 s between threat start and collision |

## D.3 Known discrepancies between sources

Table D.3. Where did two sources disagree, and which value does the report use?

| Item | The two values | Used in the report |
|---|---|---|
| LaneATT CULane F1 | 75.09 in its paper; 75.13 in the CLRNet authors' re-measurement | 75.09 (the paper) |
| Detector GFLOPs of D-d | 8.30 in the 17/11 report; 8.32 in the vault note | 8.3 |
| Lyne phone frame rate | 14.87 in the run JSON; 14.84 in the CSV | 14.87 |
| Amendment 74 runs | addendum 74a excludes the first OURS run on 082052 (stopped mid-run without a fan) | `runtime_74.json` holds six OURS runs with the fan, one per segment, 082052 being the rerun; the mean 13.50 Hz is over these six (Section 5.2) |
| False warnings along the PC-to-phone ladder | ladder v27 and v28 give different values for the same rungs (different scorers) | v28; v27 kept in Appendix C |
| KITTI sequence sets | 21 (PC replay), 16 clips (phone replay), 18 (17/11 evaluation, which excluded 0018 and 0019; 21 minus 2 is 19, so the 18 is recorded as in the 17/11 report) | each use names its set (Section 4.1) |
| Detector effect on TTC | -0.185 s (D1 vs YOLOv10s, 18 sequences) and +0.070 s (D1 vs the model labelled base, 21 sequences) | both reported; they are different pairs |
| Student detector mAP50 loss | 0.0555 from the two headline values, 0.0444 under the same script | 0.0444 (same scorer) |
| S0 false warnings per hour | 26.2 (amendment 58 count) and 26.9 (amendment 75 count with gap-filled onsets and all owner labels) | each table states its count |
| OURS vs OURS_PC claim | interval 0.6 to 16.3 without batch b3; 0.0 to 16.1 with it | with b3 (addendum 75h); both shown in Section 4.5 |
| Closed-loop false warnings | 1.41 per 10 minutes under the frozen rule; 0.938 after a 30 m range gate chosen on the same episodes | both reported; the second is post-hoc |
| Label pool, folds, quantisation | pool 6,920 vs 6,064 frames; 23 vs 33 folds; the quantisation claim holds for 16-bit activations with per-channel weights only | 6,064; 23; the narrower claim |
| OURS app build | the phone runs record model hashes, not an app commit | stated as a limitation (Section 6.3) |
