# Chapter 4. Experiments and results

This chapter reports the experiments. Sections 4.1 and 4.2 state which data, splits and rules were fixed before scoring and whether each perception component met its registered gate; these are the component evidence behind RQ1 to RQ4. Section 4.3 tests whether candidate rules suppress invalid warning onsets while retaining baseline onsets labelled valid with a developing threat, and Section 4.4 measures warning timing in simulation. Section 4.5 addresses RQ3, how OURS compares with open-source systems under one protocol.

## 4.1 Data, splits and protocol

The evidence rests on public data for training and reproduction, one own drive for the target setting, and rules for opening test sets that were written before the results. A registered rule is a decision rule committed before the run; a result chosen or measured after a test score was seen is marked post-hoc. "Phone" means the Galaxy A73. No result in this chapter is a safety validation.

Table 4.1.1. Which data serve which role?

| Source | Role | Size used | Split unit |
|---|---|---|---|
| CULane [3] | lane training, validation, reproduction test | 133,235 images: 88,880 train, 9,675 val, 34,680 test | video |
| BDD100K [14] | detector training and validation; line type | objects: 69,863 train, 10,000 val images; line-type test: 9,863 images, 3,637 with an ego lane (7,209 boundaries) | official split; image index |
| KITTI Object [15] | distance | 7,481 images; 22,674 of 51,865 labels kept (Moderate level) | recording day |
| KITTI Tracking [16] | tracking, range and TTC replay | 21 training sequences, 8,008 frames | sequence |
| nuScenes [35] | initial external scoring of KITTI-fixed range and TTC estimators; later OX-S training on the training split and development on the same validation scenes | 23 validation scenes | scene |
| comma2k19 [C2K] | secondary comparison (US highway) | 188 segments, 3.12 h | segment |
| CARLA 0.9.16 [17] | exact range, TTC and crash outcome | scenario based | scenario |
| A73 drive (own, 2026-10-04) | target setting: lane, warning | 15 segments, 4.31 h: 4 development (1.33 h), 11 test (2.98 h, 87 valid threats) | segment |
| A73 object pack | object evaluation | 597 frames (400 A73, 197 second dashcam), 33 session groups in two folds | session group |

Source: A73 and comma2k19 sizes [src: docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.a73_drive]; other sizes from the integrity files of the Task 2 report (offrepo:integrity_v1).

Each source has one role. CULane tests whether the lane baselines are reproduced. BDD100K supplies the detector and line-type training data; KITTI's sensor-supported 3D annotations provide geometric reference distances and its tracking sequences a kinematic TTC reference, neither being an exact measurement of collision time. nuScenes validation (23 scenes) was first used to score distance and TTC estimators fixed on KITTI; later the research cue OX-S used nuScenes training data for training and these validation scenes for development, so its nuScenes result is a development result. Argoverse 2 supplied a 25-log validation subset for component-level range and TTC scoring, reported as opened once after the protocol was locked; the log identifiers and exact frozen configurations are not listed here, and this was not an end-to-end warning evaluation. CARLA gives what no real data can, the exact range, TTC and crash outcome, and comma2k19 gives radar-labelled highway driving for the system comparison, but on a US highway, the opposite of the Vietnamese urban case. Only the A73 drive represents the target setting.

![Figure 4.1.1. Data sources, roles and splits, with the points at which a test set was opened.](charts/fig_d3_data.png)

Source: [src: docs/reports/final/capstone_drafts/frag/base_figures.md]

The A73 drive has 15 segments recorded at 1920×1080 and 30 fps with GPS and IMU logs (no coordinates are published). It is one driver, one area (Ho Chi Minh City) and daytime. The object pack mixes two cameras and holds 129 dark dashcam frames, so it is not all daytime. People reviewed 6,493 candidate clusters and added 229 missed objects (truths GT1 to GT3c; two reviewers took one half each, so no kappa exists). Language-model agents then judged 2,619 clusters nobody had reviewed and added 1,687 objects (GT4), plus 409 verdicts on boxes new in a later experiment (GT4w2). Agent verdicts are not human labels and no blind human check of them exists, so every result that depends on GT4 is provisional and every object number below names its truth. A silver pool of 6,064 further frames, labelled by teacher models, serves training only; frames within 60 s of an evaluation frame were dropped and 850 frames form an embargo set that was never labelled or scored. Frames sent to language-model agents or reproduced in the thesis were processed with EgoBlur [31] (the labelling pack recorded 4,301 face blurs and 13,110 plate blurs); the 50-frame audit did not estimate redaction recall, so transferred frames may have retained identifiers, and the statement does not apply to the raw video on Google Drive (Section 3.6). Except for a few frames shown with faces and licence plates blurred (Figures 1.2 and 5.4), A73 images are not reproduced in this thesis. Line types were labelled by one person with hidden language-model suggestions (kappa 0.758 hidden, 0.853 shown) [src: docs/reports/object/FA26AI71_Object_Report.md#L87-L89].

Frames from one video are nearly identical, so splits avoid frame-level units where possible; split units vary by dataset, and Table 4.1.2 records them with the duplicate checks.

Table 4.1.2. Do the splits leak between training and test?

| Data | Split | Duplicate check and outcome |
|---|---|---|
| CULane | official, by video | 64-bit dHash flagged 726 test images; a 256-bit hash left 0 of them; 2 near-identical val images (one video continues a training video) |
| BDD100K line type | image index: calibration 1 to 1,500, train 1,501 to 60,000, locked test 60,001 to 69,863 | dHash in two steps |
| A73 lane | first 4 sessions development, next 11 test | no lane model trained on test sessions |
| A73 object | evaluation 597, pool and embargo 850 fixed first; two folds over session groups at least 423 s apart | 44 of 597 evaluation frames have a close pool match; 8 pairs checked by eye were different scenes |
| KITTI Object | recording day: train 6,057, val 1,066, test 358 images | 8 of 40,594 near-duplicate pairs cross sets |
| KITTI Tracking | select on sequences 0000 to 0010, report on 0011 to 0020 | known overlap with the Object days; results are descriptive |

Source: [src: offrepo:report_1117#L312-L319]

KITTI has four recording days, so the Object test set is a single day. Three KITTI Tracking sequence sets are used and each result names its set. The 21 sequences are the PC replay (all training sequences, descriptive). The 16 clips are the phone replay. The 18 sequences (the full membership is not documented here) are the integrated-pipeline evaluation of the 17 November 2026 capstone report (the earlier version of this report, called the 17/11 report in the appendices), which left out sequences 0018 and 0019 because they share 66 % and 60 % of their frames with the Object test day; this exclusion applies to that evaluation only. The A73 folds come from one day, one route and two cameras, so they are not independent drives, cities or seasons.

Table 4.1.3. Which test sets were opened, how often, and with what consequence?

| Test set | Openings | Changed after seeing it? | Consequence |
|---|---|---|---|
| CULane test | once per locked checkpoint | no | independent |
| BDD100K line type (7,209 boundaries) | 2 | threshold 0.54 tried after the first | gate stays FAIL; second score is a sensitivity check |
| A73 line type (597 frames) | 1 | no | independent, one route |
| A73 lane change (11 sessions) | 4 | labels, scorer and vote fixed | first opening is official (FAIL) |
| CARLA lane-event maps | 1 per map | Town15 used to design a rule | only Town12, Town11, Town13 count as unseen |
| A73 object folds A and B | many | seven-class scoring chosen after seeing numbers | seven-class numbers are post-hoc; 850 sealed frames unopened |
| KITTI Object test (358 images) | 3 plus 1 analysis-only | no model chosen on it | spent |
| KITTI Tracking | many replays | default corridor fixed after the first run | descriptive only |
| nuScenes validation (23 scenes) | 1 initial scoring of KITTI-fixed estimators; later reused for OX-S development | yes, for OX-S | spent; OX-S results on these scenes are development results |
| Argoverse 2 validation subset (25 logs) | reported as opened once after protocol lock | exact frozen configurations and log identifiers not listed | component-level evaluation only; the lock and subset cannot be audited from this report |
| BDD100K object test; CULane test for the lane student | 0 | none | unused |

Source: [src: offrepo:report_1117#L837-L849]

The intended procedure was to commit the data, candidates, metric and decision rule before each run, make choices on validation data and score the locked test set once; Table 4.1.3 records the departures from it. The initial nuScenes evaluation used estimators fixed on KITTI, and the same scenes later served as development data for the research cue OX-S. Component-study intervals resample sessions for A73, sequences for KITTI Tracking and near-duplicate clusters for KITTI Object [27]; these are resampling units, not evidence of independence, and the warning-study bootstrap is defined in Section 3.4, with 2,000 resamples and seed 17 in the pipeline studies and 10,000 in the distance study; paired classification results use McNemar's test [28] and proportions Wilson intervals [30]. Post-hoc work is labelled. The warning study adds a blind rule: the owner labels new warning onsets on a page without system names, in an order shuffled with seed 75.

Metrics are defined as follows; the full definition table is in Appendix C. CULane F1 counts a predicted lane as correct at IoU 0.5 or more. Line type uses macro recall over classes. BDD100K detection uses mAP50 and mAP50-95. AP7 is the pooled AP50 over seven road-user classes on A73 at confidence 0.25 or more, IoU 0.5, with the rider and motorcycle remap on, and paired bootstrap over sessions; it is not mAP50. The same detector D1 has BDD100K mAP50 0.5849 over 10 classes and 0.6303 over seven, and the pooled AP of the earlier scorer on GT3c is a third quantity, so each table states which it uses. Tracking uses IDF1 and MOTA. Distance uses AbsRel, the mean of the absolute relative error. TTC MAE is the mean absolute TTC error on object frames whose true TTC is at most 10 s. Warning precision, recall and false warnings per minute compare warning frames with frames whose true TTC is at most 2.7 s inside the corridor. KITTI false warnings per minute count warning frames, whereas A73 and CARLA false warnings count onsets, so 1.637 frames per minute converts to about 98 frames per hour, not 98 false onsets per hour, and the two are never compared; K1 is a frame-count criterion and A1 an onset-count criterion. Agreement (fidelity) is how often a phone model matches its PC teacher on unlabelled clips; it is not accuracy.

Split units vary by dataset (BDD100K line type is split by image index). The duplicate audit of Table 4.1.2 found near-identical CULane validation images, cross-split near-duplicate pairs in KITTI Object and the overlap of KITTI Tracking with the Object days; these checks do not show that the splits are leakage-free, and tracking and replay results are descriptive. KITTI Object and nuScenes are spent, the A73 object folds were opened many times and seven-class AP7 is post-hoc, while the BDD100K object test and the 850 embargo frames are unopened. Three limits apply to the whole chapter: the target-setting evidence is one driver, one area, one phone and one day, so no result transfers to other cities or seasons without a new hold-out; most object, student and phone-detector results rest on one seed per arm or three seeds of one recipe, which bounds seed noise but not recipe choice; and results that depend on a person or an agent (threat flags, GT4, which includes agent verdicts without a blind human check) carry that labeller's judgement and are stated as such where they occur.

## 4.2 Perception results

Perception passed its accuracy gates for lane reproduction, the phone detector, tracking and range and TTC replay on KITTI, and failed the parity, line-type, lane-change, fidelity and pipeline-speed gates. Table 4.2.6 lists every registered gate; the paragraphs below give the evidence in the order lane, object, tracking, distance and TTC.

### Lane

The three lane baselines were reproduced between 0.44 F1 below and 1.04 F1 above the published values.

Table 4.2.1. Are the published CULane results reproduced?

| Model | This work, F1 (%), mean ± std of 3 seeds | Published F1 (%) | Gap |
|---|---|---|---|
| UFLD-R18 [4] | 69.44 ± 0.10 | 68.40 | +1.04 |
| LaneATT-R18 [5] | 74.95 ± 0.39 | 75.09 | −0.14 |
| CLRNet-R18 [6] | 79.14 ± 0.23 | 79.58 | −0.44 |

Source: [src: docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json#summary]; seeds 17, 29, 43; published values from the cited papers.

CLRNet leads LaneATT by 4.19 F1. Each model kept the recipe of its official repository, so the comparison is between three complete systems, not between architectures alone; the settings are in Appendix C.

Line type and lane events missed two of their gates. On Vietnamese roads line type reached macro recall 0.991, but on the BDD100K test it reached 0.946 against a gate of 0.95; that test was opened twice and the second score is only a sensitivity check. Lane-change detection on the 11 test sessions recorded FAIL on the direction gate at its first, official scoring: the reported score was 0.94 against a threshold of 0.95. The reference contains six events, but the denominator and averaging rule of the direction score are not documented, so the score cannot be reconstructed from the event count.

With CLRNet on the phone CPU (configuration F0) the pipeline averaged 5.24 processed frames/s over minutes 0–5 in the three cool-start runs of Table 5.3, so a UFLDv2 student at 800×320 was distilled from CLRNet-R18 and exported with 16-bit per-channel quantisation to the Hexagon HTP. The first fp16 GPU export kept accuracy (CULane F1 0.7687 against at least 0.755368) but failed the strict phone-versus-PC parity gate (0.9033; tolerant rule 0.9433 against 0.95). The shipped QDQ u16 per-channel HTP export has F1 0.7685 and parity 0.953 (Table 5.1). The strict failure is mostly lane length, since the end rows switch on and off under fp16 on the GPU delegate; the tolerant failure is lateral, with 13 images whose mean offset exceeds 5 px on one lane [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1.results_before_amendment.student_G1_tolerant]. The deployed student, retrained with A73 pseudo-labels in which uncertain slots are ignored, passed its offline gates and was approved by the owner. On the interactive default two 20-minute runs gave agreement with the PC lane G3 = 0.943 and 0.951 (gate at least 0.90) and a top gap of 5.3 px (gate at most 10 px) [src: docs/reports/app/final_kpi_v1.md#L34-L35]. No candidate removed lane jaggedness on the display under the registered gates, so the app keeps the existing smoothing. The student's training log was not kept for the first versions; this is a limitation for reproducing it.

### Object

The detector base is YOLOv8s. YOLOv8s scored 0.2989 ± 0.0012 mAP50-95 over three seeds on BDD100K. In the one-seed-per-model comparison YOLOv8s exceeded YOLOv10s by 0.0026 [0.0001, 0.0051], but that interval does not account for variation across training seeds; the study did not establish a seed-robust ranking of the three models, and recipe cost guided the choice; the selection table is in Appendix C. Fine-tuning at 960 raised validation mAP50-95 from 0.2999 (640) to 0.3306, and the detectors scored 10 to 13 points below their COCO figures because the two datasets differ. The PC detector D1 is YOLOv8s fine-tuned at 960 with repeat-factor sampling [src: docs/reports/object/FA26AI71_Object_Report.md#L120-L126].

The truth behind the A73 object pack changed from GT3c to GT4, and AP7 fell for every model.

Table 4.2.2. Does the change from GT3c to GT4 alter the ranking of the detectors?

| AP7 on A73 | Fold | GT3c | GT4 |
|---|---|---|---|
| D1 (3 seeds) | A | 0.609 | 0.449 |
| D1 (3 seeds) | B | 0.598 | 0.436 |
| D4-7c (3 seeds) | A | 0.649 | 0.490 |
| D4-7c (3 seeds) | B | 0.660 | 0.489 |
| D4-7c minus D1 | A | +0.040 [−0.009, +0.109] | +0.041 [−0.002, +0.090] |
| D4-7c minus D1 | B | +0.063 [+0.033, +0.091] | +0.053 [+0.028, +0.074] |

Source: [src: offrepo:gt4_table_v1]; remap on; intervals are 95 % paired bootstrap over sessions.

GT4 mined candidates at confidence 0.15 while AP7 scores at 0.25: of the 1,687 added objects 1,378 have a best confidence below 0.25. Most GT4 additions had a best proposal confidence below the AP7 cutoff, which may contribute to the fall; the effect of the cutoff cannot be separated from the change of the proposal-derived reference labels, which no human validated blindly. The order of the point estimates is preserved. The registered rule required the interval of the gain of the seven-class fine-tune (D4-7c) over D1 to lie above zero in both folds. It does in fold B; in fold A it contains zero under both truths (lower bound −0.002 under GT4, borderline), so the fine-tune is not accepted. The three D1 seeds alone span 0.598 to 0.632 on fold A (std 0.017), so single-seed claims were withdrawn; the three-seed comparisons of Table 4.2.2 use paired bootstraps, but the later D-b and D-d arms use one seed each and the 1280 runs share one D1 parent seed, and session bootstraps do not measure training-seed variability. Extra BDD100K-only training from the same parent changed AP7 by −0.009 (fold A) and −0.008 (fold B) under GT4, so more BDD100K training alone adds little. On the old truth the ignore mask for uncertain automatic labels gave +0.061 (fold A) and +0.072 (fold B), both with intervals above zero, the strongest single finding; the silver labels added nothing measurable. The same recipe at image size 1280 (R1) was accepted under a second registered rule, provisionally (GT4w2): +0.0568 [+0.0227, +0.1036] in fold A and +0.0586 [+0.0410, +0.0935] in fold B over D1. Most of the gain is the A73 fine-tune, since the 1280 variant minus the fine-tune is +0.0167 [+0.0075, +0.0375] and +0.0066 [−0.0032, +0.0301]. The latency guard was reworded after the D1 latencies were known, and every 1280 run starts from one D1 seed. Dropping the pedestrian and bicycle classes was a NO-WIN: motorcycle AP fell by 0.011 in fold A and rider AP by 0.019 in fold B, above the allowed 0.010 [src: docs/reports/object/FA26AI71_Object_Report.md#L253-L272].

The phone detector D-b (YOLO11n, BDD100K, TFLite fp16 at 544×960) has 4.30 times fewer parameters and 7.77 times fewer GFLOPs than D1. It passed its registered gate (TFLite mAP50 0.5748 against at least 0.5673), while a further distillation at 448×800 reached 0.5513 and failed. The student loses 0.0444 mAP50 under the same scoring script (0.6073 to 0.5629, interval [−0.0641, −0.0247]); the headline values 0.6303 and 0.5748 come from different scorers and are not subtracted. D-d adds A73 fold A labels to the D-b recipe and is the phone default. Its TFLite mAP50 is 0.5788 (pass). On fold B (299 frames), which was excluded from the stated D-d fine-tune but used repeatedly in detector development, the provisional GT4w2 AP7 is 0.4217 for D-d and 0.3479 for D-b (+0.074, interval above zero); the contrast with BDD-only D1 is +0.0004 [−0.0146, +0.0322], which does not establish equivalence, and the 1280 variant scored 0.480. No frame-to-segment crosswalk is reported, so this split does not show that the warning evaluation excludes detector-training footage. Each nano arm has one seed, so this is weak evidence. Fidelity of every phone candidate to D1 on unlabelled A73 clips stayed below its threshold (0.4201 against 0.4616), which measures agreement with the teacher, not accuracy [src: docs/reports/object/FA26AI71_Object_Report.md#L300-L308].

Per class, the weakest A73 classes are pedestrian and bicycle (AP50 0.29 and 0.27), not the rare BDD100K classes. Of the riders D1 matched on fold B, 107 were called pedestrians, 49 motorcycles were called bicycles and 67 background boxes were called pedestrian, which adds false alarms; the remap rule gained +0.013 AP. On the earlier truth the seven-class fine-tune raised rider AP from 0.529 to 0.725, motorcycle from 0.545 to 0.659, pedestrian from 0.218 to 0.275 and bicycle from 0.022 to 0.085, and lowered car from 0.854 to 0.788. Every nano detector's pedestrian AP50 is 0.06 to 0.07 below D1. Per-class values and the confusion matrix are in Appendix C.

### Tracking

BoT-SORT on YOLOv8s at 960 reached report IDF1 0.7117 and MOTA 0.6419 on KITTI sequences 0011 to 0020, against IDF1 0.7068 for ByteTrack [12] at 640, and passed its gate; downscaling camera-motion compensation to save CPU lowered IDF1 to 0.705 and was rejected. BoT-SORT costs 22.1 ms per frame on the laptop CPU against 7.2 ms for ByteTrack. The phone app uses a simple tracker (greedy IoU of at least 0.3, no motion model). On the 16 phone clips it produced 4,029 tracks with median length 2, against 1,491 tracks with median length 11 for ByteTrack on the PC [src: docs/reports/app/app_fps_protocol_v1.json#amendment_27.followup_observed]. Re-tracking the phone's own default detections with ByteTrack gave 1.520 false warnings per minute and precision 0.565 against 1.637 and 0.510. The step-by-step attribution of the PC-to-phone gap, with no gate, is in Section 5.3. The first ByteTrack-style port (amendment 29) was not run on the phone because the development clips contradicted the offline gain; a later port (bt_k, amendment 34) ran in an ABBA test, lost the real onset at 560 s and ran slower (5.72 against 8.53 Hz), so the simple tracker stays the default [src: docs/reports/app/app_fps_protocol_v1.json#amendment_28.result]. The detector at 960 with TensorRT FP16 passed its latency gate (p95 7.67 ms against 12 ms on the RTX 4060), whereas the whole parallel pipeline missed 30 fps; both results are in Table 4.2.6.

### Distance and TTC

Distance and TTC component accuracy is reported on KITTI (LiDAR truth), nuScenes and Argoverse 2; there is no physical reference for distance or TTC on Vietnamese roads, so A73 range and TTC comparisons measure agreement with a reference implementation, not accuracy. Two detector pairs gave opposite TTC effects and both are reported: D1 against YOLOv10s in the integrated pipeline of the earlier report (18 sequences) lowers TTC error by 0.185 s [−0.276, −0.128], and D1 against the model labelled `base` in the detector-only study (21 sequences) raises it by +0.070 s [+0.036, +0.111]. The recipe of `base` is not recorded in the repository, so the second pair cannot be reproduced.

Section 3.2.5 defines the estimators and Table 3.3 their rungs; Table 4.2.3 scores the shipped pair, and the ladder below scores the others.

Table 4.2.3. Range and TTC errors and frame-level FCW scores on KITTI replay (AbsRel dimensionless, TTC MAE in seconds, false-warning counts in frames, not onsets); the two phone rows use the same 16 clips and differ in whether on40 is enabled.

| Replay | Sequences | AbsRel | TTC MAE (s) | FCW precision | FCW recall | False-warning frames/min |
|---|---|---|---|---|---|---|
| PC: D1 + ByteTrack, v2m + ekf_h | 21 | 0.0934 | 0.645 | 0.655 | 0.621 | 1.35 |
| Phone: D-d, v2m + ekf_h, no gate | 16 clips | 0.0905 | 0.628 | 0.438 | 0.709 | 2.69 |
| Phone KITTI replay: same + on40 gate | 16 clips | not reported | not reported | 0.510 | 0.709 | 1.637 |

Source: KITTI Tracking replay, PC on 21 training sequences (amendments 14 and 15) and phone on 16 clips (amendment 16), project report range_ttc_v13 [src: docs/reports/app/range_ttc_v13.md#L15-L34]; PC rows are descriptive because KITTI was used many times; precision and recall of PC and phone are not directly comparable because the lead definitions differ. Rows 2 and 3 are the same 16 clips without and with the on40 gate.

Range error by class on the phone is Car 0.078, Pedestrian 0.070, Truck 0.146, Van 0.198 and Cyclist 0.254. The on40 gate cut phone false warnings from 2.69 to 1.637 per minute without changing recall, yet the KPI target of at most 1.0 per minute is not met; recall 0.709 (target at least 0.70) and 2 of 10 missed events (target at most 2) are met [src: docs/reports/app/final_kpi_v1.md#L28-L30]. The D5 range (a per-track Kalman filter on ln Z built on FUc) had lower AbsRel than v2m on the PC (difference interval [−0.0135, −0.0005]). Ported to the phone it gave AbsRel 0.0869 (interval of the difference [−0.0104, +0.0032]) and 2.92 false warnings per minute, so it failed two gates and the app keeps v2m. The PC and phone summary rows use different configurations and sequence sets, so their gap is not attributable to one component. The Kotlin port matched the Python reference on 16 of 16 sequences within 1e-5 [src: docs/reports/app/range_ttc_v13.md#L83-L114].

An ego corridor is necessary on KITTI: without one 97.6 % of warnings were false, mostly on parked cars and other lanes, and a fixed corridor raised warning precision from 0.024 to 0.619 at recall 0.858, whereas a corridor built from the detected lane failed its registered rule (recall 0.748). The fixed corridor became the default after the first run, so this check is post-hoc and descriptive [src: offrepo:report_1117#L649-L650].

### Distance and TTC ladder

The shipped range and TTC are the winners of a ladder of rungs (Table 3.3), and Table 4.2.4 lists every rung with the value of each evaluation set that has one; an empty cell means the sources hold no value for that rung on that set. Three findings follow. [src: docs/reports/app/kitti_replay_v1.json#decision_range.verdict]

Distance. V2-M passes its gate. On the phone replay it lowers AbsRel from 0.0997 to 0.0896 (interval of the difference [−0.0148, −0.0034]) and keeps FCW recall above the guard of 0.02 below the baseline (0.136 against 0.145). FUc has the lowest AbsRel of the replay, 0.0792, but its recall 0.118 falls below the guard and it fails, so the app keeps V2-M. Against B1 the geometric rungs show no gain on the research sets: on nuScenes B1 0.1389, V2-M 0.1428 and FUc 0.1412 have overlapping intervals, and on KITTI Object validation V2-M is higher than B1 (+0.0178 [+0.0165, +0.0193]), so the V2-M gain is measured against the original app prior on the replay only. The D5 range beats v2m on the PC but fails two gates on the phone. Among the research heads, L2 has the lowest AbsRel on nuScenes with D1 boxes, 0.1031 against 0.1389 for similar triangles (B1), and on KITTI Object validation, 0.0964. This ranking is not general: with ground-truth boxes L1 is lower on nuScenes (0.1079 against 0.1293 for L2, ground-truth boxes, centre truth), and for pedestrians alone B1 stays best (0.0662 against 0.1040 for L2, ground-truth boxes, centre truth). L1 and L2 were fixed on KITTI before the 23 nuScenes validation scenes were opened once, and later scored once on Argoverse 2; neither runs in the app.

TTC. EKF-h passes its gate: on the phone replay it brings TTC MAE from 37.23 s (the slope of the distance history) to about 0.60 s and FCW recall from 0.145 to 0.664. LS-5 reaches a TTC MAE of 1.14 s but produces 5.14 false-warning frames per minute, against 2.92 for EKF-h. On nuScenes the motion-in-depth error (MiD, |log η̂ − log η|·10^4 with η = 1 − Δt/TTC, lower is better) is 246.1 for the two-frame ratio, 96.3 for LS-5, 73.2 for EKF-h and 57.4 for T3. T3 nevertheless gets a NO-GO. On the PC, under the app's warning rule, it lowers TTC MAE from 0.645 s to 0.596 s but raises false warnings from 0.60 to 0.68 per minute, which fails the gate, so it was not ported; in the earlier A73 replay it also lost the one real warning at 560 s.

Limits. nuScenes has 2 Hz keyframes and no continuous warning events, so it carries AbsRel and MiD only, and no FCW precision, recall or false warnings. The KITTI rows are descriptive because KITTI was used many times, and AbsRel of different sets is not comparable because boxes, truth and filters differ (footnote of the table). [src: offrepo:depth_v12_compare#L1]

Table 4.2.4. Which rungs of the distance and TTC ladder pass their gate, and what does each reach on each set?

| Rung | KITTI PC replay, 21 sequences | Phone replay, 16 clips | KITTI Object validation, AbsRel [95 % CI] | nuScenes research, AbsRel or MiD [95 % CI] | Verdict or gate |
|---|---|---|---|---|---|
| Original app (size prior, slope TTC) | – | 0.0997; 37.23; 0.071/0.145; 3.27 | – | – | baseline |
| B1 | – | – | 0.2213 [0.2019, 0.2480] | 0.1389 [0.1151, 0.1651] | reference |
| B2 (DisNet) | – | – | – | – | optimistic reference (ground-truth class) |
| V2 | – | – | – | – | superseded by V2-M |
| V2-M | – | 0.0896; 47.44; 0.070/0.136; 3.27 | 0.2392 [0.2190, 0.2667] | 0.1428 [0.1198, 0.1683] | PASS (shipped) |
| FUc | – | 0.0792; 28.89; 0.060/0.118; 3.16 | 0.2299 [0.2091, 0.2586] | 0.1412 [0.1154, 0.1694] | FAIL, recall below guard |
| D5 (research) | 0.0875; 0.643; 0.654/0.645; 1.43 | 0.0869; 0.629; 0.412/0.700; 2.92 | – | 0.1323 (D4 0.1350) | FAIL, two gates on the phone |
| L1 (research) | 0.0876; 0.596; 0.671/0.697; 1.20 | – | 0.1379 [0.1316, 0.1451] | 0.1210 [0.1036, 0.1366] | not chosen: AbsRel not below D5 |
| L2 (research) | – | – | 0.0964 [0.0938, 0.0992] | 0.1031 [0.0938, 0.1143] | research, lowest on nuScenes |
| Two-frame ratio (reference) | – | – | – | MiD 246.1 [208.3, 300.4] | reference |
| LS-5 | – | 0.0997; 1.14; 0.423/0.600; 5.14 | – | MiD 96.3 [85.8, 109.2] | passes gate, not chosen |
| EKF-h | –; 0.645; 0.842/0.583; 0.60 | 0.0997; 0.603; 0.399/0.664; 2.92 | – | MiD 73.2 [61.2, 85.0] | PASS (shipped) |
| T3 (research) | –; 0.596; 0.862/0.649; 0.68 | – | – | MiD 57.4 [50.2, 64.5] | NO-GO |
| V2-M + EKF-h | Table 4.2.3 | 0.0896; 0.603; 0.408/0.682; 3.04 | – | – | PASS (shipped pair) |

The 17/11 phone-replay rows use the earlier app detector, including the V2-M + EKF-h row at 3.04 false-warning frames per minute. The D5 phone row is an exception: it uses D-d (amendment 14). Assess D5 against the D-d, no-on40 baseline in Table 4.2.3 (2.69 false-warning frames per minute), not against the earlier-detector rows.

Source: [src: docs/reports/app/kitti_replay_v1.json#variants; docs/reports/app/range_ttc_v13.md#L15-L34; docs/reports/app/ttc_t3_v15.md; offrepo:depth_v12_compare]

Cells of the two replay columns read AbsRel; TTC MAE in s; FCW precision/recall; false warnings per minute. KITTI PC replay: D1 + ByteTrack on the 21 Tracking training sequences; D5 uses ekf_h and L1 uses T3 under the pipeline's own warning level (amendment 14), EKF-h and T3 use the app rule, on40 without hysteresis (amendment 15). Phone replay: the 16 phone KITTI clips of the app test, original TTC for the distance rows, original range for the TTC rows; the D5 row is the amendment 14 run with D-d. KITTI Object validation: 19,723 objects, D1 boxes, nearest-face truth, AbsRel. nuScenes: 23 validation scenes, D1 boxes, nearest-face truth (AbsRel) or D1 + ByteTrack tracks with truth from the 3D annotations (MiD), after tuning on KITTI only; the D5 value is on tracked boxes. Rows B2 and V2 have no value in the sources read.

![Figure 4.2.1. Distance and TTC ladder by dataset and replay setup: dimensionless range AbsRel, TTC MAE in seconds on the KITTI phone replay and dimensionless motion-in-depth error MiD (×10^4) on nuScenes where reported, with 95 % intervals where the source has them; metrics differ across setups, so compare rungs within a setup.](charts/fig_ladder.png)

Source: [src: docs/reports/final/capstone_drafts/charts/data_ladder.csv]

External sets. The rungs up to T3 and the heads L1 and L2 were fixed on KITTI before nuScenes validation (23 scenes) was opened once in the v12 stage; nuScenes validation then served as development data, and nuScenes training data as training data, for the research cue OX-S. Argoverse 2 validation (25 logs, vertical 1550×2048 camera at 20 Hz; [Argoverse2]) was opened once, after the protocol was locked. In Table 4.2.5 each step from the two-frame ratio to LS-5, EKF-h and T3 beats the previous one on both sets with a 95 % interval below 0; the source pairs the rungs on the same objects, so its paired differences (T3 against EKF-h on Argoverse 2: −12.1 [−15.1, −9.6]) need not equal the differences of the table values, which cover different subsets of objects (coverage 0.984 to 0.938). The learned cue OX-M is not stable (it beats EKF-h on Argoverse 2 but not on nuScenes), and T-M beats EKF-h on Argoverse 2 by −2.3 [−4.3, −0.8] but is worse than T3 by +10.0 (descriptive). For distance, the learned head L1 lowers AbsRel against FUc by −0.0202 on nuScenes and −0.0130 on Argoverse 2, whereas the nearest-face prior (V2-M) against fixed class heights shows no measurable difference on Argoverse 2. On one desktop CPU thread L2-int8 takes 0.80 ms per object, T3 1.95 ms and OX-S (int8) 1.27 ms per crop pair; none was timed on the phone. These are accuracy results for the estimators, not for the warnings, and only V2-M and EKF-h run in the app; Tables C.3.6 to C.3.8 give the depth ladder and a descriptive comparison with published methods, and no ranking against them is claimed.

Table 4.2.5. Per-object motion-in-depth error MiD (dimensionless, ×10^4, lower is better; not TTC error in seconds) on 23 nuScenes validation scenes and 25 Argoverse 2 validation logs, with 95 % intervals over scenes or logs; the T-M nuScenes score is a development result.

| TTC rung | nuScenes validation | Argoverse 2 validation |
|---|---|---|
| Two-frame ratio | 246.1 [208.3, 300.4] | 231.5 [210.1, 260.9] |
| LS-5 | 96.3 [85.8, 109.2] | 153.2 [129.0, 184.9] |
| EKF-h (shipped) | 73.2 [61.2, 85.0] | 73.6 [64.3, 84.9] |
| T3 (EKF-h with the KLT cue; research) | 57.4 [50.2, 64.5] | 59.3 [52.0, 68.2] |
| OX-M (learned cue; research) | 96.2 [86.6, 105.2] | 64.3 [57.1, 72.5] |
| T-M (EKF-h with OX-S; research) | 63.0 (development use of the set) | 70.5 [62.4, 79.9] |

Source: [src: GitHub origin/ttc/dev-oxs-v13-20261121 commit 856e08c8, results/v13/tables.md and results/v12/best_vs_paper.md]

### Gate scorecard

Perception accuracy on public data does not by itself predict warning quality on the phone. A detector that matches its teacher within 0.05 mAP50 and a range error of 9 % AbsRel still produce 1.637 false warnings per minute on KITTI with the on40 gate, and the ego corridor, not the detector, removed most of the false warnings in the corridor check. The reasons for false warnings on the A73 drive, and the signals that reduce them, are the subject of Section 4.3. The scorecard below collects every registered perception gate, including the failures, so that the later chapters can state which perception limits were known beforehand.

Table 4.2.6. Which registered perception gates passed, and which failed?

| Component | Registered gate | Result | Verdict |
|---|---|---|---|
| Lane | CULane reproduction of three baselines | −0.44 to +1.04 F1 (Table 4.2.1) | reproduced |
| Lane | Student validation F1 at least 0.755368 | 0.7685 | PASS |
| Lane | Student strict parity phone vs PC, first fp16 GPU export (amendment 1; superseded by the u16 HTP export, parity 0.953, Table 5.1) | 0.9033 strict, 0.9433 tolerant (gate 0.95) | FAIL (superseded) |
| Lane | Deployed student offline gates (amendment 13) and interactive G3 at least 0.90 | G3 0.943, 0.951 | PASS, owner approved |
| Lane | Line type, BDD100K test, macro recall at least 0.95 | 0.946 | FAIL |
| Lane | Line type on A73 | macro recall 0.991 | PASS |
| Lane | Lane change, correct direction at least 0.95 (first opening) | 0.94 | FAIL |
| Object | D4-7c replaces D1 (interval above 0 in both folds) | fold A contains 0 (GT3c and GT4) | NOT ACCEPTED |
| Object | R1 under the W2 rule | +0.057, +0.059 AP7 (GT4w2) | ACCEPTED, provisional |
| Object | R5, drop two classes | motorcycle −0.011, rider −0.019 (limit 0.010) | NO-WIN |
| Object | D-d (shipped) TFLite mAP50 at least 0.5673 | 0.5788 | PASS |
| Object | D-b second distillation at 448×800 | 0.5513 | FAIL |
| Object | Fidelity of phone detector to D1 (F13) | 0.4201 (threshold 0.4616) | FAIL |
| Tracking | TRK-01 (PC tracker; the phone runs a lightweight tracker) | IDF1 0.7117 | PASS |
| Distance | v2m replaces the app prior (KITTI replay) | AbsRel 0.0896 (17/11) | PASS |
| Distance | FUc replaces the app prior | lowest AbsRel 0.0792, recall below gate | FAIL |
| Distance | D5 replaces v2m on the phone (amendment 14) | AbsRel interval [−0.0104, +0.0032]; false 2.92 vs 2.69 per min | FAIL |
| TTC | ekf_h replaces the app TTC (KITTI replay) | MAE 37.23 to 0.60 s (17/11) | PASS |
| TTC | T3 replaces ekf_h (amendments 14, 15) | real warning at 560 s lost | NO-GO |
| Range | Rider height prior, no harm on A73 (amendment 73) | 1 valid threat lost (limit 0) | FAIL |
| Phone KPI | KITTI false warnings at most 1.0 per min | 1.637 | NOT MET |
| Pipeline | RT-01, detector p95 at most 12 ms (TensorRT fp16, 960) | 7.67 ms (RTX 4060) | PASS |
| Pipeline | INT-01, at least 29.5 fps | 17.9 (RTX 4060), 29.2 (RTX 5060 Ti) | FAIL |

Source: [src: docs/reports/app/app_fps_protocol_v1.json]; rows marked 17/11 and the lane, object and tracking rows come from the earlier (17/11) report (offrepo:report_1117) and the object report of the project.

Passing a component gate did not establish acceptable warning performance. The CULane baselines were reproduced within −0.44 to +1.04 F1, the shipped D-d detector passed G1 (TFLite mAP50 0.5788; D-b 0.5748) and the shipped HTP lane export passed parity (0.953), whereas the first GPU lane export failed it and the BDD100K line-type, first A73 lane-change and detector-fidelity gates failed. GT4 lowers AP7 by about 0.16 for all models without changing their order; D4-7c is not accepted and R1 only provisionally. On the 16 KITTI phone clips the on40 gate cut false-warning frames from 2.69 to 1.637 per minute, still above the limit of 1.0. On the ladder V2-M and EKF-h pass their gates, FUc has the lowest replay AbsRel but fails on warning recall, T3 is a NO-GO, and the research head L2 has the lowest nuScenes AbsRel (0.1031 against 0.1389 for B1). Section 4.3 examines a different outcome: the onset of an invalid warning on the recorded A73 drive.
