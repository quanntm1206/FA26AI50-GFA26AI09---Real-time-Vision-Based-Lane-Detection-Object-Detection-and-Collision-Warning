# Chapter 4. Experiments and Results (part 1: datasets, setup and perception results)

This part of Chapter 4 describes the data, the training setup, the metrics and the results of the perception components: lane, object detection, tracking, distance and TTC accuracy. The warning-level results (false warnings per hour, comparison with other systems, CARLA closed loop) are in part 2 of this chapter. Section 4.1 describes the datasets, Section 4.2 the splits and leakage control, Section 4.3 the class imbalance and how it was handled, and Section 4.4 the rules for opening test sets. Section 4.5 gives the training setup, Section 4.6 the metrics, and Sections 4.7 to 4.11 the results.

Conventions. A "registered rule" is a decision rule written and committed before the run; a "result" is what happened. Where a number changed since the 17/11 report, an HTML comment `changed` follows it. The source of the 17/11 values is the report text [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L249-L447]. "Phone" means the Galaxy A73. Results chosen or measured after seeing a test score are marked post-hoc. None of the results in this chapter is a safety validation.

## 4.1 Datasets

**Table 4.1. Data sources and the part each one plays.**

| Source | Type | Used for | Size used |
|---|---|---|---|
| CULane [3] | public | lane boundaries | 133,235 images: train 88,880, val 9,675, test 34,680 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.CULane_train.records] |
| BDD100K [14] | public | line type; object detection | objects: 69,863 train and 10,000 val images [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train.images]; 69,863 images with lane labels [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L270] |
| KITTI Object [15] | public | distance | 7,481 images, 51,865 labels [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L272] |
| KITTI Tracking (website benchmark) | public | tracking; TTC; distance replay | 21 training sequences, 8,008 frames [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.KITTI_Tracking.frames] <!--changed: 1117=18 sequences at 10 Hz; why=range_ttc_v13.md and key_numbers use all 21 training sequences for PC replay; the 18-sequence set was the Task 2 integrated-pipeline set--> |
| nuScenes / nuImages [35] | public | cross-dataset check of distance and TTC (no training); official instance masks for a segmentation pack | 23 validation scenes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L274] |
| CompCars [COMPCARS], MIO-TCD [MIOTCD] | public (non-commercial) | car and truck body-type classifiers | see Section 4.5.6 |
| comma2k19 [C2K] | public | radar-labelled highway driving for the warning comparison | 188 segments, 3.12 h, 224,783 frames [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_58.result_openpilot.port_check_c2k] |
| CARLA 0.9.16 [17] | simulator | lane crossing (8 maps); FCW and crash scenarios; range and TTC with exact ground truth | scenario-based |
| A73 and dashcam (own) | own capture, offline | line type, lane change, object evaluation, pipeline on Vietnamese roads, phone tests | A73 drive: 15 segments, 4.31 h [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.a73_drive] |

Source: as tagged per row.

### 4.1.1 CULane and BDD100K for lanes

All CULane list entries were matched to their image and label files and none were missing [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.CULane_train.missing_images]. For line type the project uses BDD100K lane labels with an ego-lane filter. Of the 40,000 newly added training images (index 20,001 to 60,000), 14,650 had valid geometry, 15,965 had no buildable ego lane and 9,385 had no lane label at all [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L282]. The locked test part of 9,863 images kept 3,637 images with 7,209 boundaries [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L282]. As a result the BDD100K line-type test covers only images where an ego lane can be built, which is also the only case in which the line-type classifier runs in the pipeline. The rare class "dashed double" was dropped (251 training boundaries and 65 test boundaries) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L283].

### 4.1.2 BDD100K for objects

Detection uses the BDD100K 10-class pack, version 2: 69,863 train and 10,000 val images [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train.images]. Version 1 was rejected because it had no pedestrian, motorcycle or bicycle boxes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L290]. Train instances per class are: pedestrian 91,349, rider 4,517, car 713,211, truck 29,971, bus 11,672, train 136, motorcycle 3,002, bicycle 7,210, traffic light 186,117, traffic sign 239,686 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train.instances]. Evaluation for the warning uses 7 of the 10 classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle).

### 4.1.3 KITTI and nuScenes for distance and TTC

KITTI's DontCare, Misc and Person_sitting labels were removed, and the Moderate level was applied: box height at least 25 px, occluded at most 1, truncated at most 0.3 and a nearest-face distance of at least 1 m, which keeps 22,674 of 51,865 labels [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L302]. Each image uses the focal length of its own calibration file (707.0 to 721.5 px) and ground-truth distance is measured to the nearest face of the 3D box, not to its centre [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L303-L304]. After filtering the KITTI Object days hold 17,531 training, 3,662 validation and 1,481 test objects [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L320]. For the nuScenes check, an object needs at least one LiDAR point in its box and nothing is trained on nuScenes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L306].

KITTI tracking overlaps the Object days: 16 of the 18 tracking sequences share images with the Object train/val days, and sequences 0018 and 0019 share 66 % and 60 % of their frames with the Object test day, so tracking results are descriptive and 0018 and 0019 are left out of every distance evaluation [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L305].

### 4.1.4 comma2k19 and CARLA

comma2k19 [C2K] gives highway driving in California with radar lead labels. The protocol uses 188 segments (3.12 h) with openpilot radar-lead labels at TTC of 4 s or less and 4 hard-brake events [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_c2k]. The road is a US highway, the opposite of the Vietnamese urban case, so it is used only as a secondary comparison set. CARLA provides what no real data can: exact range, TTC and collision outcome. The CARLA scenario sets and the closed-loop braking results are described in part 2.

### 4.1.5 The A73 drive and the object evaluation pack

The A73 drive of 04/10/2026 consists of 15 segments recorded at 1920×1080, 30 fps, H.264, 4.31 h in total, each with a 1 Hz GPS log, an IMU log at about 50 Hz and camera metadata [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.a73_drive]. The warning evaluation uses 11 evaluation segments (2.98 h, 87 valid threats) and 4 development segments (1.33 h) [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L78]. These are one driver, one area (Ho Chi Minh City) and daytime [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L78].

The object evaluation pack has 597 frames: 400 from the A73 and 197 from a second dashcam, all from the same drive [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L64-L65]. The dashcam source is a different device: a sampled frame is stamped 2022-10-02 18:35 by a Polaroid B305, and 129 of the 597 frames (61 in fold A, 68 in fold B) are dark dashcam frames, so the set is not all daytime [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L19-L20] [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L66-L68]. A silver pool of 6,064 further frames of the same drive was labelled by teacher models for training only, with frames within 60 s of an evaluation or embargo frame dropped; 850 frames are kept as an embargo set that has never been labelled, scored or used [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L72-L76]. {{MISSING: reconciliation of the 17/11 split table value "pool 6,920" (see Table 4.3) with the 6,064 silver frames; looked: report_1117.md#L316, FA26AI71_Object_Report.md#L72, app_fps_protocol_v1.json amendment_13b}}

**Ground truth versions.** The truth of the 597 frames changed as missed objects were found:

- GT1 to GT3c: human review. Five models proposed boxes and team members reviewed 6,493 clusters (4,802 correct, 415 wrong class, 1,045 not an object, 231 duplicates) and added 229 missed objects; two members each reviewed one half, so no Cohen's kappa [29] could be computed [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L295].
- GT4: adds agent (LLM) verdicts on 2,619 clusters that no person had judged; 1,687 objects were added [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L81-L83].
- GT4w2: adds 409 agent verdicts on the boxes new in the W2 experiment [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L84].

Agent verdicts are not human labels. Results that depend on them are provisional until a blind human check is done; that check (sample `d5_blind_v1.json`) is still waiting [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L42]. Every object number below names its ground truth.

**Privacy.** Before any frame left the labelling PC, faces and plates were blurred with EgoBlur [31]: 4,301 faces and 13,110 plates, with an audit of 50 frames that passed [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L87-L89]. The audit is small. The Vietnamese privacy law cited in the 17/11 report was replaced by Law 91/2025/QH15 and Decree 356/2025 from 01/01/2026 [32] [33]. No retention or deletion policy is written yet [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L91-L93]. Images of the A73 drive and BDD100K crops are not reproduced in this thesis.

The Task 2 report counts 23 session groups for the folds; the later object report, rebuilt on GT4, counts 33. Both use the same folds [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L299] [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L69]. {{MISSING: which count is correct and the fold-split file that generates it (README_CHO_QUAN item C1); looked: C:/Users/Admin/Desktop/TASK 3/README_CHO_QUAN.md, E:/wt_app_test/docs/reports/object}}

### 4.1.6 Own data for line type and lane change

On A73, line types were labelled by one person with suggestions from an LLM, through a review page that hid the model output. Lane-change windows were labelled by an LLM (silver labels) and 20 windows were checked blind by a person [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L285]. Agreement between the LLM suggestion and the person was kappa = 0.758 with the suggestion hidden, 0.853 with it shown and 0.877 for lane-change windows; with one human labeller there is no human-human kappa [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L286].

## 4.2 Splits and leakage control

Frames from one video are nearly identical, so a random split by image would leak. Every split in the project is made by a unit larger than the frame.

**Table 4.2. Splits and duplicate checks.**

| Data | Split unit | Split | Duplicate check |
|---|---|---|---|
| CULane | video (official split) | train / val / test | dHash 64-bit, then 256-bit on candidates |
| BDD100K line type | image index | calibration 1 to 1,500; train 1,501 to 60,000; locked test 60,001 to 69,863 | dHash, two steps |
| A73 lane | session | dev: first 4 sessions; test: next 11 | no lane model trained on A73 evaluation sessions |
| A73 object | session group | eval 597 / pool / embargo 850, made before anything else; eval in two folds over session groups at least 423 s apart | dHash; 44 of 597 eval frames have a close match in the pool; 8 pairs checked by eye were different scenes |
| KITTI Object | recording day | train 6,057 (909 held out by dHash cluster) / val 1,066 / test 358 images | dHash 8×8: 8 of 40,594 near-duplicate pairs cross sets |
| KITTI Tracking | sequence | select on 0000 to 0010, report on 0011 to 0020 | none (known overlap, Section 4.1.3) |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L312-L319. Pool size: see the open item in Section 4.1.5.

CULane is split by video and 0 video folders are shared between train and val/test. A 64-bit dHash flagged 1,816 val (18.8 %) and 726 test (2.1 %) images as similar to a training image; a 256-bit dHash on those pairs left 0 of 726 test pairs and 2 near-identical val images because one val video continues a training video (1 of 54 val videos) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L287]. KITTI has only four recording days, so a 70/15/15 split was not possible and the test set is a single day [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L320].

The A73 evaluation frames of the object work were split into fold A (298 frames: 191 A73 and 107 dashcam) and fold B (299: 209 and 90). A model trained with fold A labels is tested on fold B and the other way round [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L293]. This design has a limit stated in advance: the folds come from one day, one route and two cameras, so they are not independent drives, cities or seasons [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L71].

## 4.3 Class imbalance and its treatment

**Table 4.3. Class imbalance and its treatment (training data only).**

| Data | Imbalance | Treatment |
|---|---|---|
| BDD100K line type | single dashed : mixed = 29.8 : 1 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L326] | inverse-frequency oversampling (did not help; kept as a negative result) |
| BDD100K objects | car : motorcycle = 238 : 1 on the train set [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train.instances] | Repeat-Factor Sampling (RFS), t = 0.2, cap 4.0 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#rfs_info.threshold_t] [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#rfs_info.cap] |
| A73 objects | motorcycle + rider = 42 % of the 7-class boxes | human labels repeated ×10, automatic labels ×2 with an ignore mask [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L328] |
| KITTI Object | Car : Tram = 52.5 : 1; objects beyond 60 m only 2.6 % [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L329] | geometric method needs no balancing; results per class and distance bin; DisNet weighted by 1/sqrt(frequency) |

Source: as tagged.

The ratio 238 : 1 is 713,211 / 3,002 = 237.6 (car and motorcycle train instances [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train.instances]). The Review 2 report gives 236 : 1 on train plus val together [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L53-L54]; both are correct for their set. The 42 % share is the share of motorcycle and rider among the 7 safety classes of the human-labelled A73 and dashcam frames: 1,678 / (5,123 − 1,039 − 71) = 0.418, where 5,123 is the box total, 1,678 the motorcycle plus rider boxes, and 1,039 and 71 the traffic sign and traffic light boxes [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L58-L60]. On the same basis BDD100K has (5,166 + 3,454) / 984,650 = 0.88 %, using the train plus val counts of the Review 2 report for the seven classes [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L53-L55]. On all ten classes the shares are 33 % and 0.58 % [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L60]. <!--changed: 1117=42% and 0.88% without stated basis; why=basis made explicit; the Review 2 report quotes 33% and 0.58% on all classes-->

RFS repeats images with rare classes: the repeat factor is 2.473 for motorcycle, 1.974 for rider, 1.794 for bicycle and 1.246 for bus, and 1.0 for the others; the resulting list has 78,904 lines for 69,863 images [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#rfs_info.repeat_factor] [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#rfs_info.n_lines]. The threshold t = 0.2 is our choice; LVIS used 0.001 [18] [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L29]. After RFS the motorcycle count rises from 3,002 to 7,402 boxes and the car count from 713,211 to 804,134 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/bdd_det_stats_v1.json#train_rfs.instances].

Whether the treatment worked is a separate question. The V4 detector (D1) with RFS beat the version without it on BDD100K, but the RFS gain alone is unproven because the version before it (V3) has one seed [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L30]. The BDD-only control experiment (12 more epochs on BDD100K from the same parent) lowered AP7 slightly, by 0.009 in fold A and 0.008 in fold B (GT4), so extra BDD training alone adds little [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.A.D1_minus_Control.mean] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.B.D1_minus_Control.mean].

## 4.4 Rules for opening test sets

The same rules apply to every component, and they were written before the results.

1. **Lock first, then run.** The protocol of an experiment (data, candidates, metric, decision rule) is committed before the run, and the commit or file hash is written into the result.
2. **Select on validation, score test once.** Hyperparameters and model choices are made on validation or calibration data. The test set is scored once with the chosen setting.
3. **Log every opening.** When a test set had to be opened again, the opening is logged with what changed afterwards.
4. **Cluster bootstrap.** Confidence intervals are bootstrapped over the independent unit: recording session for A73, sequence for KITTI Tracking, near-duplicate image cluster for KITTI Object [27]. The pipeline uses 2,000 resamples with seed 17; the distance study uses 10,000 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L440]. Paired classification results use McNemar's test [28]; proportions use Wilson intervals [30].
5. **Post-hoc work is labelled** in the text and in the result file.

**Table 4.4. Test-set openings (17/11 log, with later changes).**

| Test set | Times opened | Changed anything after seeing it? | Consequence |
|---|---|---|---|
| CULane test | once per checkpoint locked on validation | no | independent |
| CULane test, CLRNet int8 | 1 | no (threshold fixed before) | independent |
| BDD100K line-type test (7,209 boundaries) | 2 | yes: threshold 0.54 tried after the first opening | gate stays NO-GO; second score is a sensitivity check |
| A73 line type (597 frames) | 1 | no (labels fixed before) | independent, one route |
| A73 lane change (11 sessions) | 4 | yes: labels, scorer and vote fixed | the first opening is official (G3 fail) |
| CARLA maps for lane events | 1 per map | Town15 used to design a rule after scoring | only Town12, Town11 and Town13 count as unseen |
| A73 object folds A/B | many (two-fold cross-evaluation) | the seven-class scoring was chosen after seeing numbers | seven-class numbers are post-hoc except D4-7c; the 850 sealed frames are unopened |
| KITTI Object test (358 images) | 3 plus 1 analysis-only access | no model choice was made on it | spent; new methods need new data |
| KITTI Tracking | for TTC, E1, E1b, and later replays of amendments 14 and 16 | yes: default corridor set to fixed after E1 (post-hoc) | descriptive only |
| nuScenes validation, 23 scenes | 1 | no (parameters fixed on KITTI before) | spent after this opening |
| BDD100K object test | 0 | none | kept for a final evaluation |
| CULane test for the lane student | 0 | none | not used |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L837-L849. The KITTI Tracking row adds the later replays [src: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L10] <!--changed: 1117=KITTI Tracking opened for TTC, E1 and E1b; why=amendments 14 and 16 replayed the KITTI sequences again; the protocol itself says KITTI has been used many times and results are descriptive-->.

The A73 evaluation segments of the warning study have their own rule, registered in amendment 75: the labels of new warning onsets are given by the owner on a blind page (no system name, order shuffled with seed 75) and are used for amendment 75 only [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.datasets_metrics.A73].

## 4.5 Training setup

### 4.5.1 Lane boundaries

Each of the three lane models kept the recipe of its official repository, since each architecture comes with its own tuned loss and schedule. What is shared is the hardware, the data, the seeds, the official CULane evaluator and the checkpoint rule (the last epoch, locked by hash on validation before the test set is scored) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L345]. Because the recipes differ, the comparison is between three complete systems, not between architectures alone.

**Table 4.5. Training settings of the three lane models (repository configurations, not paper settings).**

| Item | UFLD-R18 (B1) | LaneATT-R18 (B2) | CLRNet-R18 (V1) |
|---|---|---|---|
| Hardware | RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 | same | same |
| Seeds | 17, 29, 43 | 17, 29, 43 | 17, 29, 43 |
| Optimiser / learning rate | SGD 0.1, momentum 0.9 | Adam 3e-4 | AdamW 6e-4 |
| Schedule | multi-step (25, 38), warmup 695 iterations | cosine | cosine |
| Epochs / batch | 50 / 32 | 15 / 8 | 15 / 16 (paper: 24; reduced for memory) |
| Input | 288×800 | 360×640 | 320×800 |
| Checkpoint | last epoch | last epoch | last epoch |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L348-L355. The CLRNet learning rate and batch size are the repository configuration; the paper uses AdamW at 1e-3 and gives no batch size, and the UFLD paper uses Adam with a cosine schedule at 4e-4 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L26-L27]. {{MISSING: training log of CLRNet epochs 10 to 14 (the last epochs ran as resumed jobs that wrote no loss lines); looked: E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.json (epochs 0-9 only), README_CHO_QUAN.md item A4 (not answered)}}

### 4.5.2 Line type (C16) and lane events

C16 is a small CNN (0.37 M parameters for the three seeds together) on the 101-row boundary strip. It is an ensemble of three seeds combined with a counting rule (C4) and a vote over 5 frames per side, trained for 12 epochs with AdamW (learning rate 1e-3) and class-balanced sampling with seeds 0, 1 and 2, about 30 minutes per seed on a CPU; the threshold and best epoch were chosen on the calibration images [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L360]. The version chain was C13 (CARLA only), C14 (adding real BDD100K images), C15 (larger set, ensemble and a paint-ratio veto) and C16 (veto dropped); each step was compared on BDD100K validation or calibration images, never on the test set [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L360]. The lane-event state machine has an UNKNOWN state, so it stays silent when it is not sure (fail-closed); an event is raised when the lateral offset of a boundary at 5 m changes sign and stays changed for 0.5 s [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L363].

### 4.5.3 Object detector chain: D1, D4, D-b, D-d

The baselines are YOLOv10-N (B1) and YOLOv8s (B2), both trained on BDD100K with the same recipe: SGD, lr0 0.01, 50 epochs, batch 16, image size 640, COCO initialisation, seeds 17, 29 and 43 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L368]. The three "s" models were within seed noise (YOLOv8s 0.2989 ± 0.0012 over three seeds) and YOLOv8s was chosen as the base [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L120-L125] [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L42].

**Table 4.6. The version chain.**

| Version | Change | Notes |
|---|---|---|
| V2 / V3 | inference at 960; fine-tuning at 960 | 960 recovers about 2 points on BDD100K |
| V4 = D1 | + RFS (t = 0.2) | the PC detector; seeds 17, 29, 43 |
| remap rule | motorcycle called bicycle, and rider called pedestrian, are corrected after prediction | switched on only for Vietnamese video; set while looking at evaluation data, so remap-on results are not fully pre-registered [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L237-L239] |
| D4 | D1 fine-tuned on the 597 human frames plus automatic labels with an ignore mask, 10 classes | two folds, three seeds |
| D4-7c | the same on seven classes | decision rule written before training: replaces D1 only if the CI of the gain is above zero in both folds |
| R1 | D4-7c recipe at image size 1280 | accepted under the W2 rule; provisional |
| D-b | YOLO11n, BDD100K RFS, seed 17 | phone detector, TFLite fp16 at 544×960 |
| D-d | D-b recipe plus A73 fold A labels ×10, seed 17 | the phone default detector [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L15] |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L368-L374; E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L216-L308.

**Table 4.7. Training settings of D1 (from the run's args.yaml).**

| Setting | Value |
|---|---|
| Start weights | YOLOv8s trained at 640 (seed 17, best checkpoint) |
| Data | BDD100K pack with the repeat-factor list |
| Epochs / batch / image size | 12 / 16 / 960 |
| Optimiser | SGD, lr0 0.002, final factor 0.1, momentum 0.937, weight decay 0.0005, no warm-up |
| Augmentation | mosaic 1.0 (switched off for the last 3 epochs), horizontal flip 0.5, HSV jitter |
| Other | mixed precision, early-stop patience 5, seeds 17, 29 and 43 |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L378-L383.

The phone detector D-b was trained with the D1 recipe locked before training (30 epochs, lr0 0.002, image size 960) and exported to TFLite fp16 at 544×960; its registered gate was a TFLite mAP50 of at least 0.5673 on BDD100K validation over seven classes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L393] [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L291-L293]. Three other nano runs were trained in the same batch: D-a (YOLO26n), D-c (YOLO11n seed 29) and D-d [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L295-L300]. {{MISSING: results.csv and args.yaml of D-b, D-a, D-c and D-d (README_CHO_QUAN item A1/B1: epochs, lr0, imgsz and initialisation are taken from the E5 report, not from the run files); looked: C:/Users/Admin/Desktop/TASK 3/README_CHO_QUAN.md, E:/wt_app_test/docs/reports/object}}

### 4.5.4 Student lane model for the phone

The student is a UFLDv2 model at 800×320 trained against CLRNet-R18 as the teacher and exported with QDQ quantisation (16-bit, per channel) to the Hexagon HTP [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L394]. Its registered gate was a CULane validation F1 of at least 0.755368 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L394]. The deployed version after amendment 13 is `ufldv2s800_a13d2`: it adds A73 frames with pseudo-labels from CLRNet in which uncertain slots are ignored (ignore rules R1 to R3), a mix of CULane frames at twice the A73 frame count with ground truth and teacher distillation weight 0.25, AdamW 1e-4 with cosine schedule, batch 32, 8 epochs, BatchNorm frozen, seeds 17, 29 and 43 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]. The student training logs of the first versions were not kept in the repository. {{MISSING: training log, config and distillation loss weights of the 800×320 student and of the 640×256 student (README_CHO_QUAN items A2, A3, B2); looked: lane/exp-ufld-student-gpu branch, Drive ADAS/lane_student_gpu_20261110, E:/wt_app_test/docs/reports/lane}}

### 4.5.5 Distance and TTC

All distance methods use the pinhole relation Z = f·H/h and differ in how H is set. B1 uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m). B2 is DisNet [13], a 3×100 multilayer perceptron with three seeds. V2 fits an effective height per class, H_eff = median(Z·h/f) on the training day. V2-M (called `v2m` in the app) fits heights against the distance to the nearest corner, Z_near = Z − (l/2·|sin r_y| + w/2·|cos r_y|), after a reference error was found: KITTI's location.Z points to the box centre while f·H/h measures to the visible face; the fitted car height becomes 1.544 m against a true mean of 1.510 m [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L398-L401]. FUc adds the road-plane cue, calibrated per camera without labels and fused in log space; it was added after the first validation run, so its validation score is optimistic [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L402]. L1 and L2 are light learned heads on the geometric rungs, with settings fixed on KITTI only before nuScenes was opened [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L403]. The detector for the distance tables is YOLOv10s at 640, matched one to one at IoU 0.5, unless a table names D1 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L404].

TTC methods: LS-5 is a least-squares fit of ln h over the last 5 frames, TTC = 1/(d ln h/dt); EKF-h (`ekf_h`) is an extended Kalman filter per track with state [ln scale, r], r = 1/TTC, relative-acceleration process noise (sigma_a = 10, scaled by distance) and measurement noise sigma_e = 1.5, with innovation gating and hysteresis (off only above 3.2 s for Warning and 1.8 s for Critical, hold at least 0.5 s); its parameters were locked on 09/11/2026 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L409-L410]. T3 adds a second scale cue from KLT feature tracks [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L411]. The Chapter 3 design of the shipped stack (v2m, ekf_h, the `on40` TTC gate) is not repeated here.

### 4.5.6 Vehicle-type classifiers

Two yolo11s-cls heads are selected by the detector class: car (four size groups; CompCars [COMPCARS]) and truck (MIO-TCD [MIOTCD]); 50 % of the training crops are degraded to look like dashcam images. The first single-classifier version (v1) predicted a truck type for 66 % of BDD100K car boxes because truck classes came only from surveillance images and the model learned image domain, not type [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L177-L183]. The v2 validation top-1 on unseen models is 0.9105 for car and 0.9474 for truck [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L181-L182]. On BDD100K silver labels (agent-labelled) the accuracy is 0.810 for car and 0.785 for truck only after merging box truck and tractor, a merge chosen on the same silver set (n = 93), so the truck number is optimistic [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L184-L186]. In E1 (CARLA) the truck sub-type head was right on 0.31 of frames and the split truck prior was not adopted [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L202].

## 4.6 Metrics

**Table 4.8. Metrics used in this chapter.**

| Metric | Definition | Used for |
|---|---|---|
| F1 (CULane) | a predicted lane is correct when its IoU with a labelled lane is at least 0.5; F1 combines precision and recall | lane boundaries |
| Macro recall | mean recall over line-type classes | line type |
| G1 to G4 | event recall, event precision, correct direction, correct line type | lane events |
| G3 (phone) | share of frames where the phone's ego lanes agree with CLRNet on the PC | student lane model |
| mAP50, mAP50-95 | mean average precision at IoU 0.5, and averaged over IoU 0.5 to 0.95 | object detection (BDD100K) |
| AP7 | pooled AP50 over the 7 classes on A73 at confidence 0.25 or more, IoU 0.5, remap on; paired bootstrap over sessions (2,000 resamples, seed 17) | object detection on Vietnamese roads |
| Class accuracy | share of matched boxes (IoU 0.5 or more, class ignored) with the right class | object classes |
| IDF1, MOTA | identity F1 and multi-object tracking accuracy | tracking |
| AbsRel, delta < 10 %, bias | mean of abs(Z_hat − Z)/Z; share within 10 % error; signed relative error | distance |
| TTC MAE | mean absolute TTC error (s) on object-frames with ground-truth TTC at most 10 s | TTC |
| MiD | abs(log eta_hat − log eta)·10^4 with eta = 1 − dt/TTC | TTC (research rungs) |
| FCW precision, recall, false warnings per minute | warning frames against frames that need a warning (ground-truth TTC at most 2.7 s and inside the corridor) | KITTI replay |
| Agreement (fidelity) | how often a phone model agrees with its PC teacher on clips without labels | phone models |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L420-L432; AP7 definition E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L95-L98.

One name can hide several metrics. D1 has BDD100K mAP50 0.5849 over 10 classes but 0.6303 over 7 classes [src: D:/FA26AI71_d4/eval_d4/d1_bdd_val_same_settings.json#mAP50] [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L216-L217], and the pooled AP of the earlier D4 scorer (`a73-fold-ap-v1`, GT3c) is a different quantity from AP7 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L98]. Each table here states which.

## 4.7 Lane results

### 4.7.1 CULane baselines (Task 2)

**Table 4.9. CULane test F1, three seeds (17, 29, 43), against the published values.**

| Model | This work, mean ± std | Published | Gap |
|---|---|---|---|
| UFLD-R18 | 69.44 ± 0.10 [src: E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json#summary.UFLD-R18 (B1).test] | 68.40 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#culane_test_f1_percent.UFLD-R18] | +1.04 |
| LaneATT-R18 | 74.95 ± 0.39 [src: E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json#summary.LaneATT-R18 (B2).test] | 75.09 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L25] | −0.14 <!--changed: 1117=not stated in Chapter VI (Task 2 lane report: -0.18 against 75.13); why=stale_numbers.md, LaneATT paper Table 3--> |
| CLRNet-R18 | 79.14 ± 0.23 [src: E:/wt_app_test/docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json#summary.CLRNet-R18 (V1).test] | 79.58 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#culane_test_f1_percent.CLRNet-R18] | −0.44 |

Source: as tagged. Gaps are the difference of the two tagged columns.

The baselines were reproduced within −0.44 to +1.04 F1 of the published values, which is the registered reproduction check (RQ1). CLRNet was ahead of LaneATT by 79.14 − 74.95 = 4.19 points [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L595]. The training loss of the three models fell smoothly for all seeds; UFLD drops at epochs 25 and 38 where its schedule steps down; for CLRNet only epochs 0 to 9 were logged [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L586].

### 4.7.2 Line type and lane events

Line type passed on Vietnamese roads (A73 macro recall 0.991) and failed on BDD100K (0.946 against a registered gate of 0.95) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L596]. The BDD100K test was opened twice and the second score is a sensitivity analysis only (Table 4.4). Lane-change detection on 11 A73 sessions missed one of its four gates at the first, official scoring: correct direction 0.94 against 0.95 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L597]. The event-level lane gate cannot separate a good lane model from a bad one with the current reference, which holds only 6 events [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L748].

### 4.7.3 Lane on the phone

CLRNet gave 5.19 FPS in its first five minutes on the phone, so a UFLDv2 student at 800×320 was distilled [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L599].

**Table 4.10. Student lane model on the phone, registered gates (17/11 values).**

| Measure | Value | Gate | Verdict |
|---|---|---|---|
| CULane validation F1, quantised | 0.7685 | at least 0.755368 | PASS |
| Strict parity, phone vs PC, 300 CULane validation images | 0.9033 | CLRNet RFS: 0.9933 | FAIL |
| Lane latency on the phone, p50 | 23.11 ms | none | none |
| Agreement with CLRNet on the PC, A73 clip, per frame | 0.8435 (CLRNet on the phone: 0.8293) | at least 0.7793 | PASS |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L603-L607. A smaller 640×256 student passed its validation gate with two of three seeds only (mean 0.7557 ± 0.0059); it is weak evidence and was not used [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L609].

After the 17/11 report the lane model of the app default changed. Amendment 13 trained the student D2 (`a13d2`, Section 4.5.4) with registered offline gates on the A73 clip (G3 at least 0.8727, CULane validation F1 at least 0.758571); the owner approved it as the default lane model [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L48] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.offline_gates]. On the interactive default, two 20-minute runs gave G3 = 0.943 and 0.951 against a gate of at least 0.90, and a top-gap of 5.3 px against at most 10 px [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L34-L35]. A later lane-label experiment (amendments 56 and 57) reported G3 0.9223 and CULane validation F1 0.7613 for its candidate in the early-stop regression check, which passed the no-regression gate (G3 at least 0.8727, F1 at least 0.7586) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_57.result_early_stop.c_regression]. In the team's error breakdown the largest share of the lane gap between phone and PC is quantisation and the phone runtime (0.1707), not the smaller model [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L689]. Lane jaggedness on the HUD was not fixed by any candidate under the registered gates, and the app keeps `lane_smooth v2` [src: E:/wt_app_test/docs/reports/app/lane_stability_methods.md#L71]. The detailed on-device frame-rate effects are in Chapter 5.

## 4.8 Object detection results

### 4.8.1 Selection on BDD100K (Task 2)

**Table 4.11. Detector selection, BDD100K validation mAP50-95 over 10 classes, 640, seed 17.**

| Model | mAP50-95 |
|---|---|
| YOLOv8s | 0.2999 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L115] |
| YOLOv10s | 0.2967 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L116] |
| YOLO11s | 0.2957 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L117] |
| YOLOv10-N (baseline 1) | 0.2461 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L118] |

Source: as tagged. The lead of YOLOv8s over YOLOv10s is +0.0026 (CI95 [+0.0001, +0.0051]) from only 500 resamples, one training seed per model and with the bootstrap run on the same validation split that picked each checkpoint, so the ranking is within seed noise [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L120-L125]. YOLOv8s at 960 reaches 0.3199 and fine-tuned at 960 (the D1 recipe) 0.3306 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L126]. The detectors scored 10 to 13 points below their COCO numbers because COCO and BDD100K differ; running at 960 recovered about 2.0 points [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L715]. D1 fine-tuning raised the validation mAP50-95 from 0.316–0.317 after epoch 1 to 0.330–0.332 at epoch 12 for the three seeds, and the curves flatten after epoch 9 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L587].

D1 on BDD100K validation (seven classes) reached AP50-95 0.3787 ± 0.0016 against 0.3432 ± 0.0017 for YOLOv8s [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L613]. The Object report quotes 0.3797 for D1 on seven classes [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L216-L217]. {{MISSING: reconciliation of 0.3787 ± 0.0016 (17/11, mean of three seeds) with 0.3797 (Object report, possibly one seed); looked: object_numbers.json, d1_bdd_val_same_settings.json (10-class only)}}

### 4.8.2 A73 evaluation: from GT3c to GT4

The most important change in the object results since the 17/11 report is the ground truth. AP7 is the pooled AP50 over seven classes at confidence 0.25. GT4 mined candidate boxes at confidence 0.15 but AP7 scores at 0.25: of the 1,687 objects added, 1,378 have a best member confidence below 0.25 and 1,445 have no same-label member at 0.25 or more. The cause of the AP7 drop is therefore the operating threshold, not small boxes, and the gap between models holds [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L17].

**Table 4.12. AP7 on the two A73 folds under the old (GT3c) and new (GT4) truth; D1 and D4-7c, three seeds each, remap on.**

| Item | Fold | GT3c | GT4 |
|---|---|---|---|
| D1 | A | 0.609 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.A.D1.mean] | 0.449 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.A.D1.mean] <!--changed: 1117=0.609 (GT3c, Task 2; the 17/11 text quotes AP50-95 0.615 for the same fold under another scorer); why=stale_numbers.md, GT4 adds agent verdicts--> |
| D1 | B | 0.598 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.B.D1.mean] | 0.436 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.B.D1.mean] <!--changed: 1117=0.598 (GT3c); why=stale_numbers.md--> |
| D4-7c | A | 0.649 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.A.D4_7c.mean] | 0.490 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.A.D4_7c.mean] <!--changed: 1117=0.649 (GT3c); why=stale_numbers.md--> |
| D4-7c | B | 0.660 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.B.D4_7c.mean] | 0.489 [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.B.D4_7c.mean] <!--changed: 1117=0.660 (GT3c); why=stale_numbers.md--> |
| D4-7c − D1 | A | +0.040 [−0.009, +0.109] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.A.D4_7c_minus_D1] | +0.041 [−0.002, +0.090] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.A.D4_7c_minus_D1] |
| D4-7c − D1 | B | +0.063 [+0.033, +0.091] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt3c.B.D4_7c_minus_D1] | +0.053 [+0.028, +0.074] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4.B.D4_7c_minus_D1] |

Source: as tagged; both truths named per column. Sensitivity with sure-only verdicts (GT4s): +0.048 [−0.003, +0.111] and +0.065 [+0.034, +0.092] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4s.A.D4_7c_minus_D1] [src: D:/FA26AI71_d4/d5/gt4_table_v1.json#gt.gt4s.B.D4_7c_minus_D1].

The registered rule for D4-7c required the CI of the gain to be above zero in both folds. It is above zero in fold B and contains zero in fold A under both truths, so the verdict is **not accepted** and unchanged by GT4 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L229]. The earlier 10-class fine-tune D4 gave +0.001 [−0.023, +0.025] in fold A under the old truth (D1 seed 17 only) and was also not accepted; its post-hoc GT4 rescore is +0.046 [+0.002, +0.096] in fold A and +0.049 [+0.030, +0.066] in fold B, which is not a decision [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L225-L226]. Seed variance matters: the three D1 seeds alone range 0.598 to 0.632 AP on fold A (std 0.017), so single-seed claims were withdrawn and every later comparison uses three seeds and a paired bootstrap [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L240-L242]. Ablations on the old truth: the ignore mask gave +0.061 (fold A) and +0.072 (fold B), both with CI above zero, the strongest single finding; training on human labels only (no silver labels) was equal to D4 on fold B; and the silver labels added nothing measurable [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L233-L236].

**W2 and R1.** W2 was pre-registered with the rule: AP7 gain over D1 with CI above zero on both folds, BDD7 mAP50-95 at least 0.3747 on every run, KITTI no-harm and a latency guard. R1 (the D4-7c recipe at 1280) gave AP7 0.4928 against D1 0.4360 in fold A (+0.0568 [+0.0227, +0.1036]) and 0.4799 against 0.4213 in fold B (+0.0586 [+0.0410, +0.0935]) under GT4w2, so R1 is accepted, provisionally [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L253-L258]. Most of the gain is the A73 fine-tune, not the larger input: R1 − D4-7c is +0.0167 [+0.0075, +0.0375] in fold A and +0.0066 [−0.0032, +0.0301] in fold B. Two caveats: the latency guard was reworded after the D1 latencies were known (it passes on the total reading, 7.56 ms against 8.48 ms, and fails on the inference-only reading) and every R1 run starts from D1 seed 17 while the D1 arm averages three seeds [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L261-L267]. R5 (drop pedestrian and bicycle) was a NO-WIN: motorcycle AP drops by 0.011 in fold A and rider AP by 0.019 in fold B, above the allowed 0.010 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L271-L272].

### 4.8.3 The phone detectors D-b and D-d

**Table 4.13. Teacher detector on the PC and student detector on the phone (17/11 values; BDD100K validation, seven classes).**

| Measure | D1 on the PC | D-b on the phone |
|---|---|---|
| Parameters | 11,139,470 | 2,591,790 |
| GFLOPs | 64.49 | 8.30 |
| mAP50, BDD100K validation | 0.6303 | 0.5748 |
| mAP50, same scoring script, 95 % CI | 0.6073 [0.5943, 0.6220] | 0.5629 [0.5498, 0.5777] |
| Latency p50 (forward pass on the PC; in-app det_ms on the phone) | 7.03 ms | 63.75 ms |

Source: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L622-L626.

The student has 4.30 times fewer parameters and 7.77 times fewer GFLOPs and loses 0.0444 mAP50 [−0.0641, −0.0247]; it passed its registered gate (0.5748 against 0.5673) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L628]. A further distillation at 448×800 (O2) reached 0.5513 and failed the gate [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L628]. D-d (D-b recipe plus A73 fold A labels) reached 0.5788 TFLite mAP50 and passed the gate [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L300]. On the held-out A73 fold B (299 frames that D-d never saw; GT4w2, provisional), AP7 is 0.4217 for D-d against 0.3479 for D-b (+0.074, CI above zero), and D-d matches the BDD-only D1 (difference +0.0004 [−0.0146, +0.0322]) but stays below R1 (0.480) [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L305-L308]. This is one seed per nano arm: weak evidence. On A73 clips without labels the fidelity of the phone detector to D1 was below its registered threshold for every candidate in the 17/11 set (F13 0.4201 against 0.4616); this measures fidelity to the teacher, not accuracy [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L629]. Every nano run's pedestrian AP50 is 0.06 to 0.07 below D1 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L303-L304].

### 4.8.4 Per-class results and confusion

The weakest classes on A73 are pedestrian and bicycle (AP50 0.29 and 0.27), not the rare BDD100K classes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L616]. The confusion matrix of D1 on fold B (IoU 0.5, confidence 0.25) shows why: of the riders the detector matched, 107 were called pedestrians; 49 motorcycles were called bicycles; and 67 background boxes were called pedestrian, which adds to false alarms [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L686]. A rider sits on a motorcycle in most Vietnamese street scenes, which BDD100K rarely shows. On the earlier old-truth rescoring, D4.1 raised rider AP from 0.529 to 0.725, motorcycle from 0.545 to 0.659, pedestrian from 0.218 to 0.275 and bicycle from 0.022 to 0.085, and lowered car from 0.854 to 0.788 [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L204-L210]. The remap rule (rider called pedestrian when seated on a two-wheeler) added +0.013 AP to D1 [src: E:/wt_app_test/docs/reports/review2/Object_Review2_FA26AI71.md#L145].

Figures 4.1 to 4.6 show the training curves, the A73 fold results, the per-class AP, the confusion matrix and the CULane baselines. The confusion matrix and per-class AP come from the Review 2 analysis, whose truth is the pooled human review objects (GT3c-era), not GT4 [src: E:/wt_app_test/docs/reports/review2/charts/object_failures.json#note]. They are redrawn from data files listed in `frag/base_figures.md`.

![Figure 4.1. Training loss of the three lane models on CULane (median per quarter epoch, three seeds).](charts/fig_train_lane.png)

![Figure 4.2. Training of D1 and of the detector baselines (BDD100K validation, 10 classes).](charts/fig_train_object.png)

![Figure 4.3. AP7 of D1, D4-7c and R1 on the two A73 folds under GT3c and GT4.](charts/fig_object_a73.png)

![Figure 4.4. Per-class AP50 of D1 on BDD100K validation and on A73 fold B, and confusion matrix of D1 on fold B (IoU 0.5, confidence 0.25).](charts/fig_object_perclass.png)

![Figure 4.5. Confusion matrix of D1 on A73 fold B.](charts/fig_confusion_a73.png)

![Figure 4.6. CULane test F1 of the three lane baselines against their papers.](charts/fig_lane_culane.png)

## 4.9 Tracking results

The tracker and detector size were selected on KITTI sequences 0000 to 0010 and reported on 0011 to 0020 under `tracking_protocol_v2`. YOLOv8s at 960 with BoT-SORT reached selection IDF1 0.8726 and report IDF1 0.7117 with MOTA 0.6419, against report IDF1 0.7068 for ByteTrack at 640 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L143-L145]. The gate TRK-01 passed. The fine-tuned 960 detector tied with the COCO-initialised one inside the tracker and was not adopted, and downscaling the camera-motion compensation to save CPU lowered held-out IDF1 from 0.717 to 0.705, so it was rejected (negative result) [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L148-L150]. BoT-SORT costs 22.1 ms per frame against 7.2 ms for ByteTrack on the laptop CPU, which is part of why the integrated PC pipeline misses 30 fps [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L151-L152]. The distance and TTC study uses ByteTrack [12] and the phone app uses its own lightweight tracker [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L390]. {{MISSING: tracker algorithm of the phone app (README_CHO_QUAN item B3: IoU-greedy or Kalman); looked: C:/Users/Admin/Desktop/TASK 3/README_CHO_QUAN.md, E:/wt_app_test/apps/android (not read in this chapter)}}

On the pipeline side, the INT-01 gate (29.5 fps for the parallel pipeline) was not met: 17.9 fps on the RTX 4060 laptop and 29.2 fps on the RTX 5060 Ti [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L164-L165]. The detector at 960 with TensorRT FP16 passed RT-01 (p95 7.67 ms against 12 ms) on the RTX 4060 [src: E:/wt_app_test/docs/reports/object/FA26AI71_Object_Report.md#L160]. The 17/11 text gave about 48 FPS end to end on the RTX 5060 Ti and 14.3 to 18.1 FPS on the laptop [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L676]. {{MISSING: reconciliation of 17/11 "about 48 FPS" (KITTI frames, end-to-end p50 18.5 ms) with INT-01 29.2 fps on the same GPU (different pipeline and clip); looked: report_1117.md#L676, FA26AI71_Object_Report.md#L164-L165}} The timing results are for Chapter 5.

## 4.10 Distance and TTC accuracy

All distance and TTC results below are on KITTI (LiDAR ground truth) or nuScenes, or are agreement with a teacher model; there is no ground truth for distance or TTC on Vietnamese roads. Every A73 number for them is an agreement, not an accuracy [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L726].

### 4.10.1 Detector effect on TTC (Task 2 and W0)

In the integrated pipeline on 18 KITTI sequences, swapping YOLOv10s for D1 lowered the TTC error by 0.185 s [−0.276; −0.128], and distance stayed level [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L648]. A later detector-only study (W0, all 21 KITTI Tracking sequences, imgsz 960, TTC from the Theil-Sen slope of ln h over 1 s) gives a different comparison: the model labelled `base` has a TTC MAE of 0.937 s and D1 minus base is +0.070 s [+0.036, +0.111], i.e. D1 is slightly worse than that model on this measure [src: E:/wt_app_test/docs/key_numbers.json#ttc_mae_base] [src: E:/wt_app_test/docs/key_numbers.json#ttc_mae_d1_minus_base]. These two results compare different detector pairs on different sequence sets and metrics definitions, and both are kept. <!--changed: 1117=D1 lowers TTC error by 0.185 s vs YOLOv10s (18 sequences); why=W0 study, key_numbers.json ttc_mae_d1_minus_base, different pair (D1 vs the model labelled base) and 21 sequences-->  {{MISSING: identity of the model labelled `base` in D:/FA26AI71_d4/w0/box_for_ttc_v2.json (the note names it only as base, sha256 b8df7a7b...); looked: box_for_ttc_v2.json note, key_numbers.json}}

### 4.10.2 KITTI replay on the PC and on the phone

**Table 4.14. Range and TTC on the 21 KITTI Tracking training sequences on the PC (D1 + ByteTrack, amendment 14; descriptive because KITTI was used many times).**

| Range / TTC | AbsRel | TTC MAE (s) | Coverage | FCW P | FCW R | False warnings / min |
|---|---|---|---|---|---|---|
| v2m / filter (= app) | 0.0934 | 0.645 | 0.733 | 0.655 | 0.621 | 1.35 |
| D5 (math) / filter | 0.0875 | 0.643 | 0.732 | 0.654 | 0.645 | 1.43 |
| D5 / T3 | 0.0875 | 0.595 | 0.742 | 0.679 | 0.711 | 1.13 |
| L1 (model) / T3 | 0.0876 | 0.596 | 0.742 | 0.671 | 0.697 | 1.20 |
| L1 / OX-M | 0.0876 | 0.739 | 0.695 | 0.542 | 0.616 | 1.95 |

Source: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L15-L21. Confidence intervals are bootstrap over sequences (2,000, seed 17). D5 against v2m on AbsRel: [−0.0135; −0.0005]; T3 against the filter on TTC MAE: [−0.0768; −0.0169].

D5 (a distance method from the team's v13 study that uses the road-plane and size cues together) was therefore better than v2m on the PC with a CI below zero. On the phone, 16 KITTI clips, the app default detector D-d with v2m and `ekf_h` gives AbsRel 0.0905, TTC MAE 0.628 s, coverage 0.733, FCW precision 0.438 and recall 0.709, with 2.69 false warnings per minute; AbsRel by class is Car 0.078, Pedestrian 0.070, Truck 0.146, Van 0.198, Cyclist 0.254 [src: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L25-L34]. Porting D5 to the phone gave AbsRel 0.0869 (CI of the difference [−0.0104; +0.0032]) and 2.92 false warnings per minute: the registered gate failed on two counts (the CI upper bound is not below zero and false warnings rose), so D5 did not pass on the phone and the app keeps v2m [src: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L83-L94]. T3 was better on KITTI on the PC but lost one real, near-threshold warning (560 s) on A73 and was not adopted (amendment 15 also gave NO-GO) [src: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L55-L56] [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L50]. The gap between PC and phone comes from the detector (D1 against D-d) and the set of sequences (21 against 16), not from how the app feeds boxes to D5: the Kotlin port matched Python on 16 of 16 sequences within 1e-5 relative [src: E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L109-L114].

**Table 4.15. 17/11 phone replay table (16 KITTI sequences, one change at a time) compared with the later default.**

| Configuration | AbsRel | TTC MAE (s) | Warning F1 | Warning recall | False warnings / min |
|---|---|---|---|---|---|
| Original app (size prior, range-slope TTC) | 0.0997 | 37.23 | 0.0958 | 0.1455 | 3.27 |
| TTC replaced by EKF-h | 0.0998 | 0.60 | 0.4983 | 0.6636 | 2.92 |
| Distance replaced by V2-M | 0.0896 | 47.44 | 0.0923 | 0.1364 | 3.27 |
| V2-M and EKF-h (17/11 default stack) | 0.0896 | 0.60 | 0.5102 | 0.6818 | 3.04 |
| Later default D-d + v2m + ekf_h (amendment 14 baseline) | 0.0905 <!--changed: 1117=0.0896; why=detector changed from the 17/11 replay detector to D-d, range_ttc_v13.md step 2b--> | 0.628 <!--changed: 1117=0.60; why=same--> | not reported | 0.709 <!--changed: 1117=0.6818; why=same--> | 2.69 <!--changed: 1117=3.04; why=same--> |
| Interactive default with `on40` TTC gate (amendment 16) | not reported | not reported | not reported | 0.709 | 1.637 <!--changed: 1117=3.04; why=amendment 16 made the on40 gate part of the interactive default--> |

Source: first four rows C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L636-L641; later default row E:/wt_app_test/docs/reports/app/range_ttc_v13.md#L28-L30; last row E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L28-L30.

The 17/11 finding stands: the app's original TTC, taken from the slope of the distance history, was not usable (MAE 37.23 s), EKF-h brought it to 0.60 s and passed its gate, V2-M passed its gate and FUc had the lowest AbsRel (0.0792) but failed on warning recall, so it is not the default [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L643-L644]. The KPI target for phone KITTI false warnings (at most 1.0 per minute) is **not met** by the default (1.637 per minute); recall 0.709 meets its target of at least 0.70 and missed events 2 of 10 meet the target of at most 2 of 10 [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L28-L30].

![Figure 4.7. Distance, TTC and warning on the phone, KITTI replay.](charts/fig_kitti_replay.png)

![Figure 4.8. Warning precision and recall with and without an ego corridor (KITTI tracking, 95 % CI).](charts/fig_e1_corridor.png)

### 4.10.3 The ego corridor on KITTI (E1)

Without a corridor, 97.6 % of the warnings were false, mostly on parked cars and vehicles in other lanes; a fixed corridor raised warning precision from 0.024 to 0.619 with recall 0.858, and the corridor built from the detected lane failed its registered rule (recall 0.748) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L649-L650]. Without a corridor 4,613 of 4,788 warnings (96.3 %) were raised on objects outside the ego path [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L687]. The E1 default corridor was set to fixed after the first run, so E1 is post-hoc and descriptive.

### 4.10.4 nuScenes cross-dataset check (research rungs)

Every method was tuned on KITTI only and the nuScenes validation set (23 scenes) was opened once [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L653]. With D1 boxes and the nearest face as ground truth, the camera-invariant head L2 reaches AbsRel 0.1031 against 0.1389 for plain similar triangles; for TTC the KLT-augmented EKF-h (T3) reaches 57.4 MiD (×10^-4) against 73.2 for EKF-h and 246.1 for the two-frame box ratio [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L654-L655]. Plain similar triangles stayed the best method for pedestrians (AbsRel 0.0662 with ground-truth boxes) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L688]. On KITTI validation with ground-truth boxes the FUc-based residual head L1 reaches a car AbsRel of 0.0787 against 0.0997 reported for DistFormer [34]; this KITTI split was used many times, so the comparison is descriptive, and on nuScenes our numbers are zero-shot while DistFormer was trained there, so the two are not comparable [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L656]. The nuScenes check covers only 23 scenes [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L739].

![Figure 4.9. Distance and TTC rungs on nuScenes after tuning on KITTI only (95 % CI).](charts/fig_v12_nuscenes.png)

## 4.11 Two-wheeler range (amendment 73, brief)

A probe on the CARLA capture showed that the two-wheeler lead is detected as class `rider` in 97 % of rows, and that `rider` maps to the KITTI Cyclist height prior of 1.761 m, which includes the bicycle [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.registered]. Amendment 73 changed one prior: class `rider` gets its own height prior. On KITTI Tracking, 425 rider-Cyclist matches in 6 sequences gave H_rider = 1.504 m (sequence bootstrap 95 % interval 1.41 to 1.59 m); the old prior gave a median +17 % range error on KITTI riders [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.calibration]. Gate G1 (CARLA, rider minus car median signed relative range error at most 0.10 in both gap bins) passed: 0.312 to 0.055 below 10 m and 0.290 to 0.088 between 10 and 20 m. Gate G2 (no harm on the 11 A73 segments) failed: false level 1 or higher rose from 24.20 to 25.88 per hour (within the 1.10 limit), false audible from 8.40 to 8.74 per hour (within the limit), but 1 valid threat was lost (segment 20261004_132657, label at 706.1 s) against a limit of 0, and 5 false onsets were added on 4 segments [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.G1_range] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.G2_no_harm_A73]. The overall verdict is FAIL and the rider prior is not used in the phone comparison [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.gate]. The protocol's reading: a correct shorter range lets more rider tracks inside the 40 m gate and lowers the closing estimate, so a range fix alone is not enough without re-tuning the range-based gates [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.result.reading]. The limits are that KITTI cyclists ride bicycles while Vietnamese riders ride scooters and motorbikes, and that CARLA rider assets are synthetic [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_73.limits].

## 4.12 Summary of registered perception gates

**Table 4.16. Registered gates of the perception components and their outcomes.**

| Component | Gate | Result |
|---|---|---|
| Lane | CULane reproduction of baselines (RQ1) | reproduced within −0.44 to +1.04 F1 (Table 4.9) |
| Lane | Student validation F1 at least 0.755368 | PASS (0.7685) |
| Lane | Student strict parity | FAIL (0.9033) |
| Lane | Per-frame agreement with CLRNet at least 0.7793 | PASS (0.8435) |
| Lane | Line type on BDD100K test at least 0.95 | FAIL (0.946) |
| Lane | Lane-change correct direction at least 0.95 (A73, first opening) | FAIL (0.94) |
| Object | D4-7c replaces D1 (CI above 0 in both folds) | not accepted (fold A CI contains 0, GT3c and GT4) |
| Object | R1 (W2 rule) | accepted, provisional (GT4w2) |
| Object | R5 (drop two classes) | NO-WIN |
| Object | Phone detector mAP50 at least 0.5673 | PASS (0.5748) |
| Object | Fidelity to D1 on A73 (F13) | FAIL (0.4201 against 0.4616) |
| Tracking | TRK-01 | PASS |
| Distance | V2-M replaces the app prior (KITTI replay) | PASS |
| Distance | FUc replaces the app prior | FAIL on warning recall |
| Distance | D5 replaces v2m on the phone (amendment 14) | FAIL (two gates) |
| TTC | EKF-h replaces the app TTC (KITTI replay) | PASS |
| TTC | T3 replaces ekf_h (amendment 14 and 15) | NO-GO |
| Range | Rider prior (amendment 73) | FAIL (G2) |
| Pipeline | INT-01 at least 29.5 fps | FAIL (17.9 on RTX 4060; 29.2 on RTX 5060 Ti) |

Source: lane, object, TTC rows from C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L697-L708; later rows as tagged in Sections 4.8, 4.10 and 4.11. The gates for frame rate and the web service are in Chapter 5 and in the SE chapters. {{SE_SECTION: web service load-test gate}}
