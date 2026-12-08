# Appendix C. Detail moved out of the body

These tables and passages were cut from the chapters to keep the body short. They are complete and unchanged except for heading numbers, and each part names the section it came from.

## C.1 Chapter 2: background


### C.1.1 Published COCO accuracy of the detectors we started from

These numbers come from the model authors' benchmarks and are not comparable with our BDD100K numbers: the detectors scored 10 to 13 points lower on BDD100K than on COCO in our own runs.

| Model | COCO val mAP50-95 (published) |
|---|---|
| YOLOv10-N [9] | 38.5 |
| YOLOv8s [10] | 44.9 |
| YOLOv10s [9] | 46.3 |
| YOLO11s [10] | 47.0 |

Source: values as in the 17/11 report and the paper-value file of the Task 2 report.

### C.1.2 The YOLO family

YOLOv8 and YOLO11 are released by Ultralytics [10] (version 8.4.171 used); they share a loss of box regression, classification and distribution focal loss. YOLOv10 [9] removes non-maximum suppression at inference by training with two assignment heads. YOLO26 was announced on 14/01/2026 and also removes NMS; its speed figures are the vendor's and were not checked [24].

### C.1.3 Recipe history of the lane baselines

The training settings that earlier reports called "the paper recipe" for CLRNet (learning rate 6e-4, batch 24) and UFLD (SGD 0.1, multi-step schedule) are the settings of the official code repositories. The CLRNet paper uses AdamW with learning rate 1e-3 and gives no batch size; the UFLD paper uses Adam with a cosine schedule and learning rate 4e-4. The LaneATT value 75.13 of earlier tables is the CLRNet authors' re-measurement; the LaneATT paper reports 75.09. Source: [src: docs/reports/final/stale_numbers.md#L25-L27].

### C.1.4 Published-numbers detail

- DistFormer [34] reports a car AbsRel of 0.0997 on KITTI.
- Pedestrian studies define "far" as at most 30 px and "near" as at least 80 px box height [DOLLAR]; the KITTI Moderate level used in our range study requires a box height of at least 25 px [KITTIOBJ].
- Euro NCAP car-to-car protocols (CCRs, CCRm, CCRb) [NCAPC2C] were inspiration for the CARLA scenarios only and are not used as a compliant test.
- Open-source systems: commits used are Vehicle-CV-ADAS d292461, Lyne-ADAS 09da6dc and self-driving-ish b9f72be. Not usable: IVBSS production radar systems (no released model or data), Baidu Apollo (no FCW module), and a reference app named "Lilly" (not found).
- flowpilot port check: 6.8 % median relative lead-range error. open-adas weights could not be downloaded, so the rule was tested on synthetic boxes only.
- The 17/11 report cited an IVBSS-like figure of about 3 warnings per hour for a smartphone-app study and about 0.04 per hour for openpilot (comma blog, 2018); neither has a verified bibliographic entry in the repository, so both were removed from Chapter 2.

## C.2 Chapter 3: system and method


### C.2.1 Training settings of the three lane models

The three lane models were trained with the configuration of their official repositories. Hardware, data, seeds, evaluator (official CULane) and checkpoint rule (last epoch, locked by hash on validation before the test set is scored) are shared. Because the recipes differ, the comparison is between three complete systems, not between architectures alone.

Table C.2.1. Which recipe was each lane model trained with?

| Item | UFLD-R18 | LaneATT-R18 | CLRNet-R18 |
|---|---|---|---|
| Hardware | RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 | same | same |
| Seeds | 17, 29, 43 | 17, 29, 43 | 17, 29, 43 |
| Optimiser and learning rate | SGD 0.1, momentum 0.9 (repository configuration; the paper uses Adam, cosine, 4e-4) | Adam 3e-4 | AdamW 6e-4 (repository configuration; the paper uses AdamW 1e-3) |
| Schedule | multi-step (25, 38), warm-up 695 iterations | cosine | cosine |
| Epochs and batch | 50 / 32 | 15 / 8 | 15 / 16 (repository configuration 24, reduced for memory; the paper gives no batch size) |
| Input | 288×800 | 360×640 | 320×800 |
| Checkpoint | last epoch | last epoch | last epoch |

Source: [src: docs/reports/final/stale_numbers.md#L1; offrepo:report_1117]

### C.2.2 Training settings of the lane student

The student is trained in two stages on CULane. Stage 1 uses ground truth only (30 epochs, AdamW 1e-3 with a one-cycle schedule, batch 32). Stage 2 adds a KL term towards a Gaussian (σ = 1 cell) around the teacher's lane position, with weight 0.25 chosen on validation with seed 17. The teacher predictions come from the CLRNet-R18 ONNX model run through the app path on all 88,880 CULane training images. The domain fine-tune D2 runs 8 epochs with seeds 17, 29 and 43. It ignores three kinds of uncertain pseudo-label slots: a candidate with a score in [0.15, 0.4) (R1), an empty ego slot below 10 m/s (R2), and the rows below a short ego lane (R3). Each epoch mixes the A73 frames with twice as many CULane frames. The deployed file is the QDQ export with 16-bit activations and 8-bit per-channel weights (27,916,776 bytes). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]

### C.2.3 Training settings of the PC detector D1

The baselines YOLOv10-N [9] and YOLOv8s [10] were trained on BDD100K [14] with one recipe: SGD, lr0 0.01, 50 epochs, batch 16, image size 640, COCO initialisation [11], seeds 17, 29 and 43. YOLOv8s was the base because the three "s" models were within seed noise of each other and YOLOv8s exported most reliably. Each later version fixes one observed error: inference at 960 for small objects, fine-tuning at 960, and repeat-factor sampling [18] with t = 0.2 (our choice; LVIS used 0.001).

Table C.2.2. Which settings produced the PC detector D1?

| Setting | Value |
|---|---|
| Start weights | YOLOv8s trained at 640 (seed 17, best checkpoint) |
| Data | BDD100K pack with the repeat-factor list |
| Epochs, batch, image size | 12, 16, 960 |
| Optimiser | SGD, lr0 0.002, final factor 0.1, momentum 0.937, weight decay 0.0005, no warm-up |
| Augmentation | mosaic 1.0 (off for the last 3 epochs), horizontal flip 0.5, HSV jitter |
| Other | mixed precision, early-stop patience 5, seeds 17, 29 and 43 |

Source: [src: docs/reports/final/stale_numbers.md#L1; offrepo:report_1117]

### C.2.4 Phone detector candidates

Four nano detectors were trained with the D1 recipe (30 epochs, lr0 0.002, image size 960), locked before training. The deployment gate G1 is a TFLite mAP50 of at least 0.5673 on BDD100K validation (seven classes); all four passed it. YOLO11n has 2.59 M parameters and 8.32 GFLOPs at 960×544.

Table C.2.3. Which phone detector candidates were trained?

| Run | Model | Data | Seed | Role |
|---|---|---|---|---|
| D-a | YOLO26n | BDD100K RFS | 17 | comparison |
| D-b | YOLO11n | BDD100K RFS | 17 | first phone default |
| D-c | YOLO11n | BDD100K RFS | 29 | seed check |
| D-d | YOLO11n | BDD100K RFS + A73 fold A ×10 | 17 | shipped detector |

Source: [src: offrepo:vault_e5_phone_students]

### C.2.5 Distance estimators

All estimators use Z = f·H/h and differ in how they set H per class.

- Rung B1 (distance; not the KITTI split or the ABBA arm of the same name) uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m).
- B2 and B2e are DisNet [13], a 3×100 multilayer perceptron, with three seeds averaged in B2e. It uses the ground-truth class even with detector boxes, so it is an optimistic reference.
- V2 fits an effective height per class, H_eff = median(Z·h/f), on the training day.
- V2-M (shipped as v2m) fits heights against the distance to the nearest corner, Z_near = Z − (l/2·|sin r_y| + w/2·|cos r_y|), which corrects the reference error of KITTI's centre-based location Z.
- FUc fuses V2-M with a road-plane cue in log space with inverse-variance weights and a per-camera offset calibrated without labels. It was added after the first validation run, so its validation score is optimistic. The PC pipeline keeps FUc.
- L1 (research) is a residual head on FUc, an ensemble of three seeds. L2 (research) is a camera-invariant head on the rung that also uses the box width, trained with seeds 17, 29 and 41; its int8 export is 3.49 MB (10.64 MB in fp32). Both were fixed on KITTI only, before nuScenes was opened.

[src: docs/reports/app/final_kpi_v1.md#L49]

### C.2.6 TTC filters

- app (raw): the app's original TTC from the slope of the range history; MAE 30.7 s on KITTI development. It is kept only as the NAIVE baseline.
- LS-5 (TTC): a least-squares slope of ln h over the last 5 frames, TTC = max(1/s − (w−1)/(2·fps), 0).
- EKF-h (shipped as ekf_h): Section 3.2.5. Parameters tuned on development sequences and locked on 09/11/2026. The state 1/TTC is the variable of the inverse-TTC thresholds of the CAMP FCW work [Kiefer2003].
- T3 (research): EKF-h plus a second scale cue from KLT feature tracks inside the box; NO-GO under on40.

[src: docs/reports/app/final_kpi_v1.md#L50]

### C.2.7 Line type and lane events (PC pipeline)

The line-type classifier C16 (a small CNN on a 101-row strip along each ego boundary, an ensemble of three seeds with a 5-frame vote) and the lane-event state machine (LANE_CHANGE, VIOLATION_SOLID, a fail-closed UNKNOWN state, 0.5 s persistence) belong to the PC pipeline. They do not change the collision warning level and are not part of the phone default chain. Their results are in Chapter 4. [src: docs/reports/final/capstone_drafts/ch4a_perception.md#L158]

## C.3 Sections 4.1 and 4.2: data and perception


### C.3.1 BDD100K integrity and class counts

Of the 40,000 training images added for line type (index 20,001 to 60,000), 14,650 had valid geometry, 15,965 had no buildable ego lane and 9,385 had no lane label. The locked test part of 9,863 images kept 3,637 images with 7,209 boundaries, so the line-type test covers only images where an ego lane can be built, which is also the only case in which the classifier runs in the pipeline. The rare class "dashed double" was dropped (251 training and 65 test boundaries) [src: offrepo:report_1117#L282-L283].

Detection uses the BDD100K 10-class pack, version 2 (69,863 train and 10,000 val images); version 1 was rejected because it had no pedestrian, motorcycle or bicycle boxes. Train instances per class: pedestrian 91,349, rider 4,517, car 713,211, truck 29,971, bus 11,672, train 136, motorcycle 3,002, bicycle 7,210, traffic light 186,117, traffic sign 239,686. The warning evaluation uses 7 of the 10 classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle) [src: offrepo:bdd_det_stats_v1#train.instances].

KITTI labels of type DontCare, Misc and Person_sitting were removed and the Moderate level applied (box height at least 25 px, occluded at most 1, truncated at most 0.3, nearest-face distance at least 1 m), which keeps 22,674 of 51,865 labels. Each image uses the focal length of its own calibration file (707.0 to 721.5 px) and the ground-truth distance is measured to the nearest face of the 3D box. After filtering, the KITTI Object days hold 17,531 training, 3,662 validation and 1,481 test objects. For nuScenes an object needs at least one LiDAR point in its box [src: offrepo:report_1117#L302-L320].

### C.3.2 Class imbalance and its treatment (training data only)

Table C.3.1. How was class imbalance measured and treated?

| Data | Imbalance | Treatment |
|---|---|---|
| BDD100K line type | single dashed : mixed = 29.8 : 1 | inverse-frequency oversampling (did not help; negative result) |
| BDD100K objects | car : motorcycle = 238 : 1 on the train set | repeat-factor sampling (RFS), t = 0.2, cap 4.0 |
| A73 objects | motorcycle + rider = 42 % of the 7-class boxes | human labels repeated x10, automatic labels x2 with an ignore mask |
| KITTI Object | Car : Tram = 52.5 : 1; objects beyond 60 m only 2.6 % | geometric method needs no balancing; per-class and per-distance results; DisNet weighted by 1/sqrt(frequency) |

Source: [src: offrepo:report_1117#L326-L329]

The ratio 238 : 1 is 713,211 / 3,002 = 237.6 on the train set; a separate review gives 236 : 1 on train plus val, and both are correct for their set. The 42 % share is the share of motorcycle and rider among the 7 safety classes of the human-labelled A73 and dashcam frames: 1,678 / (5,123 − 1,039 − 71) = 0.418. On the same basis BDD100K has (5,166 + 3,454) / 984,650 = 0.88 %; on all ten classes the shares are 33 % and 0.58 % [src: docs/reports/review2/Object_Review2_FA26AI71.md#L53-L60].

RFS repeats images with rare classes: the repeat factor is 2.473 for motorcycle, 1.974 for rider, 1.794 for bicycle, 1.246 for bus and 1.0 for the others, giving 78,904 list lines for 69,863 images. The threshold t = 0.2 is our choice; LVIS used 0.001 [18]. After RFS the motorcycle count rises from 3,002 to 7,402 boxes and the car count from 713,211 to 804,134 [src: offrepo:bdd_det_stats_v1#rfs_info].

Whether the treatment worked is a separate question. The PC detector D1 with RFS exceeded the version without it on BDD100K, but the RFS gain alone is unproven because the earlier version has one seed. The BDD-only control (12 more epochs on BDD100K from the same parent) lowered AP7 by 0.009 in fold A and 0.008 in fold B (GT4) [src: docs/reports/final/stale_numbers.md#L29-L30].

### C.3.3 Training settings

#### Lane models

Each of the three lane models kept the recipe of its official repository; shared are the hardware, data, seeds, the official CULane evaluator and the checkpoint rule (last epoch, locked by hash on validation before the test set is scored). The comparison is therefore between three complete systems.

Table C.3.2. Which settings were used to train the three lane models?

| Item | UFLD-R18 (B1) | LaneATT-R18 (B2) | CLRNet-R18 (V1) |
|---|---|---|---|
| Hardware | RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 | same | same |
| Seeds | 17, 29, 43 | 17, 29, 43 | 17, 29, 43 |
| Optimiser / learning rate | SGD 0.1, momentum 0.9 | Adam 3e-4 | AdamW 6e-4 |
| Schedule | multi-step (25, 38), warmup 695 iterations | cosine | cosine |
| Epochs / batch | 50 / 32 | 15 / 8 | 15 / 16 (paper: 24; reduced for memory) |
| Input | 288×800 | 360×640 | 320×800 |

Source: [src: offrepo:report_1117#L345-L355]

The CLRNet learning rate and batch size are the repository configuration; the paper uses AdamW at 1e-3 and gives no batch size, and the UFLD paper uses Adam with a cosine schedule at 4e-4 [src: docs/reports/final/stale_numbers.md#L26-L27]. The loss of CLRNet was logged for epochs 0 to 9 only, because the last epochs ran as resumed jobs that wrote no loss lines (limitation).

#### Line type and lane events

The line-type classifier (C16) is a small CNN (0.37 M parameters for three seeds together) on the 101-row boundary strip: an ensemble of three seeds, a counting rule and a vote over 5 frames per side, trained 12 epochs with AdamW (learning rate 1e-3) and class-balanced sampling, about 30 minutes per seed on a CPU. Threshold and best epoch were chosen on calibration images. The version chain was C13 (CARLA only), C14 (adding real BDD100K images), C15 (larger set, ensemble, paint-ratio veto) and C16 (veto dropped), each compared on validation or calibration images, never on the test set. The lane-event state machine has an UNKNOWN state and stays silent when unsure; an event is raised when the lateral offset of a boundary at 5 m changes sign and stays changed for 0.5 s [src: offrepo:report_1117#L360-L363].

#### Detector chain

The baselines YOLOv10-N and YOLOv8s were trained on BDD100K with the same recipe (SGD, lr0 0.01, 50 epochs, batch 16, image size 640, COCO initialisation, seeds 17, 29, 43) [src: offrepo:report_1117#L368].

Table C.3.3. How was each detector version obtained?

| Version | Change | Notes |
|---|---|---|
| V2 / V3 | inference at 960; fine-tuning at 960 | 960 recovers about 2 points on BDD100K |
| V4 = D1 | + RFS (t = 0.2) | the PC detector; seeds 17, 29, 43 |
| remap rule | motorcycle called bicycle and rider called pedestrian corrected after prediction | on for Vietnamese video only; set while looking at evaluation data, so remap-on results are not fully pre-registered |
| D4 | D1 fine-tuned on the 597 human frames plus automatic labels with an ignore mask, 10 classes | two folds, three seeds |
| D4-7c | the same on seven classes | replaces D1 only if the interval of the gain is above zero in both folds |
| R1 | D4-7c recipe at image size 1280 | accepted under the W2 rule; provisional |
| D-b | YOLO11n, BDD100K RFS, seed 17 | phone detector, TFLite fp16 at 544×960 |
| D-d | D-b recipe plus A73 fold A labels x10, seed 17 | phone default detector |

Source: [src: docs/reports/object/FA26AI71_Object_Report.md#L216-L308]

D1 settings: start from YOLOv8s trained at 640 (seed 17, best checkpoint); BDD100K pack with the repeat-factor list; 12 epochs, batch 16, image size 960; SGD, lr0 0.002, final factor 0.1, momentum 0.937, weight decay 0.0005, no warm-up; mosaic 1.0 (off for the last 3 epochs), horizontal flip 0.5, HSV jitter; mixed precision, early-stop patience 5, seeds 17, 29, 43 [src: offrepo:report_1117#L378-L383]. D-b used the D1 recipe locked before training (30 epochs, lr0 0.002, image size 960) and exported to TFLite fp16 at 544×960; three other nano runs were trained in the same batch (D-a, YOLO26n; D-c, YOLO11n seed 29; D-d). The epochs, lr0, image size and initialisation of these four runs are taken from the E5 report, because their results.csv and args.yaml files are not in the repository (limitation) [src: docs/reports/e5/E5_report.md].

#### Student lane model

The student is UFLDv2 at 800×320 distilled from CLRNet-R18 and exported with QDQ quantisation (16-bit, per channel) to the Hexagon HTP; the registered gate was CULane validation F1 of at least 0.755368. The deployed version adds A73 frames with CLRNet pseudo-labels in which uncertain slots are ignored (rules R1 to R3), a mix of CULane frames at twice the A73 count with ground truth and teacher distillation weight 0.25, AdamW 1e-4 with cosine schedule, batch 32, 8 epochs, BatchNorm frozen, seeds 17, 29, 43 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]. A smaller 640×256 student passed its validation gate with two of three seeds (mean 0.7557 ± 0.0059), which is weak evidence, and was not used. The training logs, configuration and distillation loss weights of the first student versions were not kept in the repository (limitation).

#### Distance, TTC and vehicle-type classifiers

All distance methods use Z = f·H/h and differ in how H is set. B1 uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m). B2 is DisNet [13], a 3×100 perceptron with three seeds. V2 fits H_eff = median(Z·h/f) per class on the training day. V2-M (v2m) fits heights against the distance to the nearest corner. FUc adds a road-plane cue calibrated per camera without labels and fused in log space; it was added after the first validation run, so its validation score is optimistic. L1 and L2 are light learned heads, fixed on KITTI before nuScenes was opened. TTC methods: LS-5 is a least-squares fit of ln h over 5 frames; EKF-h (ekf_h) is an extended Kalman filter per track with state [ln scale, r], r = 1/TTC, sigma_a = 10 scaled by distance, sigma_e = 1.5, innovation gating and hysteresis (off only above 3.2 s for Warning and 1.8 s for Critical, hold at least 0.5 s), parameters locked on 09/11/2026; T3 adds a KLT scale cue. The detector for the distance tables is YOLOv10s at 640, matched one to one at IoU 0.5, unless a table names D1 [src: offrepo:report_1117#L398-L411].

Detail of the distance and TTC ladder (Table 4.2.4). On the KITTI B1-eval tracks (D1 + ByteTrack, truth per ground-truth track, descriptive) the TTC error MiD (×10^4) is 156.8 [140.7, 174.8] for the two-frame ratio, 119.4 [101.0, 142.3] for LS-5, 94.7 [83.9, 107.8] for EKF-h and 77.0 [67.6, 87.7] for T3, with 253.1, 89.3, 44.7 and 44.7 false alert events per hour; the same ordering holds on nuScenes (246.1, 96.3, 73.2, 57.4). The paired difference T3 − EKF-h on nuScenes is −15.18 [−22.40, −8.44], and EKF-h − LS-5 is −17.10 [−23.64, −10.60]. For distance, the paired differences on nuScenes (D1 boxes, nearest-face truth) are V2-M − B1 +0.0039 [−0.0004, +0.0077], FUc − V2-M −0.0016 [−0.0086, +0.0042] and L2 minus the D4 rung −0.0321 [−0.0460, −0.0174]; D5 − D4 on 2,460 tracked boxes is −0.0027 [−0.0062, +0.0011]. Rungs B2 (DisNet) and V2 have no value in the repository files read for Table 4.2.4: DisNet appears only as a published number from another paper, which is not like for like. [src: offrepo:depth_v12_compare#L1]

Two yolo11s-cls heads are selected by the detector class: car (four size groups; CompCars) and truck (MIO-TCD), with 50 % of the training crops degraded to look like dashcam images. The first single classifier predicted a truck type for 66 % of BDD100K car boxes because truck classes came only from surveillance images. Version 2 reaches validation top-1 0.9105 (car) and 0.9474 (truck) on unseen models; on agent-labelled BDD100K silver labels 0.810 and 0.785, the truck figure only after a merge chosen on the same set (n = 93) and therefore optimistic. In CARLA the truck sub-type head was right on 0.31 of frames and was not adopted [src: docs/reports/object/FA26AI71_Object_Report.md#L177-L202].

### C.3.4 Detector selection on BDD100K

Table C.3.4. Which base detector was selected on BDD100K validation (mAP50-95, 10 classes, 640, seed 17)?

| Model | mAP50-95 |
|---|---|
| YOLOv8s | 0.2999 |
| YOLOv10s | 0.2967 |
| YOLO11s | 0.2957 |
| YOLOv10-N (baseline) | 0.2461 |

Source: [src: docs/reports/object/FA26AI71_Object_Report.md#L115-L118]

The lead of YOLOv8s over YOLOv10s is +0.0026 (95 % interval [+0.0001, +0.0051]) from 500 resamples, one seed per model, and with the bootstrap run on the split that chose each checkpoint, so the ranking is within seed noise. YOLOv8s at 960 reaches 0.3199 and fine-tuned at 960 (the D1 recipe) 0.3306; the fine-tuning curve rises from 0.316 to 0.317 after epoch 1 to 0.330 to 0.332 at epoch 12 and flattens after epoch 9. On seven classes D1 reached AP50-95 0.3787 ± 0.0016 against 0.3432 ± 0.0017 for YOLOv8s (17/11 report, mean of three seeds); the object report quotes 0.3797 for D1, whose seed count is not stated, so the two are not reconciled here [src: docs/reports/object/FA26AI71_Object_Report.md#L120-L126].

### C.3.5 Per-class results and confusion

On A73 the weakest classes are pedestrian and bicycle (AP50 0.29 and 0.27). The confusion matrix of D1 on fold B (IoU 0.5, confidence 0.25) shows 107 matched riders called pedestrians, 49 motorcycles called bicycles and 67 background boxes called pedestrian. A rider sits on a motorcycle in most Vietnamese street scenes, which BDD100K rarely shows. On the earlier truth, D4.1 raised rider AP from 0.529 to 0.725, motorcycle from 0.545 to 0.659, pedestrian from 0.218 to 0.275 and bicycle from 0.022 to 0.085, and lowered car from 0.854 to 0.788; the remap rule added +0.013 AP to D1. The per-class AP and confusion matrix come from the second review, whose truth is the pooled human review of the GT3c era, not GT4 [src: docs/reports/review2/Object_Review2_FA26AI71.md#L145-L210].

### C.3.6 Metric definitions

Table C.3.5. How is each metric defined?

| Metric | Definition | Used for |
|---|---|---|
| F1 (CULane) | a predicted lane is correct when its IoU with a labelled lane is at least 0.5; F1 combines precision and recall | lane boundaries |
| Macro recall | mean recall over line-type classes | line type |
| G1 to G4 | event recall, event precision, correct direction, correct line type | lane events |
| G3 (phone) | share of frames where the phone's ego lanes agree with CLRNet on the PC | student lane model |
| mAP50, mAP50-95 | mean average precision at IoU 0.5 and averaged over IoU 0.5 to 0.95 | detection on BDD100K |
| AP7 | pooled AP50 over 7 classes on A73 at confidence 0.25 or more, IoU 0.5, remap on; paired bootstrap over sessions (2,000 resamples, seed 17) | detection on Vietnamese roads |
| Class accuracy | share of matched boxes (IoU 0.5 or more, class ignored) with the right class | object classes |
| IDF1, MOTA | identity F1 and multi-object tracking accuracy | tracking |
| AbsRel, delta < 10 %, bias | mean of abs(Z_hat − Z)/Z; share within 10 % error; signed relative error | distance |
| TTC MAE | mean absolute TTC error (s) on object frames with true TTC at most 10 s | TTC |
| MiD | abs(log eta_hat − log eta)·10^4 with eta = 1 − dt/TTC | TTC research rungs |
| FCW precision, recall, false warnings per minute | warning frames against frames needing a warning (true TTC at most 2.7 s and inside the corridor) | KITTI replay |
| Agreement (fidelity) | how often a phone model agrees with its PC teacher on unlabelled clips | phone models |

Source: [src: offrepo:report_1117#L420-L432]

### C.3.7 External sets: depth ladder and published methods

The tables below come from the distance and TTC module of the project (module `Distance_TTC_v2`) and are read from its locked result files. Names used in this report map to the module's names as follows: B1 is D0 (similar triangles), V2-M is D1 (nearest-face height prior), FUc is D2 with the ground-contact cue, EKF-h is T2, LS-5 is T1, T3 is T2 with the KLT scale cue, L1 is the learned residual head on FUc and L2 the camera-invariant head. Parameters of D0 to D4, L1, L2 and T0 to T3 were fixed on KITTI only; nuScenes validation was opened once (v12) and later reused as a development set for OX-S; Argoverse 2 validation was opened once (v13).

**Table C.3.6.** Depth ladder on Argoverse 2 and nuScenes validation (AbsRel, lower is better; YOLO boxes, nearest-face truth, main classes)

| Rung | Argoverse 2 | nuScenes |
|---|---|---|
| D0 similar triangles | 0.1271 [0.1172, 0.1370] | 0.1389 [0.1151, 0.1651] |
| D1 nearest-face prior (V2-M) | 0.1249 [0.1128, 0.1378] | 0.1428 [0.1198, 0.1683] |
| D2 + ground-contact cue | 0.1190 [0.1091, 0.1295] | 0.1412 [0.1154, 0.1694] |
| D3 horizon from lanes | 0.1195 [0.1091, 0.1300] | 0.1415 [0.1176, 0.1690] |
| D4 box clipped at the image edge | 0.1193 [0.1090, 0.1300] | 0.1352 [0.1162, 0.1509] |
| L1 residual head | 0.1060 [0.0957, 0.1161] | 0.1210 [0.1036, 0.1366] |
| L2 camera-invariant head | 0.1091 [0.0978, 0.1201] | 0.1031 [0.0938, 0.1143] |
| L2-int8 (phone) | 0.1097 [0.0989, 0.1204] | 0.1058 [0.0972, 0.1162] |

On Argoverse 2 the nearest-face truth comes from annotated cuboids (no LiDAR), and the median nearest-face distance is about 59 m. The Argoverse 2 population is 67,098 objects (62,188 of the main classes) in 25 logs, of which 28,954 boxes are matched by the detector. Source: [src: GitHub origin/ttc/dev-oxs-v13-20261121 commit 856e08c8, results/v13/tables.md and results/v12/best_vs_paper.md]

**Table C.3.7.** Learned heads against published depth methods (AbsRel, lower is better; ground-truth boxes). The comparison is descriptive: conditions differ, and no claim of superiority is made.

| Method | KITTI 3DOP validation, Car | KITTI 3DOP validation, our 6 classes (paper: all but DontCare) | nuScenes validation |
|---|---|---|---|
| D0 similar triangles | 0.1328 [0.1254, 0.1428] | 0.1277 [0.1219, 0.1352] | 0.1293 [0.1090, 0.1501] |
| L1 residual head | 0.0787 [0.0766, 0.0811] | 0.0816 [0.0795, 0.0837] | 0.1079 [0.0951, 0.1239] |
| L2-int8 (phone) | 0.1116 [0.1082, 0.1160] | 0.1130 [0.1100, 0.1165] | 0.1265 [0.1120, 0.1420] |
| DisNet | 0.2649 | 0.2530 | 0.1847 |
| DistFormer | 0.0997 | 0.1039 | 0.1116 (without MoM); 0.0813 (with MoM) |

KITTI validation was opened many times, so the KITTI columns are descriptive. The truth is LiDAR p10 on KITTI and the 3D-box centre on nuScenes, where our prediction is the near face plus half the class-prior length. On nuScenes our heads are zero-shot (trained on KITTI only) and scored on 23 validation scenes (4,345 objects); the DistFormer and DisNet values are published, trained on nuScenes and scored on the full validation split. Source: [src: GitHub origin/ttc/dev-oxs-v13-20261121 commit 856e08c8, results/v13/tables.md and results/v12/best_vs_paper.md]

**Table C.3.8.** Published TTC models: published MiD and our rerun of the released checkpoints (per pixel, KITTI K-40, before the lock; MiD ×10^4, lower is better)

| Model | Published | Our rerun | Scored |
|---|---|---|---|
| Optical expansion, Yang and Ramanan [YangRamanan2020], KITTI-trained | 75.00 | 73.6 | per pixel, KITTI scene flow split K-40 |
| TPCV, Ling et al. [Ling2023], KITTI checkpoint | 42.84 | 39.3 | per pixel, KITTI scene flow split K-40 |

These published models are scored on every pixel, whereas the TTC rungs of Table 4.2.5 are scored per object through a track, so the two are not comparable and are not ranked. Source: [src: GitHub origin/ttc/dev-oxs-v13-20261121 commit 856e08c8, report/khoa_luan.md, appendix H.2]

## C.4 Sections 4.3 and 4.4: warning research


This part holds the detail tables and notes that Section 4.3 and Section 4.4 summarise. Table C.4.13 lists every candidate in one row; the sections below carry the numbers behind those rows, in the order of the protocol. "Amendment N" is the key `amendment_N` of `docs/reports/app/app_fps_protocol_v1.json`. S0 is the shipped stack (v2m range, ekf_h TTC, on40 gate, geo_hold lead), S12 is S0 plus the map gate, and B12 is S0 plus S12 with margin m = 2, the replay base of amendment 68. An onset is the moment a lead's warning level rises from 0 to at least 1; level 1 is a visual warning at TTC of at most 2.7 s and level 2 (audible) at TTC of at most 1.5 s. Table identifiers below are Appendix C identifiers (C.1 to C.11).

**Table C.4.1.** Where is the detail of each family of rows in Table C.4.13?

| Family in Table C.4.13 | Amendments | Section here |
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

### C.4.1 KITTI false warnings and the phone-PC gap (amendments 17-36)

After the first FPS work, the main open KPI was the KITTI false-warning rate on the phone: 1.637 false warnings per minute at recall 0.709 against a target of at most 1.0. Of the 14 false onsets, 7 were on cars and 7 on vulnerable road users (VRU). The common gate for the candidates below was: false at most 1.0 per minute or 25 % lower than the base, recall at least 0.70, and missed events not above the base. Table C.4.2 lists the candidates. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_19.problem] Keys: amendment_25.gate.

**Table C.4.2.** Candidates for lowering KITTI false warnings on the phone (amendments 17-35)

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

### C.4.2 A73 error analysis and the suppressors (amendments 37-48)

KITTI is not the road the app is meant for. From amendment 37 the false-warning work moved to real A73 drives with owner labels. The audit of amendment 37 also found that the hysteresis hold is counted in seconds, not frames, which corrected an earlier reading of the 5 Hz result. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.hysteresis]

**Baseline.** On three development segments (1.0 h) the owner labelled 107 onsets: 62 invalid per hour (Poisson 95 % 47.5 to 79.5), and in the city segment 100056 alone 53 of 82 onsets in 20 minutes were invalid. On comma2k19 (3.12 h, radar labels) the PC pipeline gave 5.12 false onsets per hour (2.93 to 8.32), and openpilot in its disengaged FCW mode gave 0 onsets. External fleet figures of about 0.07 per hour (IVBSS passenger cars) and 0.04 per hour (openpilot blog) are quoted in the false-warning report but use other definitions. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_45.rate] Keys: amendment_39d.result.ours.radar_4s, amendment_58.result_openpilot.fcw_c2k, docs/reports/app/fcw_false_warning_v37.md#L17-L18.

**Error analysis (amendment 45).** The owner grouped the 62 invalid onsets: 66 % oncoming vehicles or vehicles beyond a median strip, 27 % side-lane or road-edge vehicles, 6 % cut-ins or the ego changing lane. 94 % were vehicles from other lanes inside the ego-lane polygon on undivided city roads. No single-feature gate separated the groups: dropping onsets beyond 30 m removes 32 of 62 invalid and 1 of 36 valid threats, and dropping lateral offsets above 1.5 m removes 55 invalid and 21 valid threats (field `candidate_rules_vs_labels`). [src: docs/reports/app/fcw_false_warning_v37.md#L24] Keys: docs/reports/app/app_fps_protocol_v1.json#amendment_45.reading, docs/reports/app/app_fps_protocol_v1.json#amendment_45.

Table C.4.3 lists the suppressors and gates that followed. Each was registered with a zero-loss or near-zero-loss gate.

**Table C.4.3.** Suppressors and gates from the A73 error analysis (amendments 41-48)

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

### C.4.3 Onset gates S9-S16 and the map-gate row (amendments 49-63)

Amendment 48 left one physically motivated separator: oncoming traffic on the left that closes faster than the ego speed. Amendment 49 registered it as the **S9** gate (block a new onset when the 1 s closing speed exceeds the ego speed plus 9 m/s and the lead lies more than 1 m to the left, with calibrated lateral position) and set three gates: g1 on a fresh development segment (0 valid threats lost), g2 on KITTI (recall not lower) and g3 once on the A73 test segments (0 valid threats lost). Table C.4.4 lists S9 and the gates that followed it, S10 to S16, with the S12 result at the end. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_49.gates.g1_fresh_dev] Keys: amendment_49.gates.g2_kitti, amendment_49.gates.g3_a73_test.

**Table C.4.4.** Onset gates S9 to S16 and the S12 map gate (amendments 49-63)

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

### C.4.4 CARLA with real lane models (amendments 53, 54, 56, 57)

The error analysis said that the invalid onsets sit in the lane model's ego polygon. Four amendments asked whether CARLA can reproduce this failure and whether a better lane model removes it.

**Amendment 53.** The PC pipeline in CARLA used a geometric corridor and no lane model. Adding radar range and closing speed reduced false warnings by 43 % on the gate subset (7.25 → 4.14 per hour), against a gate of at least 50 % with a threat miss rate of at most 1 %. The miss rate was 81 % with and without radar. The verdict is FAIL. The lead was selected 2.05 s after the ground truth turned dangerous (median), with or without radar, so the bottleneck is path prediction, not range. The absolute miss rate is inflated by a ground truth that extrapolates constant velocity for 3 s, so only relative comparison is valid. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_53.result.gate_subset.camera_base] Keys: amendment_53.result.gate_subset.camera_radar_corridor_hw1, amendment_53.good_result_gate, docs/reports/app/carla_radar_tradeoff_v53.md#L6-L8, docs/reports/app/carla_radar_tradeoff_v53.md#L51.

**Amendment 54.** CARLA frames were run with the CLRNet lane model. G1 asked for at least three oncoming or adjacent false onsets to be reproduced. G2 asked that a camera gate removes at least half of them without more missed CCF (car crossing front) warnings. Table C.4.5 shows the results. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_54.result.G1] Keys: amendment_54.result.G2_camera.

**Table C.4.5.** CARLA with real lane models and the lane student (amendments 54, 56, 57)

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

### C.4.5 The combined test on the map-gate base (amendment 68)

**Amendment 68 (parity and the combined test).** Amendment 68 asked whether any earlier fix on top of S12 (B12), or a calibrated corridor (H1), could improve it. A lane-free Python mirror of the lead selection reproduced only 0.563 of the app's lead rows, because the A73 runs had lanes on. The lane-aware mirror matched 0.99983. All arms were scored by LOSO against B12, with unlabelled new onsets counted pessimistically and optimistically (Table C.4.6). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_68.addendum_68a.finding] Keys: amendment_68.addendum_68a.change.

**Table C.4.6.** Amendment 68: arms on the B12 base, LOSO against B12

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

### C.4.6 CARLA collisions with the app pipeline, no ego reaction (amendments 65 and 66b)

Amendments 65, 71 and 72 form a line of work on the app pipeline in CARLA, separate from the closed-loop study of Section 4.4. The ego does not react in pass 1, and the question is how much warning time the app gives before a collision. In a second pass a brake 1.2 s after the audible onset tests avoidance.

**Amendment 65 (setup and gate).** The owner asked for imminent cases simulated as real collisions. Four families were registered: LBRAKE (a lead that brakes hard, car and motorcycle), REVEAL (a lead cuts out and uncovers a stopped car), CUTIN and PED (a crossing pedestrian). The gate, on warnable episodes: G1 audible lead of at least 1.2 s in at least 80 %, G2 level-1 lead of at least 2.0 s in at least 80 %, G3 pass-2 avoided share of at least 70 %. Deviations registered before the first system number: Town13 was not installed, so the highway families moved to Town04; a crash is the collision sensor or a ground-truth gap of at most 0.5 m; a following car becomes a threat when it brakes; a pedestrian when it starts to move. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.families] Keys: amendment_65.gate, amendment_65.addendum_65a.reason, amendment_65.addendum_65b.crash, amendment_65.addendum_65b.threat_start, amendment_65.addendum_65c.threat_start_ped.

**Amendment 65 (result).** 336 episodes were planned and 324 were valid, and all 324 ended in a crash. 123 were warnable: PED 92, MOTOb 16, CCRb 8 and REVEAL 7. The result was FAIL on every gate, on the PC path and on the phone. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_pc.capture]

**Table C.4.7.** CARLA collisions, app pipeline, no ego reaction (amendment 65)

| Path | G1 (audible ≥ 1.2 s) | G2 (level 1 ≥ 2.0 s) | G3 (avoided) | Median lead time, level 1 / audible |
|---|---|---|---|---|
| PC replay | 0 / 123 | 0 / 123 | 0 / 123 | LBRAKE 1.00 / 0.65 s (8 of 24 matched); REVEAL 0.30 / 0.30 s (5 of 7); PED none matched |
| Phone, A73 on battery | 0 / 123 | 0 / 123 | uses the PC onset | LBRAKE 1.0 / 0.6 s (13 of 24 matched); REVEAL 0.4 / 0.4 s (5 of 7); PED none |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_pc.gate] Keys: amendment_65.result_pc.lead_times, amendment_65.result_phone.gate, amendment_65.result_phone.lead_times.

The PC-phone parity test also failed. All 13 episodes warned on both had audible onsets within 0.3 s, but the number of warned LBRAKE episodes differed (13 on the phone, 8 on the PC), because the PC replica picked the nearest lead in the corridor and the app uses `geo_hold`. An oracle with the same thresholds on ground-truth TTC gives a median lead of only 1.4 s (level 1) and 1.0 s (audible) for LBRAKE, and 2.3 and 1.45 s for REVEAL. Even a perfect TTC estimate cannot meet G1 or G2 with thresholds of 2.7 and 1.5 s, so the gate tests the threshold design as much as perception. In pass 2, 51 episodes had an audible onset, and in 48 of 49 highway episodes the brake at onset plus 1.2 s came after the pass-1 crash time. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_65.result_phone.parity] Keys: amendment_65.result_pc.oracle_reference, amendment_65.result_pc.pass2.

**Amendment 66b: a setup error.** The lead's lateral position used the principal-point row (360 px) as horizon, but the CARLA camera is pitched 3 degrees down, so the true horizon is at 326.46 px. Far targets got a lateral offset of 5 to 20 m and became the lead only near impact. Amendment 66b re-ran the 324 episodes with the corrected horizon, as a setup correction with no gate, leaving the amendment 65 numbers as recorded. G1, G2 and G3 were still 0 of 123. REVEAL improved (level 1 0.3 → 1.0 s, audible 0.3 → 0.9 s), LBRAKE did not (1.0 and 0.65 s). This is also the S12 default in CARLA, because S12 never fires there. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.why] Keys: amendment_66.66b_horizon_correction.reporting, amendment_66.result.66b, amendment_68.result_carla.result.

### C.4.7 ETTC (amendment 66a)

**ETTC (amendment 66a).** ETTC is the TTC under constant relative acceleration. The rule used the least-squares slope of the track's TTC over the last W seconds (W = 0.5 or 1.0 s) as the derivative. The gate had two parts: CARLA test G1 and G2 at least 0.15 above the amendment 66b base, and, on A73, level ≥ 1 invalid per hour at most 1.10 × S0 (26.21 → at most 28.83) and audible invalid per hour at most 1.10 × 9.75. The A73 part failed for both W without any CARLA run being needed. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.66a_ettc.gate]

**Table C.4.8.** ETTC on the A73 (amendment 66a)

| W (s) | Level ≥ 1 invalid per hour (limit 28.83) | Audible invalid per hour (limit 10.72) | Valid threats caught (S0: 87) |
|---|---|---|---|
| 0.5 | 67.88 | 16.13 | 82 |
| 1.0 | 56.46 | 16.47 | 78 |

Source: The verdict is FAIL: the derivative of a monocular TTC is too noisy on real drives. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_66.result.66a] Keys: amendment_66.result.verdict.

### C.4.8 CAMP inverse-TTC model (amendment 67)

**CAMP inverse-TTC model (amendment 67).** The CAMP FCW model of Kiefer et al. [Kiefer2003] uses three lead states (stationary, moving, braking) and an inverse-TTC style threshold, because accurate lead deceleration is hard to sense. It was ported with the published parameters, in two arms: C0 with lead acceleration zero and C1 with lead acceleration estimated from the slope of the lead speed. The gate was CARLA test G1 at least +0.15 over the 66b base and A73 audible invalid per hour at most 10.72, with imminent threats caught not below S0. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.model] Keys: amendment_67.arms, amendment_67.gate.

**Table C.4.9.** CAMP inverse-TTC model (amendment 67)

| Check | Gate | C0 | C1 | Verdict |
|---|---|---|---|---|
| CARLA test G1 share (audible ≥ 1.2 s), base 0 / 62 | base + 0.15 | not selected on dev | 5 / 62 = 0.08 | FAIL |
| A73 audible invalid per hour | ≤ 10.72 | 38.65 | 77.29 | FAIL |
| A73 level ≥ 1 invalid per hour (S0 26.2) | reported | 46.04 | 87.71 | reported |
| A73 valid threats caught (S0 87) | reported | 76 | 71 | reported |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.result.carla] Keys: amendment_67.result.a73, amendment_67.result.gate.

The CAMP model did lift the median audible lead on lead hard braking in CARLA from 0.65 to 1.3 s. But it alerts at about 59 m for a stopped lead at 50 km/h, which in Vietnamese mixed traffic quadruples the audible false rate. Its parameters come from a US closed-course study with passenger cars and were not refitted. For RQ2, an earlier warning costs false warnings that the rules cannot afford. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_67.result.carla] Keys: amendment_67.result.reading.

### C.4.9 New signals (amendment 69)

After amendment 68, no filter on the box and the TTC improved S12. Amendment 69 therefore tried four signals that do not depend on the box or the TTC. Each was an arm on the B12 base, with its gate registered before any number, scored by LOSO as in amendment 68. Table C.4.10 lists the arms. [src: docs/reports/app/new_signals_v69.md#L9-L10]

**Table C.4.10.** New signals (amendment 69)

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

### C.4.10 Tailgating tier (amendment 70)

Amendment 70 is a confirmation on data never used for the tier. The rule is fixed with no grid: the tier is on when headway (range divided by ego speed, with range from V2-M) is at most 0.8 s, ego speed exceeds 30 km/h and the condition holds for at least 1.0 s. The value h = 0.8 s and the cap of 8 per hour were chosen after the 69c numbers were seen. For that reason 69c was not re-scored as evidence, and the confirmation used the four A73 development segments that 69c had not used and a new CARLA capture with other speeds, gaps and seed (72 episodes). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.rule] Keys: amendment_70.why, amendment_70.data.

**Table C.4.11.** Tailgating tier, confirmation on unseen data (amendment 70)

| Gate | Rule | Result | Verdict |
|---|---|---|---|
| G_A73 | tier onsets per hour on the 4 dev segments ≤ 8 | 4 onsets in 1.33 h = 3.00 per hour (Poisson 95 % 0.82-7.68) | PASS |
| G_tailgate | share of colliding episodes with GT headway ≤ 0.7 s whose tier was on at t_c − 1.2 s ≥ 0.8 | 26 / 36 = 0.722 (median first on 6.1 s before impact) | FAIL |
| G_safe | share of episodes with GT headway ≥ 1.2 s whose tier was on before the lead brakes ≤ 0.2 | 0 / 24 | PASS |
| **Overall** | all three | G_tailgate fails | **FAIL** |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.G_A73] Keys: amendment_70.result.G_tailgate, amendment_70.result.G_safe, amendment_70.result.gate.

The descriptive split explains the failure. For cars the tier was on at t_c − 1.2 s in 12 of 12 episodes. For motorcycles it was on in 14 of 24: 2 of 8 at 40 km/h with a 5 m gap (6 never on), 8 of 8 at 60 km/h with a 5 m gap, and 4 of 8 at 60 km/h with an 8 m gap, where it came on 4.8 to 6.6 s before impact and went off again before t_c − 1.2 s. The mono range of a narrow two-wheeler is the limiting factor. The tier shipped visual only, off by default, and the footer discloses the failed gate. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.descriptive] Keys: amendment_70.result.reading, prototype_v2_alerts.tiers.tailgate, apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TailgateTier.kt:5-6.

### C.4.11 Closed-loop CARLA, version 1 (Town04)

The first version used the Town04 highway spawns and the same frozen rule E4 (box-scale TTC below 3.5 s for 2 frames, Section 4.4), which was selected with a tie-break override (amendment 1 of the v1 protocol) after no candidate met the false-warning bound. The deviation log says that the rule was expected to fail the FA gate and was tested once anyway. After the test, amendment 2 of the v1 protocol changed the scoring (a crash must be avoided by braking and without collision), and amendment 3 of the v1 protocol added post-hoc hazard-start rules, invalid early-brake runs and the exclusion of pedestrians from the avoidance denominators. The v1 counts were superseded, with no new captures. [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_protocol_v1.json#splits] Keys: offrepo:deviations_v1.json#deviations.

On rear-end cases at or below 50 km/h, 18 of 22 episodes were avoided under scoring v2 (rate 0.818). Under the conservative rescoring of amendment 3 of the v1 protocol it is 15 of 22 (0.682, Wilson 95 % 0.473 to 0.836), where 3 runs counted as invalid are counted as failed. False warnings were 2.05 per 10 minutes in CARLA (6 onsets in 29.31 min, interval 0.75 to 4.46) and 7.33 per 10 minutes on a 30-minute A73 test (32 onsets, of which 22 false, 10 unclear and none a true hazard; 18 of the false onsets were far vehicles). The gate was FAIL. A first examiner review scored the v1 methodology 4.5 of 10, and v2 was written to replace it with controlled scenarios. [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json#gate.rear_le50_avoid] Keys: offrepo:score3_test_highway_b1.0.json#summary.REAR_le50.denom_conservative, fa_carla_v2, fa_a73_test, gate.overall, offrepo:crash_protocol_v2.json#why.

**Table C.4.12.** Closed-loop collision avoidance, version 1 (Town04)

| Scoring | Rear-end ≤ 50 km/h avoided | Rate (Wilson lower bound) | False per 10 min (95 % interval) | Gate |
|---|---|---|---|---|
| scoring v2 | 18 / 22 | 0.818 | 2.05 [0.75, 4.46] | FAIL |
| rescoring of amendment 3 of the v1 protocol (3 invalid runs counted as failed) | 15 / 22 | 0.682 ([0.473, 0.836] Wilson 95 %) | 2.05 [0.75, 4.46] | FAIL (rear-end below 0.80) |

Source: [src: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json#gate]

### C.4.12 All candidate rows

**Table C.4.13.** Which candidate fixes passed their registered gate? (all 43 rows)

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

## C.5 Section 4.5: comparison with open-source systems


This part of Appendix C holds the tables and details that Section 4.5 cites but does not need in the body. Numbers are those generated by `scripts/ext75/ch4c_tables.py` from `docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json` and `a76_scores/score_a76b.json`, or taken from the score files named in each source line. Third-party code and models are stored outside git and are not part of the repository [src: app_fps_protocol_v1.json#amendment_75.storage].

### C.5.1 Systems compared: licences, commits and hashes

Table C.5.1. Which systems were compared, under which licence and at which commit?

| System | What it is | Licence | Commit or version | Where it ran here |
|---|---|---|---|---|
| OURS | Shipped pipeline: D-d detector, v2m range, ekf_h TTC, on40 gate, geo_hold lead, S12 gate; lane student UFLDv2 distilled from CLRNet-R18 | project code | branch `app/exp-test-20261110`; amendment 75 was registered at commit e64e2753 of this branch (2026-11-26); the S12 gate of the app is commit 26e9ae7; the phone runs replayed as OURS record no app commit or version; every run logs the same detector model hash d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f (variant 544x960_fp16_dd) and the same lane model hash 71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301, which identify the models but not the app code | PC replay (OURS_PC) and the Samsung A73 phone (amendment 74) |
| OP | openpilot v0.11.2 supercombo model (comma.ai) [OpenPilot] | MIT | 6939d172e85e3b91f16d90cc8de72e8f938cc196 (tag v0.11.2, dated 2026-10-14); the HEAD of the clone used equals the commit of the tag on GitHub | PC only; on-device numbers stay those of amendment 58c |
| FP | flowpilot f2 supercombo [FlowPilot] | GPL-3.0 | 59f5cf3ff0fb5ca7b483b146f3bf4fee30239410, dated 2024-05-17 | PC only |
| VCA | Vehicle-CV-ADAS: YOLO COCO detector and its own forward collision warning | GPL-3.0 | d292461aba91b4b3a8fef9231c76f45ede82165a, dated 2024-10-02 | PC (tier A and B); phone: model latency only |
| LYNE | Lyne-ADAS: Python port of its Kotlin forward collision warning, with its YOLOv8n Indian-roads model | MIT | 09da6dc762e6364ada2c5d7a1a3458cee5bd9ad0, dated 2026-11-25 | PC (tier A as LYNE_A, tier B as LYNE); phone as LYNE_PHONE (addendum 75c) |
| OADAS | open-adas: its danger-zone warning, run on our detector because its own weights are not available [OpenADAS] | MIT | 4b739267d5da402730fcec697b4c8646f39f8ac1, dated 2023-10-24 | PC, tier A only (OADAS_A) |
| SDI | self-driving-ish: YOLOX-nano and LapDepth; it has no warning rule of its own | Apache-2.0 | b9f72be7143a20212d33550bd23b54364019820b, dated 2022-02-12 | PC, tier B only; phone: model latency only |

Source: [src: docs/reports/final_RP_data/source_hashes.json#openpilot] for OP, FP, OADAS and the OURS model hashes; VCA, LYNE and SDI commits [src: offrepo:ext75_COMMITS.txt]; S12 commit [src: archive/cited_evidence/HANDOFF_2026-11-25_session-8a9cfe99.md#L54-L56].

Three points about the table. The Lyne-ADAS commit used is one day old at the time of the comparison, so the project is very young and its defaults may change. The open-adas port is not a run of the original weights; the original needs a calibration carpet and its CenterNet weights could not be downloaded, so the port uses our detector and a pinhole bird's-eye model from the dataset calibration (disclosed). OP and FP use their own supercombo model, whose training data include comma2k19, so they have a home advantage on that dataset.

### C.5.2 Implementation of tier A and tier B, datasets and registered metrics

Tier B detectors are the repository defaults: VCA uses Ultralytics yolov10n at 640 px, confidence 0.4, NMS 0.5; LYNE uses its YOLOv8n Indian-roads weights at 320 px, confidence 0.26 (0.40 times 0.65 from its Kotlin code), NMS 0.5; OURS_PC uses the D-d detector at 960 px. SDI runs through the same path; it has no warning rule, so it has no tier A [src: scripts/ext75/run_tierb.py#docstring].

The tier A rules were re-implemented from reading the source, with the file and line cited in the port. For VCA the warning is a median of the last five collision distances with a 1.5 m "WARNING" and a 3.0 m "PROMPT" threshold, and its distance comes from a pinhole formula with an uncalibrated focal length of 100 [src: scripts/ext75/vca_tiera.py#docstring]. For Lyne the Python port keeps its ground-plane range with a width prior, a looming least-squares TTC, and significance thresholds of 2 sigma (caution) and 3 sigma (brake). For open-adas a warning is reported as level 2 because it has one audible level [src: scripts/ext75/oadas_tiera.py#docstring].

Table C.5.2. Which datasets and metrics were registered for the comparison?

| Dataset | Used for | Metrics (registered) |
|---|---|---|
| A73 drive, 11 evaluation segments | Real driving with owner labels | False level >= 1 per hour and false audible per hour (exact Poisson 95 %), valid threats caught out of 87, imminent warnings, PPV (Wilson) |
| CARLA, episodes of amendments 65 / 66b and 71 | Controlled collisions | Warning lead time, NHTSA pass per trial, range error by class |
| KITTI Tracking, 21 sequences (LiDAR) | Range and TTC accuracy | Range AbsRel and delta < 10 %, TTC MAE, FCW precision and recall, false warnings per minute |
| comma2k19, 188 segments (radar) | Radar-label check | Lead range error against radar, false onsets per hour by radar TTC, hard-brake recall out of 4 |
| Runtime | Cost | ms per frame on the same PC GPU and model size; phone numbers only where measured |

Source: [src: app_fps_protocol_v1.json#amendment_75.datasets_metrics].

### C.5.3 Lead range against radar (comma2k19)

Lead rows are matched to the nearest radar sample within 0.1 s; only samples with radar status and distance between 10 and 60 m are used [src: scripts/ext75/c2k_score.py#docstring].

Table C.5.3. How far is the lead range of each system from the radar range on comma2k19?

| System | Tier | Matched pairs | Median abs error (m) | Median relative error | Median signed error (m) |
|---|---|---|---|---|---|
| OP | B | 98173 | 1.97 | 0.059 | 1.81 |
| FP | B | 98518 | 2.36 | 0.068 | 2.11 |
| OURS_PC | B | 4524 | 1.25 | 0.085 | 0.87 |
| LYNE | B | 3924 | 1.22 | 0.086 | 0.82 |
| VCA | B | 4234 | 1.71 | 0.119 | 1.48 |
| SDI | B | 4936 | 2.84 | 0.234 | 1.09 |
| LYNE_A | A | 36688 | 3.77 | 0.106 | -1.44 |
| VCA_A | A | 13991 | 25.88 | 0.897 | -25.88 |
| OADAS_A | A | 280 | 18.74 | 1.59 | 17.85 |

Source: [src: docs/reports/final_RP_data/a75_scores/OURS_PC_c2k_score.json#lead_range_vs_radar] and the other `*_c2k_score.json` files of the same folder.

The pair counts differ by more than an order of magnitude between systems. OP and FP write one lead row per frame at 20 Hz [src: scripts/ext75/op_tierb.py#docstring], while the other systems run at 10 Hz and write a lead row only while they have a lead. So the medians are not computed on the same set of moments. The VCA_A error is almost the whole distance, with a negative sign (range too short), which matches the uncalibrated focal length in its distance formula. OADAS_A has 280 pairs; its row is not a stable estimate.

### C.5.4 KITTI tracking replay and tier A on KITTI

The KITTI replay uses the 21 training sequences with LiDAR range as reference. The scorer is the same for all systems (`kitti_replay_score_v1`, match IoU 0.5, 10 fps, warning at 2.7 s, bootstrap over sequences with 2000 resamples and seed 17). The scorer's registered bootstrap was not used to compare systems here [src: app_fps_protocol_v1.json#amendment_75.datasets_metrics.KITTI].

Table C.5.4. How accurate are range and forward-collision warnings on the 21 KITTI sequences? "Range n" is the number of range matches; "n/a" means the scorer returned no value (no TTC pair was matched).

| System | Tier | Range n | AbsRel | delta < 10 % | TTC MAE (s) | FCW precision | FCW recall | False warnings per min |
|---|---|---|---|---|---|---|---|---|
| OURS_PC | B | 24868 | 0.0949 | 0.671 | 1.57 | 0.625 | 0.763 | 2.63 |
| LYNE | B | 13377 | 0.1019 | 0.626 | 2.20 | 0.549 | 0.623 | 2.85 |
| VCA | B | 17375 | 0.0981 | 0.638 | 1.92 | 0.774 | 0.742 | 1.20 |
| SDI | B | 20914 | 0.145 | 0.51 | 2.66 | 0.561 | 0.602 | 4.06 |
| LYNE_A | A | 782 | 0.1811 | 0.286 | n/a | 0.109 | 0.12 | 0.90 |
| VCA_A | A | 2213 | 0.8671 | 0.0 | n/a | 0.039 | 0.689 | 5.41 |
| OADAS_A | A | 142 | 0.0404 | 0.993 | n/a | 0.014 | 1.0 | 0.15 |

Source: [src: offrepo:week_runs_a75_kitti_score.json] (one `kitti_score.json` per system, key `variants.metrics`).

Notes on Table C.5.4. The tier B rows use the same range and TTC code (`pc_prior`, `pc_ekf_h`), so differences between them come from the detector and the box quality. The tier A rows use each system's own range ("native"), and the number of range matches is far smaller. The OADAS_A AbsRel of 0.0404 rests on 142 matches and cannot be compared with the other rows; its precision of 0.014 shows that nearly all of its warnings are false. The number of FCW ground-truth positives also differs between systems because it counts only ground truth that the system's boxes matched.

### C.5.5 Lyne-ADAS on the phone: harness and disclosed deviations

The Lyne-ADAS L1 pipeline was ported to the phone (addendum 75c). It copies the Kotlin sources of fusion, inference, configuration, performance, calibration and logging byte for byte into a separate module, and replaces only the camera by a video frame source that decodes the A73 clip in real time. Lyne's own tier selector, detector provider, backend order, scheduler, thermal policy and fusion engine run unchanged. The user interface, CameraX, GPS, IMU and audio are not used. Disclosed deviations: LiteRT 1.4.2 instead of 1.0.1; geometry fixed to the calibrated A73 values with height auto-calibration off; speed taken from the ego CSV; blocked-lens suppression off. The run used the six segments of amendment 74, one run each, battery only, with a fan [src: app_fps_protocol_v1.json#amendment_75.addendum_75c.deviations_disclosed].

The frame rate, frame time, dropped share, thermal minutes and battery of OURS, NAIVE and LYNE_PHONE are in Chapter 5 and are not repeated here. Their frame times are not like for like: for OURS and NAIVE the value is the 95th percentile of the app's total frame time, for LYNE_PHONE it is Lyne's own fusion-frame latency, and Lyne's phone path uses an int8 detector at an input size of 256 on NNAPI with half of the offered frames dropped [src: docs/reports/final_RP_data/a75_scores/LYNE_PHONE_runtime.json#per_run].

### C.5.6 Model latency

VCA, SDI and open-adas are desktop Python pipelines with no Android build. Only the latency of their models can be measured on the phone, with the benchmark activity on ONNX Runtime CPU (fp32, 4 threads), and it is reported as model latency, not as a pipeline run. Each model ran in two passes of three runs; each run is 300 timed inferences after a warm-up. The device is a Samsung SM-A736B on battery (the charger was never connected in any run), and the thermal status was 0 at the start of the benchmark session [src: docs/reports/final_RP_data/a75_phone_bench/phone_bench.log].

Table C.5.5. What is the model latency of the desktop-only projects on the Galaxy A73 CPU? Each cell is the median over the three runs of the pass of the run's p50 or p95. "Max thermal status" is the highest Android thermal status seen in any run of the model (0 = none, 1 = light, 2 = moderate).

| Model | Size (MB) | Pass 1 p50 (ms) | Pass 1 p95 (ms) | Pass 2 p50 (ms) | Pass 2 p95 (ms) | Max thermal status |
|---|---|---|---|---|---|---|
| VCA YOLOv10n (COCO, 640x640) | 9.4 | 104.0 | 106.6 | 109.8 | 111.3 | 1 |
| SDI YOLOX-nano (480x640) | 3.7 | 44.0 | 45.1 | 44.2 | 45.4 | 1 |
| SDI UFLD CULane (288x800) | 178.1 | 194.4 | 202.4 | 195.6 | 203.9 | 2 |
| SDI LapDepth LDRN (256x512) | 294.1 | 1579.1 | 1716.1 | 1590.4 | 1993.5 | 2 |

Source: [src: docs/reports/final_RP_data/a75_phone_bench/vca_yolov10n_p1.json#runs] and the other model files of the same folder (pass 1 and pass 2).

Reading the table: the p50 of the two passes agrees within about 6 % for every model, so the medians are repeatable; the p95 of LDRN differs by 16 % between the passes (1716 and 1994 ms), so tail values of the slowest model are less stable. Only YOLOX-nano (about 44 ms, 23 Hz) and VCA YOLOv10n (about 105 to 110 ms, 9 to 10 Hz) are fast enough for a 10 Hz pipeline on the phone CPU; the lane model of SDI runs at about 5 Hz and the depth model LDRN at 0.6 Hz (about 1.6 s per frame), so a full SDI pipeline could not run in real time on this phone CPU. The thermal status rose to 2 on the two largest models, which is a sign that the long runs already throttle slightly. These are ORT CPU numbers. They are not comparable like for like with the app, whose detector runs on the GPU (LiteRT, 72 ms in the amendment 58 measurement) and whose lane model runs on the HTP (18.7 ms) [src: archive/cited_evidence/HANDOFF_2026-11-25_session-8a9cfe99.md#L61-L63]; the ratio only gives a scale. Open-adas has no model of its own here, so it has no row.

The same models were also timed on the PC GPU (RTX 5060 Ti, WSL), neural models only, 20 warm-up and 200 timed calls on real A73 frames, run alone, and the post-processing of the Python ports is reported separately [src: scripts/ext75/bench_runtime.py#docstring]. The repository does not record a check that no other GPU job was running.

Table C.5.6. What is the model latency of every compared model on the PC GPU?

| Model (PC GPU) | p50 (ms) | p95 (ms) | Size (MB) |
|---|---|---|---|
| OURS D-d detector (YOLO11n, 960) | 7.22 | 12.42 | 5.5 |
| OURS lane student UFLDv2 800x320 (fp32 ONNX) | 5.55 | 7.48 | 109.1 |
| VCA YOLOv10n COCO (640) | 5.45 | 6.60 | 5.9 |
| VCA lane UFLD v1 CULane 288x800 | 4.98 | 5.77 | 178.1 |
| LYNE YOLOv8n Indian roads (320, squashed) | 5.09 | 12.71 | 6.2 |
| SDI YOLOX-nano 480x640 | 7.35 | 12.12 | 3.7 |
| SDI LapDepth 256x512 (visualisation only) | 44.30 | 73.98 | 294.1 |
| OP supercombo v0.11.2 | 5.35 | 7.01 | 60.9 |
| FP supercombo f2 | 3.69 | 4.97 | 56.7 |
| LYNE fusion port (Python, per frame, CPU) | 0.06 | 0.07 | n/a |

Source: [src: docs/reports/final_RP_data/a75_scores/runtime.json].

The PC GPU numbers are 6 to 40 times smaller than the phone CPU numbers of Table C.5.5, but they come from different hardware and runtimes, so they are not a conversion factor, and the phone numbers are not derived from the PC ones (they are measured: amendment 74 for OURS, amendment 58c for OP and FP). On the PC every detector and both supercombo models take 3.7 to 7.4 ms at p50, so on this hardware the runtime of a single model does not separate the systems; only the LapDepth model of SDI (44.3 ms, used for visualisation only) is far slower.

### C.5.7 Sensitivity of the A73 comparison to the owner review and to batch b3

The registered rule keeps the earlier results as sensitivity rows [src: app_fps_protocol_v1.json#amendment_75.addendum_75h.sensitivity_rows]. Table C.5.7 gives, for the 11-segment systems, the estimate and the two threat-based metrics with the unreviewed labels, the reviewed labels, and the reviewed labels with b3. False warnings per hour change by at most 0.4 at each step. Valid threats caught and strict PPV rise from the unreviewed to the reviewed labels for the tier B systems, because the second labeller marked almost no threat developed; adding b3 changes them by one onset at most (SDI 80 to 79). They are the least reliable columns of Table 4.5.2, since they depend on who labels the threat flag. The one claim that changes with the label set is OURS against OURS_PC: the lower bound of the interval moves from 0.6 to 0.0 when b3 labels replace the nearest label of a few OURS onsets.

Table C.5.7. How much do the owner review and batch b3 change the A73 numbers? Each cell gives three values: unreviewed labels / reviewed labels / reviewed labels with b3 (the primary set).

| System | False level >= 1 per hour (estimate): unreviewed / reviewed / reviewed + b3 | Valid threats caught: unreviewed / reviewed / reviewed + b3 | Strict PPV: unreviewed / reviewed / reviewed + b3 |
|---|---|---|---|
| OURS | 27.2 / 27.2 / 26.9 | 96 / 97 / 97 | 0.50 / 0.51 / 0.51 |
| OURS_PC | 19.1 / 19.1 / 19.1 | 36 / 40 / 40 | 0.32 / 0.35 / 0.35 |
| OP | 1.1 / 1.1 / 1.1 | 12 / 16 / 16 | 0.60 / 0.80 / 0.80 |
| FP | 4.5 / 4.1 / 4.1 | 16 / 25 / 25 | 0.33 / 0.52 / 0.52 |
| LYNE | 17.5 / 17.5 / 17.2 | 59 / 78 / 78 | 0.34 / 0.44 / 0.44 |
| VCA | 18.8 / 18.4 / 18.4 | 44 / 54 / 54 | 0.31 / 0.37 / 0.37 |
| SDI | 17.2 / 16.8 / 17.2 | 62 / 80 / 79 | 0.29 / 0.37 / 0.36 |

Source: [src: docs/reports/final_RP_data/a75_scores/score_full.json#systems] (unreviewed), `score_reviewed.json` (reviewed) and `score_reviewed_b3.json` (reviewed with b3) in the same folder.

### C.5.8 CARLA, all columns

Table C.5.8. How do the 8 systems with a CARLA run warn in the warnable episodes? The 38 imminent episodes are the families LBRAKE, REVEAL and CUTIN. "Warned" is the share of episodes with a warning before the impact; the median lead counts an episode without a warning as 0 s; G2 is the share with level 1 at least 2.0 s before impact and G1 the share with an audible warning at least 1.2 s before impact. The pedestrian family has 92 episodes. "NHTSA overall" is the result on the NHTSA test set (LVS, LVM, LVD). OP and FP have no CARLA run.

| System | Warnable episodes | Level 1 warned before impact | Median lead L1 (s) | Audible warned | Median lead audible (s) | Level 1 >= 2.0 s (G2) | Audible >= 1.2 s (G1) | Pedestrian level 1 warned | NHTSA overall |
|---|---|---|---|---|---|---|---|---|---|
| OURS | 38 | 0.58 | 0.9 | 0.53 | 0.6 | 0.00 | 0.00 | 0.00 | FAIL |
| OURS_PC | 38 | 0.58 | 0.9 | 0.53 | 0.6 | 0.00 | 0.00 | 0.00 | FAIL |
| LYNE | 38 | 0.71 | 1.0 | 0.47 | 0.0 | 0.00 | 0.08 | 0.00 | FAIL |
| VCA | 38 | 0.60 | 0.9 | 0.53 | 0.6 | 0.08 | 0.03 | 0.00 | FAIL |
| SDI | 38 | 0.63 | 1.1 | 0.45 | 0.0 | 0.05 | 0.05 | 0.00 | FAIL |
| VCA_A | 38 | 0.60 | 0.2 | 0.60 | 0.2 | 0.00 | 0.00 | 0.58 | FAIL |
| LYNE_A | 38 | 0.55 | 0.1 | 0.50 | 0.1 | 0.00 | 0.00 | 0.00 | FAIL |
| OADAS_A | 38 | 0.92 | 0.8 | 0.92 | 0.8 | 0.08 | 0.34 | 0.41 | FAIL |

Source: [src: docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json#systems].

### C.5.9 History of the label addenda 75a to 75g

New warning onsets of all systems are clustered at 1 s and labelled by the owner on a page that shows no system name, with the order shuffled with seed 75 [src: scripts/ext75/label_blind.py#docstring]. Eight addenda were registered; the last one (75h) was registered after the numbers of 75g had been seen, and says so (see Section 4.5.1).

- Addendum 75a. The onset counter of the earlier code counts an onset only on a level change between two consecutive lead rows. A system that writes no row while it has no lead then misses an onset after a gap (open-adas, which writes rows only while warning, showed zero onsets). The fix fills a level-0 row at every frame without a row and is applied to all systems. OURS onsets can therefore differ from amendments 59 to 74; those earlier numbers are not changed [src: app_fps_protocol_v1.json#amendment_75.addendum_75a].
- Addendum 75b. After 75a the new onsets of all systems merge into 984 clusters (715 without VCA tier A), far more than the 100 to 300 expected. The owner labels a prefix of k clusters of the shuffled list, which is a simple random sample. For each system, unlabelled onsets inside labelled clusters are counted with their labels; the rest get the system's sample shares (ratio estimate). In the end the whole list was labelled, so k reached 983 of 984 (cluster x75_0060 has no label in either half) and the estimate equals the count for every system except those with unlabelled supplementary onsets. Intervals combine a cluster bootstrap (2000, seed 75) with the segment bootstrap. At least k = 200 is needed before the A73 comparison is reported; below that only a pessimistic bound (unlabelled counted invalid) and an optimistic bound (unlabelled counted neutral) are reported [src: app_fps_protocol_v1.json#amendment_75.addendum_75b].
- Addendum 75c. Lyne-ADAS also runs on the phone (Section C.5.5) [src: app_fps_protocol_v1.json#amendment_75.addendum_75c].
- Addendum 75d. The owner noticed many warnings on far, non-closing leads. Under the IVBSS rule these are "valid, no threat developed", which counts as neutral and enters neither false per hour nor PPV, so a system that warns often on far leads is not penalised. The label page therefore gets an optional "nuisance" flag. Two secondary metrics are added: nuisance per hour, and strict PPV (valid threat divided by all labelled onsets, including neutral). They are shown beside the primary metrics and cannot turn a primary verdict [src: app_fps_protocol_v1.json#amendment_75.addendum_75d].
- Addendum 75e. Clusters x75_0001 to x75_0500 were labelled by the owner and x75_0501 to x75_0984 by a second person. On the same random cluster order the share of threat = y among valid labels was 112 of 363 in the first part and 3 of 338 in the second, while the invalid share was similar (26 % and 30 %). The difference is attributed to the labellers, not to the data. The registered rule makes the owner's review of the second labeller's labels the primary label for 501 to 984, and asks for the agreement between the two and for the unreviewed results as a sensitivity row [src: app_fps_protocol_v1.json#amendment_75.addendum_75e].
- Addendum 75f. The review exists (484 clusters). The rule was registered before any reviewed number or agreement was computed. Agreement of the owner review with the second labeller on the 484 clusters: 99.6 % for the label (valid, invalid, unsure), Cohen's kappa 0.990. For valid-threat (valid and threat developed) the agreement is 86 %, kappa 0.070, because the owner marks 71 clusters as threat developed and the second labeller 3. For the nuisance flag among clusters both call valid without threat (269) the agreement is 97 %, kappa 0.900 [src: docs/reports/final_RP_data/a75_labels/agreement_75f.json#agreement_owner_review_vs_labeller2_0501_0984].
- Addendum 75g. The owner labelled batch b3, the 37 onsets of the Lyne phone run. It was registered before any score with b3 and assumed that only the Lyne phone rows and two unlabelled onsets of the ablation would change [src: app_fps_protocol_v1.json#amendment_75.addendum_75g].
- Addendum 75h (summarised in Section 4.5.1). The check of 75g failed: seven other systems changed, because the matching rule gives each onset the nearest label within 1 s over all label files and some b3 labels are nearer to an onset of another system than its earlier label. The rule was not changed. A rule that matches an onset only to labels of its own system was considered and not adopted, since it would change the rule after the results were seen [src: app_fps_protocol_v1.json#amendment_75.addendum_75h].

### C.5.10 Reference note

The ekf_h TTC of OURS and the NAIVE baseline (raw box-scale TTC) follow the box-scale idea of Dagan et al. [Dagan2004]. The comma2k19 dataset is [Comma2k19], the openpilot software [OpenPilot], and the IVBSS field test whose valid / invalid definition the labels follow [IVBSS2011].

## C.6 Chapter 5: deployment


### C.6.1 LiteRT runtime spike settings on the A73

Table C.6.1. How does the LiteRT setting change the p50 per call on the A73 (LiteRT 2.3.2, detector input 544×960)?

| Setting | Detector YOLO11n (ms) | Lane student (ms) |
|---|---|---|
| GPU, fp16 | 28.5 | 33.0 |
| GPU, default | 28.7 | n/a |
| GPU, fp16 with fp32 accumulation | 42.5 | 66.1 |
| GPU, fp32 | 60.5 | 43.4 |
| `npu` setting | 309.0 | 533.2 |
| Earlier LiteRT 1.4.2 bench, GPU (copies included) | 54.3 (tuned GPU) | 80.7 (fp16) |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2]. The spike timed `run()` only, with the input written once and the output not read back; its verdict was "not decided", so the table compares settings inside one spike and gives no app latency.

### C.6.2 What each detector latency figure times

Table C.6.2. Which operation does each detector latency figure measure?

| Figure | What is timed | Value (p50) |
|---|---|---|
| In-app `det_ms`, D-b | detector stage inside the running app | 63.75 ms |
| LiteRT 1.4.2 bench, tuned GPU | inference with copies | 54.3 ms |
| LiteRT 2.3.2 spike, GPU fp16 | `run()` only | 28.5 ms |
| PC forward pass, D1 teacher | PyTorch forward on the PC | 7.03 ms |

Source: rows 2-3 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2]; rows 1 and 4 [src: offrepo:report_1117]. The four figures are not one measurement and must not be compared.

### C.6.3 Detector and lane file sizes

The D-d TFLite fp16 file (`yolo11n_e5_544x960_fp16_dd.tflite`) is 5,397,928 bytes and the D-b file is 5,397,929 bytes. The lane QDQ file (`ufldv2s800_student_a13d2_qdq_u16_pc.onnx`) is 27,916,776 bytes. The int8 CLRNet file (`clrnet-r18.int8.backbone_neck.onnx`, 13,596,685 bytes) remains an app asset outside the default chain. [src: offrepo:app_build_assets]

### C.6.4 Runs behind each measurement

Table C.6.3. How many runs stand behind each deployment measurement?

| Measurement | Runs |
|---|---|
| FPS campaign, per variant (F0-F13) | 3 valid runs of 1200 s; F11U 1 run |
| FPS campaign, all valid runs | 40 (28 in the first campaign, plus 6 in amendment 2 and 6 in amendment 3) |
| Hot-phone ABBA (amendment 18) | 4 runs of 20 min (A1, B1, B2, A2) |
| Cool-phone ABBA G1 (default) | 2 runs (A1, A2) |
| OURS against NAIVE (amendment 74) | 6 runs per arm, 6 segments |
| Lyne-ADAS phone run (amendment 75) | 6 runs, same segments |
| CLRNet int8 on the A73 | 6 runs, 3 pairs, 300 timed images and 30 warm-up each |
| KITTI replay, PC-to-phone ladder | 1 run per rung, 16 clips |

Source: [src: docs/reports/app/app_fps_v1.json#n_valid] [src: docs/reports/app/final_kpi_v1.md#L31] [src: docs/reports/app/thermal_fps_v18.md#L7-L11] [src: docs/reports/final_RP_data/a74_runtime/runtime_74.json#OURS.runs] [src: docs/reports/app/pc_phone_ladder_v27.md#L22].

### C.6.5 Time at each thermal status, hot-phone ABBA

Table C.6.4. How is the time of each hot-phone run shared between thermal statuses, and what frame rate does each status give?

| Run | NONE (share / Hz) | LIGHT | MODERATE (cap p50 in brackets) | SEVERE (cap p50) |
|---|---|---|---|---|
| A1 (default) | 0.14 / 13.7 | 0.23 / 11.9 | 0.62 / 8.1 (12) | none |
| A2 (default) | 0.09 / 13.4 | 0.13 / 12.4 | 0.78 / 5.2 (5) | none |
| B1 (app_v10) | 0.11 / 13.7 | 0.23 / 12.2 | 0.57 / 8.3 (10) | 0.10 / 2.4 (2.5) |
| B2 (app_v10) | 0.07 / 13.2 | 0.14 / 12.3 | 0.33 / 8.6 (10) | 0.47 / 2.7 (2.5) |

Source: [src: docs/reports/app/thermal_fps_v18.md#L28-L31].

### C.6.6 Ladder v27: each rung swaps one part towards the phone

Table C.6.5. What does each rung of the v27 ladder (16 KITTI clips, on40 gate, scorer `pc_ttc_kitti.py`) change?

| Rung | What changes | Precision | Recall | False warnings per min | Missed events |
|---|---|---|---|---|---|
| L0 | PC: D1 at 960, ByteTrack, EKF-h, GeoCorridor | 0.717 | 0.743 | 0.935 | 0 of 10 |
| L1 | L0 with the phone detector D-d (Ultralytics, 960) | 0.695 | 0.817 | 1.403 | 1 of 10 |
| L2 | phone app with geo_hold lead | 0.583 | 0.827 | 1.637 | 1 of 10 |
| L3 | phone default (app lead) | 0.510 | 0.709 | 1.637 | 2 of 10 |

Source: [src: docs/reports/app/pc_phone_ladder_v27.md#L13-L16]. The v28 attribution of Section 5.3 replays the app's own warning logic and gives a different value for the same PC rungs (0.585 against 0.935 for the D1 baseline), because the scorer differs; the rows with the phone's own detections agree (1.637). Both ladders are single runs without a gate.
