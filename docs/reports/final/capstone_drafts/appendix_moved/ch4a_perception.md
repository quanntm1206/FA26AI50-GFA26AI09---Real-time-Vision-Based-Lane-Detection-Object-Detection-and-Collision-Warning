# Appendix C material moved from Sections 4.1 and 4.2

## C.4a.1 BDD100K integrity and class counts

Of the 40,000 training images added for line type (index 20,001 to 60,000), 14,650 had valid geometry, 15,965 had no buildable ego lane and 9,385 had no lane label. The locked test part of 9,863 images kept 3,637 images with 7,209 boundaries, so the line-type test covers only images where an ego lane can be built, which is also the only case in which the classifier runs in the pipeline. The rare class "dashed double" was dropped (251 training and 65 test boundaries) [src: offrepo:report_1117#L282-L283].

Detection uses the BDD100K 10-class pack, version 2 (69,863 train and 10,000 val images); version 1 was rejected because it had no pedestrian, motorcycle or bicycle boxes. Train instances per class: pedestrian 91,349, rider 4,517, car 713,211, truck 29,971, bus 11,672, train 136, motorcycle 3,002, bicycle 7,210, traffic light 186,117, traffic sign 239,686. The warning evaluation uses 7 of the 10 classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle) [src: offrepo:bdd_det_stats_v1#train.instances].

KITTI labels of type DontCare, Misc and Person_sitting were removed and the Moderate level applied (box height at least 25 px, occluded at most 1, truncated at most 0.3, nearest-face distance at least 1 m), which keeps 22,674 of 51,865 labels. Each image uses the focal length of its own calibration file (707.0 to 721.5 px) and the ground-truth distance is measured to the nearest face of the 3D box. After filtering, the KITTI Object days hold 17,531 training, 3,662 validation and 1,481 test objects. For nuScenes an object needs at least one LiDAR point in its box [src: offrepo:report_1117#L302-L320].

## C.4a.2 Class imbalance and its treatment (training data only)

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

## C.4a.3 Training settings

### Lane models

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

### Line type and lane events

The line-type classifier (C16) is a small CNN (0.37 M parameters for three seeds together) on the 101-row boundary strip: an ensemble of three seeds, a counting rule and a vote over 5 frames per side, trained 12 epochs with AdamW (learning rate 1e-3) and class-balanced sampling, about 30 minutes per seed on a CPU. Threshold and best epoch were chosen on calibration images. The version chain was C13 (CARLA only), C14 (adding real BDD100K images), C15 (larger set, ensemble, paint-ratio veto) and C16 (veto dropped), each compared on validation or calibration images, never on the test set. The lane-event state machine has an UNKNOWN state and stays silent when unsure; an event is raised when the lateral offset of a boundary at 5 m changes sign and stays changed for 0.5 s [src: offrepo:report_1117#L360-L363].

### Detector chain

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

### Student lane model

The student is UFLDv2 at 800×320 distilled from CLRNet-R18 and exported with QDQ quantisation (16-bit, per channel) to the Hexagon HTP; the registered gate was CULane validation F1 of at least 0.755368. The deployed version adds A73 frames with CLRNet pseudo-labels in which uncertain slots are ignored (rules R1 to R3), a mix of CULane frames at twice the A73 count with ground truth and teacher distillation weight 0.25, AdamW 1e-4 with cosine schedule, batch 32, 8 epochs, BatchNorm frozen, seeds 17, 29, 43 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]. A smaller 640×256 student passed its validation gate with two of three seeds (mean 0.7557 ± 0.0059), which is weak evidence, and was not used. The training logs, configuration and distillation loss weights of the first student versions were not kept in the repository (limitation).

### Distance, TTC and vehicle-type classifiers

All distance methods use Z = f·H/h and differ in how H is set. B1 uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m). B2 is DisNet [13], a 3×100 perceptron with three seeds. V2 fits H_eff = median(Z·h/f) per class on the training day. V2-M (v2m) fits heights against the distance to the nearest corner. FUc adds a road-plane cue calibrated per camera without labels and fused in log space; it was added after the first validation run, so its validation score is optimistic. L1 and L2 are light learned heads, fixed on KITTI before nuScenes was opened. TTC methods: LS-5 is a least-squares fit of ln h over 5 frames; EKF-h (ekf_h) is an extended Kalman filter per track with state [ln scale, r], r = 1/TTC, sigma_a = 10 scaled by distance, sigma_e = 1.5, innovation gating and hysteresis (off only above 3.2 s for Warning and 1.8 s for Critical, hold at least 0.5 s), parameters locked on 09/11/2026; T3 adds a KLT scale cue. The detector for the distance tables is YOLOv10s at 640, matched one to one at IoU 0.5, unless a table names D1 [src: offrepo:report_1117#L398-L411].

Detail of the distance and TTC ladder (Table 4.2.4). On the KITTI B1-eval tracks (D1 + ByteTrack, truth per ground-truth track, descriptive) the TTC error MiD (×10^4) is 156.8 [140.7, 174.8] for the two-frame ratio, 119.4 [101.0, 142.3] for LS-5, 94.7 [83.9, 107.8] for EKF-h and 77.0 [67.6, 87.7] for T3, with 253.1, 89.3, 44.7 and 44.7 false alert events per hour; the same ordering holds on nuScenes (246.1, 96.3, 73.2, 57.4). The paired difference T3 − EKF-h on nuScenes is −15.18 [−22.40, −8.44], and EKF-h − LS-5 is −17.10 [−23.64, −10.60]. For distance, the paired differences on nuScenes (D1 boxes, nearest-face truth) are V2-M − B1 +0.0039 [−0.0004, +0.0077], FUc − V2-M −0.0016 [−0.0086, +0.0042] and L2 minus the D4 rung −0.0321 [−0.0460, −0.0174]; D5 − D4 on 2,460 tracked boxes is −0.0027 [−0.0062, +0.0011]. Rungs B2 (DisNet) and V2 have no value in the repository files read for Table 4.2.4: DisNet appears only as a published number from another paper, which is not like for like. [src: offrepo:depth_v12_compare#L1]

Two yolo11s-cls heads are selected by the detector class: car (four size groups; CompCars) and truck (MIO-TCD), with 50 % of the training crops degraded to look like dashcam images. The first single classifier predicted a truck type for 66 % of BDD100K car boxes because truck classes came only from surveillance images. Version 2 reaches validation top-1 0.9105 (car) and 0.9474 (truck) on unseen models; on agent-labelled BDD100K silver labels 0.810 and 0.785, the truck figure only after a merge chosen on the same set (n = 93) and therefore optimistic. In CARLA the truck sub-type head was right on 0.31 of frames and was not adopted [src: docs/reports/object/FA26AI71_Object_Report.md#L177-L202].

## C.4a.4 Detector selection on BDD100K

Table C.3.4. Which base detector was selected on BDD100K validation (mAP50-95, 10 classes, 640, seed 17)?

| Model | mAP50-95 |
|---|---|
| YOLOv8s | 0.2999 |
| YOLOv10s | 0.2967 |
| YOLO11s | 0.2957 |
| YOLOv10-N (baseline) | 0.2461 |

Source: [src: docs/reports/object/FA26AI71_Object_Report.md#L115-L118]

The lead of YOLOv8s over YOLOv10s is +0.0026 (95 % interval [+0.0001, +0.0051]) from 500 resamples, one seed per model, and with the bootstrap run on the split that chose each checkpoint, so the ranking is within seed noise. YOLOv8s at 960 reaches 0.3199 and fine-tuned at 960 (the D1 recipe) 0.3306; the fine-tuning curve rises from 0.316 to 0.317 after epoch 1 to 0.330 to 0.332 at epoch 12 and flattens after epoch 9. On seven classes D1 reached AP50-95 0.3787 ± 0.0016 against 0.3432 ± 0.0017 for YOLOv8s (17/11 report, mean of three seeds); the object report quotes 0.3797 for D1, whose seed count is not stated, so the two are not reconciled here [src: docs/reports/object/FA26AI71_Object_Report.md#L120-L126].

## C.4a.5 Per-class results and confusion

On A73 the weakest classes are pedestrian and bicycle (AP50 0.29 and 0.27). The confusion matrix of D1 on fold B (IoU 0.5, confidence 0.25) shows 107 matched riders called pedestrians, 49 motorcycles called bicycles and 67 background boxes called pedestrian. A rider sits on a motorcycle in most Vietnamese street scenes, which BDD100K rarely shows. On the earlier truth, D4.1 raised rider AP from 0.529 to 0.725, motorcycle from 0.545 to 0.659, pedestrian from 0.218 to 0.275 and bicycle from 0.022 to 0.085, and lowered car from 0.854 to 0.788; the remap rule added +0.013 AP to D1. The per-class AP and confusion matrix come from the second review, whose truth is the pooled human review of the GT3c era, not GT4 [src: docs/reports/review2/Object_Review2_FA26AI71.md#L145-L210].

## C.4a.6 Metric definitions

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

## C.4a.7 External sets: depth ladder and published methods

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
