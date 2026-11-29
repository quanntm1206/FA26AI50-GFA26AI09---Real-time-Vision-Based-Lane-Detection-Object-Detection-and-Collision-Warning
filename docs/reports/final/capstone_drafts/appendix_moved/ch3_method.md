# Appendix C material from Chapter 3

## C.3.1 Training settings of the three lane models

The three lane models were trained with the configuration of their official repositories. Hardware, data, seeds, evaluator (official CULane) and checkpoint rule (last epoch, locked by hash on validation before the test set is scored) are shared. Because the recipes differ, the comparison is between three complete systems, not between architectures alone.

Table C.3.1. Which recipe was each lane model trained with?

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

## C.3.2 Training settings of the lane student

The student is trained in two stages on CULane. Stage 1 uses ground truth only (30 epochs, AdamW 1e-3 with a one-cycle schedule, batch 32). Stage 2 adds a KL term towards a Gaussian (σ = 1 cell) around the teacher's lane position, with weight 0.25 chosen on validation with seed 17. The teacher predictions come from the CLRNet-R18 ONNX model run through the app path on all 88,880 CULane training images. The domain fine-tune D2 runs 8 epochs with seeds 17, 29 and 43. It ignores three kinds of uncertain pseudo-label slots: a candidate with a score in [0.15, 0.4) (R1), an empty ego slot below 10 m/s (R2), and the rows below a short ego lane (R3). Each epoch mixes the A73 frames with twice as many CULane frames. The deployed file is the QDQ export with 16-bit activations and 8-bit per-channel weights (27,916,776 bytes). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]

## C.3.3 Training settings of the PC detector D1

The baselines YOLOv10-N [9] and YOLOv8s [10] were trained on BDD100K [14] with one recipe: SGD, lr0 0.01, 50 epochs, batch 16, image size 640, COCO initialisation [11], seeds 17, 29 and 43. YOLOv8s was the base because the three "s" models were within seed noise of each other and YOLOv8s exported most reliably. Each later version fixes one observed error: inference at 960 for small objects, fine-tuning at 960, and repeat-factor sampling [18] with t = 0.2 (our choice; LVIS used 0.001).

Table C.3.2. Which settings produced the PC detector D1?

| Setting | Value |
|---|---|
| Start weights | YOLOv8s trained at 640 (seed 17, best checkpoint) |
| Data | BDD100K pack with the repeat-factor list |
| Epochs, batch, image size | 12, 16, 960 |
| Optimiser | SGD, lr0 0.002, final factor 0.1, momentum 0.937, weight decay 0.0005, no warm-up |
| Augmentation | mosaic 1.0 (off for the last 3 epochs), horizontal flip 0.5, HSV jitter |
| Other | mixed precision, early-stop patience 5, seeds 17, 29 and 43 |

Source: [src: docs/reports/final/stale_numbers.md#L1; offrepo:report_1117]

## C.3.4 Phone detector candidates

Four nano detectors were trained with the D1 recipe (30 epochs, lr0 0.002, image size 960), locked before training. The deployment gate G1 is a TFLite mAP50 of at least 0.5673 on BDD100K validation (seven classes); all four passed it. YOLO11n has 2.59 M parameters and 8.32 GFLOPs at 960×544.

Table C.3.3. Which phone detector candidates were trained?

| Run | Model | Data | Seed | Role |
|---|---|---|---|---|
| D-a | YOLO26n | BDD100K RFS | 17 | comparison |
| D-b | YOLO11n | BDD100K RFS | 17 | first phone default |
| D-c | YOLO11n | BDD100K RFS | 29 | seed check |
| D-d | YOLO11n | BDD100K RFS + A73 fold A ×10 | 17 | shipped detector |

Source: [src: offrepo:vault_e5_phone_students]

## C.3.5 Distance estimators

All estimators use Z = f·H/h and differ in how they set H per class.

- Rung B1 (distance; not the KITTI split or the ABBA arm of the same name) uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m).
- B2 and B2e are DisNet [13], a 3×100 multilayer perceptron, with three seeds averaged in B2e. It uses the ground-truth class even with detector boxes, so it is an optimistic reference.
- V2 fits an effective height per class, H_eff = median(Z·h/f), on the training day.
- V2-M (shipped as v2m) fits heights against the distance to the nearest corner, Z_near = Z − (l/2·|sin r_y| + w/2·|cos r_y|), which corrects the reference error of KITTI's centre-based location Z.
- FUc fuses V2-M with a road-plane cue in log space with inverse-variance weights and a per-camera offset calibrated without labels. It was added after the first validation run, so its validation score is optimistic. The PC pipeline keeps FUc.
- L1 (research) is a residual head on FUc, an ensemble of three seeds. L2 (research) is a camera-invariant head on the rung that also uses the box width, trained with seeds 17, 29 and 41; its int8 export is 3.49 MB (10.64 MB in fp32). Both were fixed on KITTI only, before nuScenes was opened.

[src: docs/reports/app/final_kpi_v1.md#L49]

## C.3.6 TTC filters

- app (raw): the app's original TTC from the slope of the range history; MAE 30.7 s on KITTI development. It is kept only as the NAIVE baseline.
- LS-5 (TTC): a least-squares slope of ln h over the last 5 frames, TTC = max(1/s − (w−1)/(2·fps), 0).
- EKF-h (shipped as ekf_h): Section 3.2.5. Parameters tuned on development sequences and locked on 09/11/2026. The state 1/TTC is the variable of the inverse-TTC thresholds of the CAMP FCW work [Kiefer2003].
- T3 (research): EKF-h plus a second scale cue from KLT feature tracks inside the box; NO-GO under on40.

[src: docs/reports/app/final_kpi_v1.md#L50]

## C.3.7 Line type and lane events (PC pipeline)

The line-type classifier C16 (a small CNN on a 101-row strip along each ego boundary, an ensemble of three seeds with a 5-frame vote) and the lane-event state machine (LANE_CHANGE, VIOLATION_SOLID, a fail-closed UNKNOWN state, 0.5 s persistence) belong to the PC pipeline. They do not change the collision warning level and are not part of the phone default chain. Their results are in Chapter 4. [src: docs/reports/final/capstone_drafts/ch4a_perception.md#L158]
