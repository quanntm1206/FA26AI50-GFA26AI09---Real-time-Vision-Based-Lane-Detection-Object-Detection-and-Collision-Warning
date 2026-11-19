# FA26AI71 — Object Detection, Tracking and Deployment: Full Report

Project: *Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance* (FA26AI71).
Scope of this report: everything on the **object** side from the start of the project to 2026-11-04 — detector selection, tracking,
latency and integration, vehicle-type classification, range from boxes, fine-tuning on Vietnamese dashcam data, labelling, the
phone (Samsung Galaxy A73) models, and the parts of forward-collision warning (FCW) that depend on detection. Lane-only and
depth-only work is covered by the lane and depth reports and appears here only where it touches the detector.

All numbers are rendered from `docs/reports/object/object_numbers.json` and checked against their result files (Appendix A).
No BDD100K test split, CULane test split or sealed integration test set was used for any selection or result in this report.
Evidence levels: **strong** (several seeds or large held-out set, controlled comparison), **moderate** (controlled but one
seed, small set, or provisional labels), **weak** (single run, post-hoc, or not held out), **negative** (hypothesis rejected
and kept as a result).

> Supersedes the Vietnamese summary `OBJECT_REPORT_20261104.md` (kept for history).

## Contents
0. [Executive summary](#0-executive-summary)
1. [System, data and evaluation](#1-system-data-and-evaluation)
2. [Detector selection (Task 2)](#2-detector-selection-task-2)
3. [Tracking](#3-tracking)
4. [Latency and integration](#4-latency-and-integration)
5. [Vehicle-type classification](#5-vehicle-type-classification)
6. [Range from boxes and size priors](#6-range-from-boxes-and-size-priors)
7. [Fine-tuning on Vietnamese dashcam data (Review 2)](#7-fine-tuning-on-vietnamese-dashcam-data-review-2)
8. [W2 / R5: larger input and fewer classes](#8-w2--r5-larger-input-and-fewer-classes)
9. [Small objects, agent labels (GT5) and the D5 plan](#9-small-objects-agent-labels-gt5-and-the-d5-plan)
10. [E5: nano models for the phone](#10-e5-nano-models-for-the-phone)
11. [Phone deployment on the Samsung A73](#11-phone-deployment-on-the-samsung-a73)
12. [Forward-collision warning as affected by detection](#12-forward-collision-warning-as-affected-by-detection)
13. [Negative results](#13-negative-results)
14. [Incidents and lessons](#14-incidents-and-lessons)
15. [Professor review items](#15-professor-review-items)
16. [Open items and known gaps](#16-open-items-and-known-gaps)
17. [Reproducibility](#17-reproducibility)
18. [References](#18-references)

## 0. Executive summary

| Question | Answer | Evidence |
|---|---|---|
| Which detector family? | YOLOv8s: BDD val mAP50-95 0.2999 vs YOLO11s 0.2957 and YOLOv10s 0.2967 (640, seed 17); over 3 seeds 0.2989 ± 0.0012. Margin is small. | moderate |
| Which tracker? | BoT-SORT at 960: KITTI report-split IDF1 0.7117 vs ByteTrack 640 0.7068; TRK-01 PASS | moderate |
| Is the detector real-time on the target PC? | TensorRT FP16 at 960: p95 7.67 ms on RTX 4060 (gate 12 ms). Full parallel pipeline: 17.9 fps on RTX 4060 and 29.2 fps on RTX 5060 Ti — INT-01 gate (29.5 fps) **not met** on either | strong / negative |
| Does fine-tuning on VN dashcam data help? | Old truth, D1 seed 17 only: D4 (10 classes) fold A +0.001 [-0.023, +0.025] → not accepted. Post-hoc rescore on GT4 (AP7, D1 3 seeds): D4 +0.046 / +0.049, D4-7c +0.041 / +0.053 (CI includes 0 on fold A). **R1** (D4-7c recipe at 1280): +0.057 / +0.059 AP7 vs D1, CI above 0 on both folds → accepted (provisional, agent-verdict truth). Most of the gain is the A73 fine-tune, not 1280: R1 − D4-7c fold A +0.017 [+0.007, +0.037], fold B +0.007 [-0.003, +0.030] | moderate |
| Drop pedestrian + bicycle (R5)? | No: AP5 +0.0051 / -0.0042, motorcycle and rider lose AP | negative |
| Can a nano model keep the quality gate on the phone? | Yes: yolo11n TFLite fp16 at 544x960 0.5748 / 0.5745 (2 seeds) ≥ G1 0.5673 | strong |
| Does VN data help the nano model? | D-d vs D-b on held-out A73 fold B: +0.074 AP7; D-d matches BDD-only YOLOv8s D1 (+0.0004, CI includes 0) but stays below R1 | weak (1 seed) |
| Does it run on the phone, matching the PC? | Parity gates pass (99.5 % of boxes matched); chosen config 544x960 fp16 GPU: 74.6 ms per image, 9.6 FPS object-only over one 10-min clip with the app's thermal caps lifted; 3.6 FPS with lane on | moderate |
| Does a better detector reduce false FCW onsets? | A73: 22.1 → 19.3 onsets per 10 min (R1), on clips that are in-domain for R1 (not held out); CARLA fcw_v2 event recall 0.82 → 0.91 but warnings are late (median lead -1.9 s), and CARLA v6 TTC MAE / coverage are slightly worse with R1. FCW stays off by default (false alarms) | weak |

## 1. System, data and evaluation

**Pipeline.** Camera frame → YOLO detector (10 BDD100K classes: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle,
traffic light, traffic sign) → BoT-SORT tracker → vehicle-type classifier on car/truck crops → range from box height with
per-class / per-type size priors (+ ground-plane and depth cues on PC) → lead selection (lane + corridor) → TTC / FCW. The
object backend writes `track_frame_v1` (contract in `Phân chia/Integration_Triet_Khang/contracts/`), consumed by the fusion of
the depth/TTC part.

**Data.**
- BDD100K detection, YOLO pack `bdd100k_det_yolo_v2` (train 69,863, val 10,000; v1 was invalid because it lacked
  pedestrian/motorcycle/bicycle boxes). Review 2 runs use a repeat-factor-sampling list (RFS, 78,904 lines).
- KITTI Tracking (training sequences; selection split 0000–0010, report split 0011–0020) and KITTI Object (range checks).
- **VN dashcam evaluation pack (597 frames)**: 400 frames from the Samsung A73 and 197
  frames from a second Vietnamese dashcam (a sampled frame identifies a Polaroid B305), all from **one drive on 2026-10-04,
  Sài Gòn ⇄ Vũng Tàu** (`DATA_LOCATIONS.md`: front dashcam `E:\A73_raw\drive_20261004\dashcam_F`, night scenes, clock offset).
  129 of the 597 frames are dark dashcam frames; their camera clock is wrong (a sampled one is stamped
  2022-10-02), so the dashcam dates are not usable. Frames were reviewed by people (and later agents, below) and split **by
  session** (33 session groups) into fold A (298 = 191 A73 + 107 dashcam) and
  fold B (299 = 209 + 90); a model trained with fold A labels is tested on fold B and vice versa.
  **Limitation:** same day, single route, two cameras — the folds are not independent drives, cities or seasons.
- **Silver pool** (training only): 6,064 frames of the same drive labelled by teacher models; frames within
  60 s of an eval or embargo frame are dropped. Near-duplicate check (64-bit dHash): 44 eval
  frames have a silver frame within 4 bits; 8 pairs inspected by eye were all different scenes, so the
  leakage argument rests on the split design, not on the hash (no embedding check).
- **Embargo**: 850 frames kept for a final test. They were never labelled, scored or used for any selection.
  Caveat: the FCW replays (§9, §12) run whole 10-minute clips, which pass through the time windows of embargo frames as
  runtime input (§12).
- CARLA captures (v6, safegap v2, fcw v2, crash/FA sets) for range/TTC/FCW; CompCars + MIO-TCD for vehicle types.

**Ground truth on A73.** GT1 → GT3c (human review pages) → GT4 (+ agent (Claude) verdicts on 2619 candidate
clusters nobody had judged; GT4 added 1687 objects: 1378 have their best member below conf 0.25,
and 1445 have no same-label member at conf ≥ 0.25 — two definitions, both in `small_box/gt4_additions_v1.json`;
the W2 addendum quotes the second) → **GT4w2** (+409 agent verdicts on the boxes new in W2). Agent verdicts are not human labels:
results that depend on them are marked provisional until a blind human check (κ) is done (§16).

**Privacy and labelling ethics.** Before any A73/dashcam frame left this PC (second training machine), faces and licence plates
were blurred with EgoBlur Gen1 ∪ Gen2 (597 + 6,064 frames: 4301 faces, 13110 plates; audit of
50 frames + the largest crops: PASS). The audit is small (professor M13). Agent (LLM) labelling: GT4/GT4w2
verdicts, the GT5 pilot (§9) and the vehicle-type silver labels (§5) were produced by Claude from image crops; BDD100K crops
were among them, which the professor flagged as a licence question (M13, round 2). The privacy law cited in Task 2
(Nghị định 13/2023) was replaced by Luật 91/2025/QH15 and Nghị định 356/2025 from 2026-01-01 (vault note 2026-10-27).
No retention/deletion policy is written yet (§16).

**Metrics.** BDD val mAP50 / mAP50-95 (Ultralytics validator; class sets stated each time: 10 classes, or the 7 safety classes
pedestrian, rider, car, truck, bus, motorcycle, bicycle). On A73: **AP7** = pooled AP50 over the 7 classes at conf ≥ 0.25,
IoU 0.5, auto-mislocalised 0.1, remap on; differences use a paired bootstrap over sessions (2000 resamples, seed 17).
The earlier D4 scorer (`a73-fold-ap-v1`, old truth) is a different pooled AP; rows say which.
Tracking: TrackEval KITTI (IDF1, MOTA). Note that one name can hide several metrics — e.g. D1 has BDD mAP50
0.5849 on 10 classes but 0.6303 on 7 classes; each table below states which.

**Pre-registration.** Decisions after Task 2 were locked in files committed before the results:
`docs/reports/review2/d4_7c_preregistration.md`, `w2_w3_preregistration.md` (+ addenda 2026-10-30/31, 11-02),
`small_box_preregistration.md`, `d5_preregistration.md`, `docs/reports/e5/phone_bench_protocol_v1.json`,
`phone_fps_protocol_v1.json` (+ `phone_fps_deviations.json`), E5 `plan_locked.json` (+ sha256). Exceptions are named where they
occur (the W2 latency-guard wording, §8; the pedestrian→rider remap rule, §7).

## 2. Detector selection (Task 2)

Three machines trained one model each under one protocol (`protocol/train_protocol_v1.json`: COCO init, imgsz 640, SGD lr0 0.01,
10 classes, seed 17), gated by DET-01/02 (all PASS).

| Model | BDD val mAP50-95 (10 classes, 640) |
|---|---|
| YOLOv8s | 0.2999 |
| YOLOv10s | 0.2967 |
| YOLO11s | 0.2957 |
| YOLOv10n (baseline 1) | 0.2461 |

- YOLOv8s was chosen. Its lead is small: +0.0026 over YOLOv10s (CI95 [+0.0001,
  +0.0051]) and +0.0041 over YOLO11s (paired image bootstrap,
  `ch5_assets/p1_detector/bootstrap_v1.json`). Caveats (professor N12): only 500 resamples, two comparisons without
  correction, one training seed per model, and the bootstrap runs on the same val split that picked each `best.pt`. Three seeds
  of YOLOv8s give 0.2989 ± 0.0012, so the ranking against v10s is within
  seed noise.
- Input size: YOLOv8s at 960 reaches 0.3199; fine-tuned at 960 (`ft960`) 0.3306.
  The runtime detector is YOLOv8s at 960.
- Instance segmentation (yolov8s-seg, for masks used by depth fusion): fine-tuned at 960, box 0.299 /
  mask 0.254 on the BDD instance-seg val (8 classes, smaller pack); the best epoch was selected on this same
  val split, so these values are slightly optimistic. Not used as the tracking detector.

![Task 2 detectors](figures/fig_task2_detectors.png)

Figures: ![detector mAP](../task2/Task2_Report_charts/figures/o_det_map.png)
![detector versions](../task2/Task2_Report_charts/figures/q_det_versions.png)

## 3. Tracking

Protocol `protocol/tracking_protocol_v2.json`: tracker and detector size selected on KITTI 0000–0010, reported on 0011–0020.

| Configuration | Selection IDF1 | Report IDF1 | Report MOTA |
|---|---|---|---|
| YOLOv8s + BoT-SORT, 960 (chosen) | 0.8726 | 0.7117 | 0.6419 |
| same, FP16 (as deployed) | — | 0.7166 | 0.6391 |
| YOLOv8s + ByteTrack, 640 (baseline) | 0.8130 | 0.7068 | — |
| YOLOv8s-seg + ByteTrack, 640 | 0.4460 | — | — |

- TRK-01 gate: PASS. The fine-tuned 960 detector tied with the COCO-init one inside the tracker and was not adopted.
- Camera-motion compensation (GMC) downscaling to save CPU: held-out IDF1 0.717 → 0.705
  — rejected, protocol GMC kept (negative).
- Cost: BoT-SORT 22.1 ms vs ByteTrack 7.2 ms per frame (RTX 4060 laptop CPU side);
  this is part of why the integrated pipeline misses 30 fps (§4).

![trackers](../task2/Task2_Report_charts/figures/r_trackers.png)

## 4. Latency and integration

| Measure | Value | Gate |
|---|---|---|
| RT-01 detector @960, TensorRT FP16, RTX 4060 laptop: p50 / p95 | 6.30 / 7.67 ms | p95 ≤ 12 ms: PASS |
| same, PyTorch p95 | 17.22 ms | FAIL |
| D4.1 engine @960, TensorRT FP16, p95 (GPU not recorded in `trt_report.json`; the vault note says RTX 5060 Ti) | 5.81 ms | — |
| R1 engine @1280, total detector step p95, RTX 5060 Ti (W2 guard) | 7.56 ms | ≤ 8.48 ms: PASS (total reading only, §8) |
| INT-01 parallel pipeline (lane + object + depth), RTX 4060 laptop | 17.9 fps | ≥ 29.5 fps: **FAIL** |
| INT-01, RTX 5060 Ti PC (mean of 3 TensorRT runs) | 29.2 fps | ≥ 29.5 fps: **FAIL** (just below) |

- RT-01 was first measured at 640 while the runtime used 960 (professor item M4); it was re-measured at 960 (above).
- The laptop pipeline is CPU-bound: tracker (BoT-SORT with GMC), colour conversion and process scheduling dominate; worker
  processes and an RGB→BGR fix raised throughput but not to 30 fps (vault notes 2026-10-16 INT-01).

![latency vs size](../task2/Task2_Report_charts/figures/s_latency_size.png)

## 5. Vehicle-type classification

Goal: pick a physical size prior (length/width/height) per car/truck crop for monocular range (VTC-01).

- **v1** (one classifier, CompCars + MIO-TCD) failed on dashcam crops: 66 % of BDD car boxes were predicted
  as a truck type — truck classes came only from surveillance images, so the model learned "dark/blurry = truck" (domain shortcut).
- **v2**: two yolo11s-cls heads selected by the detector class — car (4 size groups: low, tall, minibus_van, pickup; CompCars) and
  truck (MIO-TCD), 50 % of training crops degraded like dashcam images. Unseen-model val top-1: car 0.9105
  (result JSON; the superseded table in `VEHICLE_TYPE.md` says 0.907), truck 0.9474. The truck
  top-1 is dominated by pickup (4289 of 6649 val crops); mean class accuracy is
  0.897.
- BDD silver (agent-labelled) accuracy: car 0.810; truck 0.484 as trained and
  0.785 only after merging box truck and tractor into `heavy_truck`. The merge and the thresholds
  were chosen on the same silver set (truck n = 93), so the merged number is optimistic. A human check of
  50 stratified silver labels agreed on 49/50 (labels shown to the reviewer, so biased toward agreement).
  Used only above 48 px and a confidence threshold (`protocol/vehicle_type_inference_v1.json`).
- The truck sub-type head is weak in use: in E1 (CARLA) it was right on 0.31 of frames (§6).
- Phone: with the type head, CARLA v6 range AbsRel 0.1869 vs class prior 0.1960
  (gate G1 PASS); on-device parity of the type head (G4) not measured.
- An external dataset (VTID2, Data in Brief 2024: 4,356 crops from a single Thai gate CCTV) was reviewed on 2026-11-03 and **not**
  added: overhead daytime CCTV only, no truck/bus/van, leakage-prone 10-fold split (`deep_research` report, local).

## 6. Range from boxes and size priors

| Check | Result |
|---|---|
| KITTI Tracking, clean test sequences 0000–0012 (pkg10 runtime), object range AbsRel p50 vs LiDAR | fused 0.069 (≤ 0.12: GO); size cue alone 0.065 |
| Range fusion ablation, KITTI Tracking report split, mean AbsRel | runtime fused (size + ground) 0.140 vs size only 0.105 — fusion did not beat size only (negative for fusion) |
| CARLA P1 v5 TOO_CLOSE F1 (one-shot test) | 0.881 (GO) |
| E1: trailer/container range bias, merged truck prior vs split | +0.33 vs +0.04 — split prior **not** adopted (sub-type head right on 0.31 of frames) |
| E2: A73 fold B car recall for boxes < 25 px, D1 vs D4.1 (conf ≥ 0.25) | 0.90 vs 0.70; D4.1 at conf 0.10: 0.91 |

E2 caveats: one fold (B) only; the truth pool was built from D1 boxes, which inflates D1's recall; D4.1's small cars exist at
lower confidence (0.91 at conf 0.10); and on KITTI Tracking D4.1 matched D1 in every 10 m bin up to
80 m (no general far-range loss). The distances assume fy = 1278 px on the A73, a 1.5 m tall car, a stationary lead,
dry road, 0.5 s system + 1.5 s driver reaction and 6 m/s² braking: then a 25 px box is about 77 m away and the
detection distance needed at 80 km/h is about 86 m. So the D4.1 loss of small boxes *may* cost warning time at
highway speed; it is not shown to.

![range recall](../review2/charts/range_recall_kitti.png)

## 7. Fine-tuning on Vietnamese dashcam data (Review 2)

**D1** = YOLOv8s fine-tuned at 960 on BDD100K RFS (seeds 17/29/43): BDD mAP50 0.5849 (10 classes),
0.6303 / mAP50-95 0.3797 (7 classes). D1 is the reference for every A73 comparison.

**D3 / D3b (before Review 2)**: fine-tuned on silver A73 labels only (automatic). They collapsed classes: pedestrian predictions
fell 121 → 10 and bicycle was never predicted (professor M5); objects missed by the silver
teacher were learnt as background. This led to human eval labels, ignore masks and the 2-fold rule below (negative).

| Variant | Change | Truth set / metric | Result vs D1 | Verdict |
|---|---|---|---|---|
| D4 | + human and silver A73 labels, ignore mask, 10 classes | old truth (GT at D4 time), D4 scorer pooled AP, D1 seed 17 only | fold A +0.001 [-0.023, +0.025], fold B +0.034 [+0.016, +0.052] | not accepted (rule needs both folds) |
| D4 (rescore) | same 3 D4 runs per fold | GT4, AP7, D1 3 seeds (post-hoc) | fold A +0.046 [+0.002, +0.096], fold B +0.049 [+0.030, +0.066] | post-hoc, not a decision |
| D4.1 | bicycle silver rule fixed (T16/T16b/T17) | old truth | equal to D4 within CI | negative |
| D4.2 | car conf 0.15 at runtime, applied to D4 and D1 | old truth + 299 reviewed low-conf boxes; D4.2 vs D1.2 (D1 with the same car conf 0.15) | fold A -0.066 [-0.092, -0.039] | rejected |
| D4-7c | 7 classes, pre-registered | GT4, AP7, 3 seeds per arm | fold A 0.4490 → 0.4898 (+0.041 [-0.002, +0.090]), fold B +0.053 [+0.028, +0.074] | not accepted |
| BDD-only control | D1 seed 17 + 12 more epochs on BDD only, 3 seeds | GT4, AP7 | D1 − control -0.009 [-0.021, +0.004] / -0.008 [-0.018, -0.001]; D4-7c − control +0.032 / +0.045 | extra BDD training alone adds little |

Ablations (D4, old truth):
- **Ignore mask**: mask-on − mask-off +0.061 (fold A) / +0.072 (fold B), both CI
  above 0 — the strongest single finding.
- **Human labels only** (R9, no silver, 3 seeds): equal to D4 on fold B (+0.0005, CI includes 0) — the
  silver labels add nothing measurable.
- **Pedestrian→rider remap**: the silver rule (pedestrian ≥ 50 % inside a two-wheeler → rider, 1885 boxes) and
  the scoring remap were set while looking at the eval data, so "remap on" results are not fully pre-registered (professor-check
  2026-10-27, open).
- **Seed variance** (correction 2026-10-26): the three D1 seeds alone range 0.598–0.632 AP on
  fold A (std 0.017), so single-seed D4 claims were withdrawn and every later comparison uses 3 seeds and
  paired bootstrap.
- After GT4 (more complete truth) the D4-7c gains grew, which motivated W2.

![A73 versions](../review2/charts/a73_versions_ci_7c.png)
![D4 training curves](../review2/charts/training_curves.png)

## 8. W2 / R5: larger input and fewer classes

Pre-registered in `docs/reports/review2/w2_w3_preregistration.md`; decision `D:\FA26AI71_d4\w2_decision.json`. Rule: AP7
(candidate − D1) CI95 > 0 on both test folds, BDD7 mAP50-95 ≥ 0.3747 on every run, KITTI no-harm, latency guard.

| Fold | D1 AP7 | R1 AP7 | R1 − D1 (CI95) | R1 − D4-7c (CI95) |
|---|---|---|---|---|
| A | 0.4360 | 0.4928 | +0.0568 [+0.0227, +0.1036] | +0.0167 [+0.0075, +0.0375] |
| B | 0.4213 | 0.4799 | +0.0586 [+0.0410, +0.0935] | +0.0066 [-0.0032, +0.0301] |

- **R1** (D4-7c recipe, imgsz 1280) is accepted: BDD7 min 0.3917, KITTI TTC MAE change -0.097 s
  (fold A, better), latency 7.56 ms. R3 (same at 960) fails fold A; R2 (P2 head) was not scheduled.
- **Most of the gain is the A73 fine-tune, not the larger input**: R1 − D4-7c is small, and its CI includes 0 on fold B.
- **Latency guard reworded after measurement**: the guard was rewritten on 2026-10-30, after the D1 engine latencies were known
  (before any W2 A73 score), from an unspecified "engine p95" to the total detector step. On the inference-only reading R1
  fails (3.23 ms > 2.69 ms); on the total reading it passes (7.56 ≤
  8.48 ms). Both are on the RTX 5060 Ti, not the RTX 4060 target.
- **Same-parent confound**: every R1 run (both folds, seeds 17/29/43) starts from D1 seed 17, while the D1 arm averages D1 seeds
  17/29/43. Part of the R1 − D1 difference can be seed choice; the BDD-only control (§7) shows how much extra training from the
  same parent gives.
- **Provisional**: the GT4w2 truth includes 409 agent verdicts; the blind human check is pending (§16).
- Sensitivity (does not change the decision): at min-conf 0.15 the gain shrinks to +0.013 /
  +0.016 with CI including 0 — most of the gain is boxes between conf 0.15 and 0.25.
- **R5** (drop pedestrian + bicycle, AP5 vs D4-7c): +0.0051 (A), -0.0042 (B); motorcycle AP drops by
  0.011 on fold A and rider AP by 0.019 on fold B (rule allows at most 0.010) → **NO-WIN**.
  R5 would also stop boxing most pedestrians.
- W3 (per-class thresholds) would cut most pedestrian true positives and all bicycles; not proposed.
- Runtime package: `D:\FA26AI71_d4\pipeline_material\object_r1\` (R1 `best.pt` of run `w2_r1_foldA_s17`, ONNX 1280, result JSON).

## 9. Small objects, agent labels (GT5) and the D5 plan

- **Small-box study** (`small_box_preregistration.md`, exploratory): dropping small boxes in the detector is the wrong layer;
  a range gate on warnings (D = 56 m) reduced false FCW onsets on the study's test A73 clips 7.33 →
  4.00 per 10 min (dev FAR reduction 55.1 %) without losing CARLA collision
  warnings, but CARLA did not prove safety above 60 km/h. Proposal to the pipeline only; runtime unchanged.
- **GT5** (agent labelling of the 597 frames, blind to model boxes): pilot recall 0.612, pilot 2 (new ignore
  rule) 0.695 < 0.85 gate → closed (negative); human labelling in CVAT with model pre-labels instead.
- **D5** (pre-registered `d5_preregistration.md`): retrain on `human_pack_v2` (independent human labels), 2 folds × 3 seeds,
  AP7 rule vs D1 and a BDD-only control. Not started; waits for the human labels. The pre-registration states the same-day,
  single-city limitation in advance.

## 10. E5: nano models for the phone

Brief: nano detector + CLRNet-R18 640x256 for a tablet/phone, TFLite fp16, gate G1 = TFLite BDD val mAP50 (7 classes) ≥
0.5673. Recipe from D1 `args.yaml` (30 epochs, lr0 0.002, 960), locked before training. Report:
[`docs/reports/e5/E5_report.md`](../e5/E5_report.md).

| Run | Model | Data | TFLite mAP50 (544x960) | G1 |
|---|---|---|---|---|
| D-a | yolo26n, seed 17 | BDD RFS | 0.5742 | PASS |
| D-b | yolo11n, seed 17 | BDD RFS | 0.5748 (.pt 0.5800) | PASS |
| D-c | yolo11n, seed 29 | BDD RFS | 0.5745 | PASS |
| D-d | yolo11n, seed 17 | BDD RFS + A73 fold A ×10 | 0.5788 | PASS |

- On all 10 classes D-b reaches 0.406 mAP50.
- G2 (A73 fold B class accuracy ≥ 0.805, "measured elsewhere" in `plan_locked.json`): no result file found —
  not measured. G3 (report only): every nano run's pedestrian AP50 is 0.06–0.07 below D1.
- **A73 held-out fold B** (299 frames never seen by D-d; truth GT4w2, provisional): AP7 D-d 0.4217 vs D-b
  0.3479 (+0.074, CI above 0). D-d matches the BDD-only YOLOv8s D1 (D-d − D1 3 seeds
  +0.0004 [-0.0146, +0.0322]) but stays below R1 on the same fold
  (0.480 vs 0.422). One seed per nano arm: weak.
![A73 fold B](figures/fig_a73_foldB_ap7.png)

- Lane model of the same batch: CLRNet-R18 640x256 CULane VAL F1 0.7942 (G4 ≥ 0.779).

## 11. Phone deployment on the Samsung A73

**Earlier phone builds (validation v1/v2, 2026-10-14).** YOLOv8s int8 at 320 in the app: mAP50 0.2855
(gate PASS vs fp32 − 0.03), but on-device box identity parity 0.648 < 0.95 — int8 Conv numerics, not a
pipeline bug (incident: quantising the detection head broke boxes; Conv-only QDQ fixed it).

**Part P — E5 models on the A73** (`phone_bench_protocol_v1.json`): LiteRT 1.4.2 Interpreter for TFLite, onnxruntime-android
for CLRNet; 300 BDD val / 300 CULane val images; PC replica of the exact app code. Parity: mAP difference
0.0034, boxes matched 99.5 %, lanes matched 99.7 % — all gates pass.
Latency (total p50): yolo11n 544x960 GPU 88.7 ms; deployed yolov8s int8 320 71.3 ms;
CLRNet 640 351.4 ms, CLRNet 800 fp32 430.7 ms.

**Part Q — fastest configuration that keeps G1** (`phone_fps_protocol_v1.json`): 4 input sizes × fp16/int8 × GPU/CPU from the same
D-b weights, accuracy on BDD val, parity, 10-minute streams of one own A73 clip (session 20261004_130656) through the full app.

![Pareto](../e5/phone_fps_v1_pareto.png)

- Smaller inputs are much faster but fail G1: 448x800 mAP50 0.544, 320x576 0.454.
- int8 on the GPU delegate is faster but fails parity (phone mAP50 0.523) → excluded.
- **Stream conditions** (`phone_fps_deviations.json`): all streams used below ran with `thermal_policy = uncapped`. The app's own
  policy caps output at 8 FPS when cool and 3 FPS at thermal MODERATE and pauses at
  SEVERE; the first two capped streams measured that policy, not the detector, and were not used.
- **Chosen: yolo11n D-b 544x960 fp16, LiteRT GpuDelegate (precision loss allowed, sustained speed)**: 74.6 ms
  per image; **9.6 FPS** over a 10-minute stream with only the object path (reached thermal MODERATE,
  so the shipped policy would cap it at 3 FPS). The deployed yolov8s reached
  5.1 FPS and hit SEVERE. The app default is unchanged; this is a recommendation.
- With lane enabled, throughput falls to 3.6–4.8 FPS for the E5 variants
  and 3.19 FPS for the deployed yolov8s. CLRNet runs serially: about
  485 ms per lane frame in the stream (per-run p50 479–488 ms,
  `D:\FA26AI71_d4\phone_e5\stream_summary_v1.json` from the runs' `metrics.csv`), slower than the bench values above (thermal
  and contention in the full app). Handed to the lane work (separate thread, faster CLRNet). The thermal policy also needs
  revisiting.
- Evidence level moderate: one clip, one phone, uncapped policy.
- Demo screenshots and screen recordings with a README: `D:\FA26AI71_d4\phone_e5\media\` (not in git: size).

## 12. Forward-collision warning as affected by detection

- The FCW rule warns on 51 collision-course CARLA episodes; in closed loop, rear-end collisions at ≤ 50 km/h were
  avoided in 18/22 episodes (0.82, CI95
  0.61–0.93). On real A73 driving, false onsets are far too frequent (mostly tiny far
  boxes and adjacent-lane vehicles), so FCW stays **off by default**; several gates were tried and recorded as negative.
- **R1 vs runtime detector (pkg10, D1)**, same code and flags, 6 A73 clips (~59 min): onsets per 10 min
  22.1 → 19.3; with a 34.2 px lead-height gate 14.3 →
  13.8. Onsets of the new runs are not yet labelled true/false.
- **These clips are not held out for R1.** They are whole sessions of the 2026-10-04 drive (20261004_090054 … 20261004_130656).
  The packaged R1 (run `w2_r1_foldA_s17`) was trained on silver labels of 2860 frames from these sessions and on
  54 fold-A human labels of session 130656; their other 186 eval frames are fold B.
  D1 saw no A73 data, so the comparison favours R1 (in-domain). The full-clip replays also pass through the time windows of
  465 embargo frames; those frames were runtime input only, never labelled, scored or used for selection
  (`D:\FA26AI71_d4\w4\fcw_clip_overlap_v1.json`).
- **CARLA** (`D:\FA26AI71_d4\carla_r1\ttc_fcw_{v6,safegap,fcw2}_{base,r1}.json`, pkg10 → R1):

  | Capture | Measure | pkg10 | R1 |
  |---|---|---|---|
  | v6 | TTC MAE (s) / coverage | 8.14 / 0.452 | 8.47 / 0.444 (worse) |
  | v6 | TTC < 3 s events detected (of 10) | 0 | 0 |
  | v6 | false-alarm frames (per min) | 24 (1.26) | 12 (0.63) |
  | safegap | TTC MAE (s); events detected (of 24) | 9.40; 0 | 7.13; 0 (31 of 32 episodes) |
  | fcw_v2 | events detected (of 55) / event recall | 45 / 0.82 | 50 / 0.91 |
  | fcw_v2 | frame recall TTC < 3 s / median lead time (s) | 0.21 / -1.9 | 0.23 / -1.9 |

  A negative lead time means the warning starts after the true TTC drops below 3 s (late). v6 and safegap have too few positive
  events to show any effect (no event detected by either detector; professor round-2 item N1: v6 is underpowered). The fewer
  v6 false-alarm frames and the extra fcw_v2 events are the only CARLA gains. **Evidence: weak.**

![FCW onsets](figures/fig_fcw_a73_onsets.png)

## 13. Negative results

| Item | What failed | Where |
|---|---|---|
| D3 / D3b silver-only fine-tune | class collapse (pedestrian 121 → 10 predictions) | §7 |
| D4 / D4.1 / D4.2 / D4-7c | fine-tunes not accepted by the 2-fold rule | §7 |
| Silver labels | no gain over human labels only | §7 |
| R3, R5, W3 | not accepted / not proposed | §8 |
| GT5 agent labels | recall < 0.85 twice | §9 |
| GMC downscaling | IDF1 drop | §3 |
| Range fusion | did not beat size-only | §6 |
| E1 split truck prior | sub-type head too weak per frame | §6 |
| Vehicle type v1 | domain shortcut | §5 |
| int8 on GPU delegate (phone) | parity fail | §11 |
| INT-01 | 17.9 fps on RTX 4060, 29.2 fps on RTX 5060 Ti (gate 29.5) | §4 |
| FCW gates on A73 | false onsets still high | §12 |

## 14. Incidents and lessons
- int8 quantisation of the YOLO detection head broke boxes (43 % match) → Conv-only QDQ (94 %).
- Seg checkpoint evaluated as box model read mask coefficients as classes (mAP 0) → fixed evaluation.
- Phone bench schema mismatch (device mAP 0) → schema check before scoring.
- `--source-fps 10` on 29.7 fps video, degenerate boxes crashing 7/15 sessions → runtime contract fix (P3).
- Gate read fields the runtime never wrote → gate re-graded after the runtime report contract was fixed.
- WSL out-of-memory during int8 calibration (E5 part Q) → calibration reduced to 300 images, logged as a deviation before results.
- onnxruntime CPU package replaced onnxruntime-gpu in the training venv during an export, so a first R1 FCW replay ran without
  the CUDA provider. That run was discarded; its log is kept as `D:\FA26AI71_d4\w4\fcw_r1_INVALID_ort_cpu.log`, and
  `D:\FA26AI71_d4\w4\fcw_r1.sh` now sets `YOLO_AUTOINSTALL=false` and stops unless onnxruntime lists `CUDAExecutionProvider`.
  No vault or doc note records how it was detected (observed in this session's logs).
- Lesson: one-seed claims were withdrawn after the D1 seed spread was measured; every later decision is pre-registered with
  3 seeds and paired bootstrap.

## 15. Professor review items
Sources: `docs/reports/task2/Task2_Review_Professor_20261016.md`, `Task2_Review_Professor_round2_20261016.md`.

| Item | Comment | Status |
|---|---|---|
| M4 | RT-01 measured at 640, runtime uses 960 | fixed: measured at 960 (§4) |
| M5 | "100 % motorcycle" without truth; D3 never predicts bicycle, pedestrian 121 → 10 (class collapse) | renamed to predicted share; collapse reported as negative (§7); GT pack built later |
| M6 | phone int8 called equivalent to PC | rewritten with numbers (§11) |
| M7 | int8/fp32 speed ratio measured while fp32 drifted; x86 CPU is a poor proxy for ARM | re-measured on the A73, alternating fp32/int8 runs (vault note 2026-10-16 int8 CLRNet on device); see N14 |
| M8 | detector chosen on one seed, no test | 3 seeds and image bootstrap added (§2); caveats in N12 |
| M9 | κ was LLM–human, not human–human | renamed; human κ still open (§16) |
| M10 | FA/h gate unsupported | partially addressed by FCW studies (§12) |
| M13 | no ethics/privacy section (plates, faces, images sent to an LLM, BDD licence) | added (§1); retention policy and BDD-licence check still open (§16) |
| N1 | TTC sets underpowered (v6: 10 events), safegap "0 false alarms" meaningless when nothing warns | still true for the R1 CARLA runs; stated in §12 |
| N12 | bootstrap on the val split used to pick `best.pt`, 500 resamples, 2 comparisons uncorrected | stated as caveats (§2); not re-run |
| N14 | int8 A73 GO from 3 pairs, median near the threshold; no full-app fps with int8 | open for the old int8 path; the E5 path is fp16 (§11) |
| N19 | val used for selection, no A73 test | embargo frames not labelled or scored; FCW whole-clip replays pass their time windows (§12); D5 plan uses held-out folds |
| C3 | "collision warning" without TTC numbers | CARLA TTC/FCW scoring added (§12) |
| C4 | "real-time 10 fps" | corrected to measured 17.9 fps, INT-01 FAIL (§4) |

## 16. Open items and known gaps
- Blind human review of agent verdicts (`d5/blind_v1`, `d5/blind_w2`) → κ; until then W2 is provisional.
- D5 human labels (CVAT) and retraining; an independent drive (other day/route) for evaluation.
- True/false labels for the new FCW onsets of R1, and an FCW test on clips that no model trained on.
- Phone: parity for D-d; lane throughput; thermal policy; G2 of E5 not measured.
- Data retention/deletion policy and BDD100K licence check for crops sent to an LLM (M13).
- Not found in any result file (not estimated): human κ for object labels, gate-report rows for RT-01 and INT-01, R2 result;
  `y_det_cm.png` is referenced by the Task 2 report script but missing. E1 numbers are cited from the vault note; the E1 result
  JSON exists locally (`D:\FA26AI71_e1\e1_results_v1.json`) but is not wired into the number table.

## 17. Reproducibility
- Branches (after the 2026-11-03 rename; map in `docs/BRANCHES.md`): `release/fa26ai71-20261104` (all merged),
  `object/dev-d4-base` (D4/W2/R5), `object/exp-e5-phone-students` (E5), `app/exp-e5-phone-bench` (phone), `object/exp-small-box-gt5`
  (small-box, GT5, D5 pre-reg), `object/train-m{1,2,3}-*` (Task 2 machines).
- Main scripts: `object_rv2/e5/e5.py`, `e5_phone_variants.py`; `object_rv2/d5_labels/w2_decide.py`, `gt4_table.py`, `r5_cost.py`;
  `Phân chia/Integration_Triet_Khang/machine/exp/d4_eval.py`; `scripts/phone/push_bench.ps1`, `e5_phone_bench.py`;
  report: `scripts/report/check_object_numbers.py`, `render_object_report.py`, `derive_object_summaries.py` (writes the two
  local summary JSONs cited in §11 and §12).
- Environment: Ultralytics 8.4.171 (train) / 8.4.82 (TFLite export), torch 2.11.0+cu128, RTX 5060 Ti 16 GB (train), RTX 4060 laptop
  (final latency), Samsung Galaxy A73 SM-A736B (phone).
- Data locations: `DATA_LOCATIONS.md`; artifact index `docs/ARTIFACTS.md`.

## 18. References
Main sources (most from `Phân chia/Integration_Triet_Khang/REFERENCES.md`):
- Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024, arXiv:2405.14458.
- Jocher et al., Ultralytics YOLOv8 / YOLO11 (software, v8.4.171).
- Ultralytics YOLO26 (software; used for E5 run D-a). Not in REFERENCES.md.
- Gupta, Dollár, Girshick, *LVIS: A Dataset for Large Vocabulary Instance Segmentation*, CVPR 2019, arXiv:1908.03195
  (repeat factor sampling, used for the RFS list).
- Zhang et al., *ByteTrack*, ECCV 2022, arXiv:2110.06864. Aharon et al., *BoT-SORT*, arXiv:2206.14651, 2022.
- Luiten et al., *HOTA*, IJCV 2020; TrackEval (code).
- Yu et al., *BDD100K*, CVPR 2020. Geiger et al., *KITTI*, CVPR 2012. Caesar et al., *nuScenes*, CVPR 2020. Lin et al., *COCO*, ECCV 2014.
- Yang et al., *CompCars*, CVPR 2015. Luo et al., *MIO-TCD*, IEEE TIP 2018.
- Dollár et al., *Pedestrian Detection: An Evaluation of the State of the Art*, TPAMI 2012 (small-object scale).
- Hoiem et al., *Putting Objects in Perspective*, CVPR 2006; Stein et al., IEEE IV 2003 (range from a monocular camera).
- Byrne & Taylor, ICRA 2009 (expansion / TTC). Jacob et al., CVPR 2018; Krishnamoorthi, arXiv:1806.08342 (quantisation).
- Varma et al., *IDD*, WACV 2019; Ghiasi et al., *Copy-Paste*, CVPR 2021 (gap plan).
- Boonsirisumpun et al., *Vehicle image datasets for image classification* (VTID2), Data in Brief 2024 — reviewed, not used;
  not in REFERENCES.md.

## Appendix A — Number sources

Every number above comes from this table (`docs/reports/object/object_numbers.json`), checked against its source by `scripts/report/check_object_numbers.py`. Roots: `git` = this repository, `local_d4` = `D:\FA26AI71_d4`, `wsl_obj` = WSL `~/adas_object_work`, `local_quan` = `E:\FA26AI71_Quan\artifacts`, `vault` = research vault `wiki/ai-research/cv/adas`. Local roots are not in git; see `docs/ARTIFACTS.md` and `DATA_LOCATIONS.md`.

| id | value | metric | source |
|---|---|---|---|
| `t2_v8s_map5095` | 0.2999 | Task2 YOLOv8s BDD val mAP50-95, 10 classes, 640, seed 17 | `wsl_obj:results_machine_3_heavy/result_yolov8s_seed17.json` key `metrics_val/mAP50_95` |
| `t2_y11s_map5095` | 0.2957 | Task2 YOLO11s BDD val mAP50-95, 10 classes, 640, seed 17 | `wsl_obj:results_machine_2_medium/result_yolo11s_seed17.json` key `metrics_val/mAP50_95` |
| `t2_v10s_map5095` | 0.2967 | Task2 YOLOv10s BDD val mAP50-95, 10 classes, 640, seed 17 | `wsl_obj:results_machine_1_light/result_yolov10s_seed17.json` key `metrics_val/mAP50_95` |
| `t2_v8s_map5095_3seed_mean` | 0.2989 | YOLOv8s mAP50-95 mean of 3 seeds | `git:docs/reports/review2/charts/bdd_seeds.json` key `yolov8s_640_bdd_val_mAP50_95/mean` |
| `t2_v8s_map5095_3seed_std` | 0.0012 | YOLOv8s mAP50-95 std of 3 seeds | `git:docs/reports/review2/charts/bdd_seeds.json` key `yolov8s_640_bdd_val_mAP50_95/std` |
| `trk_rep_botsort_idf1` | 0.7117 | KITTI report split IDF1 BoT-SORT 960 (chosen) | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/report_split/yolov8s botsort 960 conf0.25 (chosen)/IDF1` |
| `trk_rep_bytetrack_idf1` | 0.7068 | report IDF1 ByteTrack 640 baseline | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/report_split/yolov8s bytetrack 640 conf0.25 (baseline)/IDF1` |
| `rt01_trt_p95_960` | 7.67 | RT-01 TRT FP16 p95 @960 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_deploy_960.json` key `models/tensorrt_fp16/total_p95` |
| `int01_laptop_fps` | 17.88 | INT-01 fps RTX4060 laptop | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/int01_a73_30fps_4060.json` key `by_config/trt_det_mask/throughput_fps/mean` |
| `int01_pc_fps` | 29.23 | INT-01 full pipeline fps PC (5060Ti) TRT | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/int01_a73_30fps_pc.json` key `by_config/trt_det_mask/throughput_fps/mean` |
| `int01_gate_fps` | 29.50 | INT-01 gate fps | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/int01_a73_30fps_pc.json` key `gate_int01/throughput_fps_min` |
| `d4_minus_d1_foldA` | 0.0009 | D4 - D1 (D1 seed 17 only) pooled AP, old truth (GT at D4 time), D4 scorer a73-fold-ap-v1, remap on, test fold A | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/A/mean` |
| `d4_minus_d1_foldA_lo` | -0.0229 | CI low | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/A/ci95/0` |
| `d4_minus_d1_foldA_hi` | 0.0250 | CI high | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/A/ci95/1` |
| `d4_10c_minus_d1_gt4_A` | 0.0457 | D4_10c_minus_D1 AP7 on GT4, test fold A (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_10c_minus_D1/mean` |
| `d4_10c_minus_d1_gt4_B` | 0.0493 | D4_10c_minus_D1 AP7 on GT4, test fold B (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_10c_minus_D1/mean` |
| `d47c_minus_d1_gt4_A` | 0.0408 | D4-7c - D1 AP7 GT4 fold A | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_7c_minus_D1/mean` |
| `d47c_minus_d1_gt4_B` | 0.0530 | same fold B | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_7c_minus_D1/mean` |
| `w2_r1_minus_d1_A` | 0.0568 | R1 - D1 fold A mean | `local_d4:w2_decision.json` key `folds/A/R1_minus_D1/mean` |
| `w2_r1_minus_d1_B` | 0.0586 | R1 - D1 fold B mean | `local_d4:w2_decision.json` key `folds/B/R1_minus_D1/mean` |
| `w2_r1_minus_d47c_A` | 0.0167 | R1 - D4-7c AP7 GT4w2 test fold A | `local_d4:w2_decision.json` key `folds/A/R1_minus_D4_7c/mean` |
| `w2_r1_minus_d47c_A_lo` | 0.0075 | CI low | `local_d4:w2_decision.json` key `folds/A/R1_minus_D4_7c/ci95/0` |
| `w2_r1_minus_d47c_A_hi` | 0.0375 | CI high | `local_d4:w2_decision.json` key `folds/A/R1_minus_D4_7c/ci95/1` |
| `w2_r1_minus_d47c_B` | 0.0066 | R1 - D4-7c AP7 GT4w2 test fold B | `local_d4:w2_decision.json` key `folds/B/R1_minus_D4_7c/mean` |
| `w2_r1_minus_d47c_B_lo` | -0.0032 | CI low | `local_d4:w2_decision.json` key `folds/B/R1_minus_D4_7c/ci95/0` |
| `w2_r1_minus_d47c_B_hi` | 0.0301 | CI high | `local_d4:w2_decision.json` key `folds/B/R1_minus_D4_7c/ci95/1` |
| `r5_ap5_diff_A` | 0.0051 | R5 - D4-7c AP5 fold A | `local_d4:w2_decision.json` key `r5_verdict/ap5_diff/A/mean` |
| `r5_ap5_diff_B` | -0.0042 | same fold B | `local_d4:w2_decision.json` key `r5_verdict/ap5_diff/B/mean` |
| `e5_db_tflite` | 0.5748 | D-b TFLite | `local_d4:out/E5_m1quan-5060ti_20261101/D-b/result.json` key `tflite/D-b_544x960_float16.tflite/mAP50` |
| `e5_dc_tflite` | 0.5745 | D-c TFLite | `local_d4:out/E5_m1quan-5060ti_20261101/D-c/result.json` key `tflite/D-c_544x960_float16.tflite/mAP50` |
| `e5_g1` | 0.5673 | E5 gate G1 | `local_d4:out/E5_m1quan-5060ti_20261101/plan_locked.json` key `class_set/G1_threshold` |
| `e5_dd_minus_db` | 0.0737 | D-d - D-b mean | `local_d4:phone_e5/e5dd_foldB_v1.json` key `D-d_minus_D-b/mean` |
| `e5_dd_minus_d1` | 0.0004 | D-d - D1 (3 seeds) AP7 fold B, GT4w2 | `local_d4:phone_e5/e5dd_foldB_v1.json` key `D-d_minus_D1_3seeds/mean` |
| `ph_p_box_match` | 0.9945 | part P box match | `git:docs/reports/e5/phone_bench_v1.json` key `detector_parity/bdd_acc_yolo11n_gpu/gates/D_box_match` |
| `ph_q_cand_ms` | 74.60 | part Q candidate total ms p50 | `git:docs/reports/e5/phone_fps_v1.json` key `phone_candidate/bench_total_ms_p50` |
| `ph_q_cand_stream_fps` | 9.60 | candidate object-only stream fps | `git:docs/reports/e5/phone_fps_v1.json` key `phone_candidate/object_only_stream_fps` |
| `ph_stream_544_lane_fps` | 3.64 | A73 10-min stream fps_out_mean, uncapped thermal policy: stream_544x960_fp16_gpu_uncapped | `git:docs/reports/e5/phone_fps_v1.json` key `stream/stream_544x960_fp16_gpu_uncapped/fps_out_mean` |
| `fcw_a73_pkg10_per10` | 22.06 | A73 onsets per 10 min pkg10 | `local_d4:w4/fcw_r1_gate_v1.json` key `fcwr1base/per_10min` |
| `fcw_a73_r1_per10` | 19.34 | same R1 | `local_d4:w4/fcw_r1_gate_v1.json` key `fcwr1r1/per_10min` |
| `carla_fcw2_recall_base` | 0.8182 | CARLA fcw2 event recall pkg10 | `local_d4:carla_r1/ttc_fcw_fcw2_base.json` key `results/warn_ttc_lt_3.0s/event_recall` |
| `carla_fcw2_recall_r1` | 0.9091 | same R1 | `local_d4:carla_r1/ttc_fcw_fcw2_r1.json` key `results/warn_ttc_lt_3.0s/event_recall` |
| `carla_fcw2_lead_r1` | -1.90 | CARLA fcw2 median warning lead time s, negative = after GT TTC<3 s (r1) | `local_d4:carla_r1/ttc_fcw_fcw2_r1.json` key `results/warn_ttc_lt_3.0s/lead_time_s_median` |
| `a73_eval_a73_frames` | 400 | A73 phone frames in the 597-frame eval pack | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_eval_dash_frames` | 197 | second VN dashcam frames in the eval pack | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_eval_night_frames` | 129 | dark dashcam frames among the 597 eval frames | `vault:experiments/2026-11-01-small-box-range-gate-gt5-pilot.md` (doc line) |
| `a73_session_groups` | 33 | fold split by session groups | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_foldA_a73` | 191 | fold A A73 frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_foldA_dash` | 107 | fold A dashcam frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_foldB_a73` | 209 | fold B A73 frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_foldB_dash` | 90 | fold B dashcam frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_silver_guard_s` | 60 | silver frames dropped within N s of an eval/embargo frame | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_dhash_le4` | 44 | A73 eval frames with a silver near-duplicate (dHash <= 4 bit) | `git:docs/reports/review2/charts/near_duplicates.json` key `a73_eval_vs_silver/le4` |
| `a73_dhash_inspected` | 8 | near-duplicate pairs inspected by eye (0 real duplicates) | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `a73_embargo_frames` | 850 | embargo frames (A73 749 + dashcam 101) | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `gt4_agent_clusters` | 2619 | GT4: agent (Claude) verdicts on never-reviewed candidate clusters | `git:docs/reports/review2/w2_w3_preregistration.md` (doc line) |
| `gt4_added_objects` | 1687 | GT4 objects added by agent verdicts | `local_d4:small_box/gt4_additions_v1.json` key `folds/*/added/objects/sum` |
| `gt4_added_lowconf` | 1378 | of which conf < 0.25 | `local_d4:small_box/gt4_additions_v1.json` key `folds/*/added/conf<0.25/sum` |
| `gt4_unreachable` | 1445 | GT4 added objects with no same-label member at conf >= 0.25 (unreachable by the scorer) | `local_d4:small_box/gt4_additions_v1.json` key `folds/*/added/unreachable/sum` |
| `anon_faces` | 4301 | faces blurred (EgoBlur) in 597 + 6064 frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `anon_plates` | 13110 | licence plates blurred | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `anon_audit_frames` | 50 | anonymisation audit frames | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `d1_bdd_map50_10c` | 0.5849 | D1 BDD val mAP50 10 classes 960 | `local_d4:eval_d4/d1_bdd_val_same_settings.json` key `mAP50` |
| `d1_bdd_map50_7c` | 0.6303 | D1 BDD val mAP50 7 classes 960 rect (E5 sanity) | `local_d4:out/E5_m1quan-5060ti_20261101/d1_sanity.json` key `mAP50` |
| `t2_v10n_map5095` | 0.2461 | YOLOv10n baseline-1 mAP50-95 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` key `metrics_val/mAP50_95` |
| `t2_v8s_minus_v10s` | 0.0026 | YOLOv8s - YOLOv10s mAP50-95 (bootstrap) | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` key `paired_diff/yolov8s - yolov10s/point` |
| `t2_v8s_minus_v10s_lo` | 0.0001 | CI low | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` key `paired_diff/yolov8s - yolov10s/ci95/0` |
| `t2_v8s_minus_v10s_hi` | 0.0051 | CI high | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` key `paired_diff/yolov8s - yolov10s/ci95/1` |
| `t2_v8s_minus_y11s` | 0.0041 | YOLOv8s - YOLO11s mAP50-95 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` key `paired_diff/yolov8s - yolo11s/point` |
| `t2_boot_n` | 500 | Task 2 image bootstrap resamples | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` key `n_boot` |
| `t2_v8s_map5095_960` | 0.3199 | YOLOv8s @960 BDD mAP50-95 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `experiments/yolov8s_ft960/bdd_val_map50_95/v1@960` |
| `t2_v8s_ft960_map5095` | 0.3306 | YOLOv8s fine-tuned 960 mAP50-95 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `experiments/yolov8s_ft960/bdd_val_map50_95/ft@960` |
| `seg_ft960_box` | 0.2990 | yolov8s-seg ft@960 box mAP (insseg val) | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `masks/evidence/bdd_insseg_val/ft@960/box` |
| `seg_ft960_mask` | 0.2538 | yolov8s-seg ft@960 mask mAP | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `masks/evidence/bdd_insseg_val/ft@960/mask` |
| `trk_sel_botsort_idf1` | 0.8726 | KITTI selection split IDF1 BoT-SORT 960 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/selection_split/yolov8s botsort 960 conf0.25/IDF1` |
| `trk_rep_botsort_mota` | 0.6419 | same MOTA | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/report_split/yolov8s botsort 960 conf0.25 (chosen)/MOTA` |
| `trk_rep_fp16_idf1` | 0.7166 | report IDF1 BoT-SORT 960 FP16 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/report_split/yolov8s botsort 960 conf0.25 half (chosen, FP16 as specified)/IDF1` |
| `trk_rep_fp16_mota` | 0.6391 | same MOTA | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/report_split/yolov8s botsort 960 conf0.25 half (chosen, FP16 as specified)/MOTA` |
| `trk_sel_bytetrack_idf1` | 0.8130 | KITTI selection IDF1 ByteTrack 640 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/selection_split/yolov8s bytetrack 640 conf0.25/IDF1` |
| `trk_sel_seg_idf1` | 0.4460 | KITTI selection IDF1 seg ByteTrack 640 | `git:Phân chia/Integration_Triet_Khang/protocol/tracking_protocol_v2.json` key `results/selection_split/yolov8s-seg bytetrack 640 conf0.25/IDF1` |
| `trk_gmc_heldout_idf1` | 0.7166 | BoT-SORT GMC protocol held-out IDF1 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_filtered_v1.json` key `heldout_protocol/filtered/IDF1` |
| `trk_gmc_w240_idf1` | 0.7052 | GMC downscale W240 held-out IDF1 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_filtered_v1.json` key `heldout_W240/filtered/IDF1` |
| `trk_cost_botsort_ms` | 22.15 | tracker cost BoT-SORT p50 ms RTX4060 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/tracker_cost_4060.json` key `botsort_shipped/p50_ms` |
| `trk_cost_bytetrack_ms` | 7.21 | tracker cost ByteTrack p50 ms | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/tracker_cost_4060.json` key `bytetrack/p50_ms` |
| `rt01_trt_p50_960` | 6.30 | RT-01 TRT FP16 p50 ms @960 RTX4060 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_deploy_960.json` key `models/tensorrt_fp16/total_p50` |
| `rt01_pt_p95_960` | 17.22 | RT-01 PyTorch p95 @960 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_deploy_960.json` key `models/pytorch_fp16/total_p95` |
| `lat_d41_trt_p95` | 5.81 | D4.1 TRT FP16 960 p95 ms (GPU not recorded in trt_report.json; vault note 2026-10-23 says RTX 5060 Ti) | `local_d4:latency_d41/trt_report.json` key `engine/latency_p95_ms` |
| `lat_r1_total_p95` | 7.56 | R1 TRT 1280 total p95 ms (W2 guard) | `local_d4:w2_decision.json` key `w2/candidates/R1/latency/total_p95_ms` |
| `w2_total_limit` | 8.48 | latency guard on the total reading (1.5 x D1 5.65 ms) | `git:docs/reports/review2/w2_w3_preregistration.md` (doc line) |
| `vt_v1_car_as_truck` | 66 | v1 classifier: share of BDD car boxes predicted truck | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_car_top1` | 0.9105 | vehicle type car head top-1 (unseen-model val) | `wsl_obj:results_machine_1_light/result_yolo11s-cls-car_seed17.json` key `metrics_val/top1` |
| `vt_car_top1_doc` | 0.9070 | car head top-1 as written in VEHICLE_TYPE.md (superseded) | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_truck_top1` | 0.9474 | vehicle type truck head top-1 | `wsl_obj:results_machine_1_light/result_yolo11s-cls-truck_seed17.json` key `metrics_val/top1` |
| `vt_truck_val_pickup_n` | 4289 | truck head val crops of class pickup | `wsl_obj:results_machine_1_light/result_yolo11s-cls-truck_seed17.json` key `metrics_val/per_class_n/pickup` |
| `vt_truck_val_n` | 6649 | truck head val crops | `wsl_obj:results_machine_1_light/result_yolo11s-cls-truck_seed17.json` key `metrics_val/n_val` |
| `vt_truck_mean_class_acc` | 0.8975 | truck head mean class accuracy (val) | `wsl_obj:results_machine_1_light/result_yolo11s-cls-truck_seed17.json` key `metrics_val/mean_class_accuracy` |
| `vt_v2_car_silver` | 0.8100 | v2 car head BDD silver accuracy | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_v2_truck_silver_unmerged` | 0.4840 | v2 truck head silver accuracy without heavy_truck merge | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_v2_truck_silver_merged` | 0.7850 | v2 truck heavy_truck merged silver accuracy | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_truck_silver_n` | 93 | truck silver set size (merge + thresholds chosen on it) | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `vt_silver_human_agree` | 49 | silver vehicle-type labels confirmed by a human (of 50) | `git:Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md` (doc line) |
| `e1_subtype_acc_frame` | 0.3100 | E1 truck sub-type head accuracy per frame (CARLA) | `vault:experiments/2026-10-22-e1-truck-container-size-prior.md` (doc line) |
| `vt_phone_g1_absrel` | 0.1869 | phone vtype G1 CARLA v6 AbsRel with type | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/vtype_decision.json` key `gates/G1_carla_better_than_v1/phone_type` |
| `vt_phone_g1_class_prior` | 0.1960 | same, class prior | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/vtype_decision.json` key `gates/G1_carla_better_than_v1/phone_class_prior` |
| `rng_kitti_absrel_p50` | 0.0690 | KITTI Tracking clean test seqs 0000-0012 (pkg10 runtime): fused object range AbsRel p50 vs LiDAR | `local_quan:risk/kitti_full_v1/decision_kitti_full_v1.json` key `per_cue_clean_absrel_p50/fused` |
| `rng_kitti_size_p50` | 0.0650 | KITTI Tracking clean test 0000-0012: size cue alone AbsRel p50 | `local_quan:risk/kitti_full_v1/decision_kitti_full_v1.json` key `per_cue_clean_absrel_p50/size` |
| `rng_runtime_fused_absrel` | 0.1402 | range fusion ablation, KITTI Tracking report split: runtime fused (size + ground) mean AbsRel | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation_v1.json` key `splits/report/runtime/abs_rel` |
| `rng_size_only_absrel` | 0.1052 | range fusion ablation, KITTI Tracking report split: size cue only, mean AbsRel | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation_v1.json` key `splits/report/size_only/abs_rel` |
| `p1_v5_too_close_f1` | 0.8812 | CARLA P1 v5 TOO_CLOSE F1 test | `local_quan:risk/safe_gap_20261013/decision_p1_v5.json` key `gates/f1_too_close_pred_range/value` |
| `e1_trailer_bias_merged` | 0.3300 | E1 container range bias merged prior | `vault:experiments/2026-10-22-e1-truck-container-size-prior.md` (doc line) |
| `e1_trailer_bias_split` | 0.0400 | E1 bias split prior | `vault:experiments/2026-10-22-e1-truck-container-size-prior.md` (doc line) |
| `e2_car_recall_lt25_d1` | 0.9000 | E2 car recall <25 px D1 A73 | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `e2_car_recall_lt25_d41` | 0.7000 | E2 car recall <25 px D4.1 | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `e2_d41_recall_conf010` | 0.9100 | E2 D4.1 car recall <25 px at conf 0.10 | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `e2_fy_px` | 1278 | A73 focal length fy px used in E2 | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `e2_dist_25px_m` | 77 | distance of a 1.5 m car at 25 px on the A73 | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `e2_stop_80_m` | 86 | required detection distance at 80 km/h (stationary lead, 0.5+1.5 s, 6 m/s2) | `vault:experiments/2026-10-23-e2-d4-tradeoffs-fcw-range.md` (doc line) |
| `d1_bdd_map5095_7c` | 0.3797 | D1 7-class mAP50-95 | `local_d4:out/E5_m1quan-5060ti_20261101/d1_sanity.json` key `mAP50_95` |
| `d3_ped_pred_before` | 121 | D3 silver fine-tune: pedestrian predictions before | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `d3_ped_pred_after` | 10 | D3 silver fine-tune: pedestrian predictions after | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `d4_minus_d1_foldB` | 0.0339 | same, test fold B | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/B/mean` |
| `d4_minus_d1_foldB_lo` | 0.0156 | CI low | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/B/ci95/0` |
| `d4_minus_d1_foldB_hi` | 0.0523 | CI high | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_d4_minus_d1remap/B/ci95/1` |
| `d4_10c_minus_d1_gt4_A_lo` | 0.0021 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_10c_minus_D1/ci95/0` |
| `d4_10c_minus_d1_gt4_A_hi` | 0.0958 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_10c_minus_D1/ci95/1` |
| `d4_10c_minus_d1_gt4_B_lo` | 0.0303 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_10c_minus_D1/ci95/0` |
| `d4_10c_minus_d1_gt4_B_hi` | 0.0661 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_10c_minus_D1/ci95/1` |
| `d42_minus_d12_foldA` | -0.0657 | D4.2 minus D1.2 (both car conf >= 0.15, others 0.25) AP fold A, old truth + 299 reviewed low-conf boxes | `git:docs/reports/review2/charts/d42_compare_A.json` key `overall/D1.2/left_minus_right/mean` |
| `d42_minus_d12_foldA_lo` | -0.0925 | CI low | `git:docs/reports/review2/charts/d42_compare_A.json` key `overall/D1.2/left_minus_right/ci95/0` |
| `d42_minus_d12_foldA_hi` | -0.0392 | CI high | `git:docs/reports/review2/charts/d42_compare_A.json` key `overall/D1.2/left_minus_right/ci95/1` |
| `ap7_d1_gt4_A` | 0.4490 | AP7 D1 GT4 fold A | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D1/mean` |
| `ap7_d47c_gt4_A` | 0.4898 | AP7 D4-7c GT4 fold A | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_7c/mean` |
| `d47c_minus_d1_gt4_A_lo` | -0.0023 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_7c_minus_D1/ci95/0` |
| `d47c_minus_d1_gt4_A_hi` | 0.0900 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_7c_minus_D1/ci95/1` |
| `d47c_minus_d1_gt4_B_lo` | 0.0285 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_7c_minus_D1/ci95/0` |
| `d47c_minus_d1_gt4_B_hi` | 0.0737 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_7c_minus_D1/ci95/1` |
| `d1_minus_ctl_gt4_A` | -0.0090 | D1_minus_Control AP7 on GT4, test fold A (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D1_minus_Control/mean` |
| `d1_minus_ctl_gt4_A_lo` | -0.0205 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D1_minus_Control/ci95/0` |
| `d1_minus_ctl_gt4_A_hi` | 0.0039 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D1_minus_Control/ci95/1` |
| `d1_minus_ctl_gt4_B` | -0.0077 | D1_minus_Control AP7 on GT4, test fold B (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D1_minus_Control/mean` |
| `d1_minus_ctl_gt4_B_lo` | -0.0178 | CI low | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D1_minus_Control/ci95/0` |
| `d1_minus_ctl_gt4_B_hi` | -0.0007 | CI high | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D1_minus_Control/ci95/1` |
| `d47c_minus_ctl_gt4_A` | 0.0318 | D4_7c_minus_Control AP7 on GT4, test fold A (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/A/D4_7c_minus_Control/mean` |
| `d47c_minus_ctl_gt4_B` | 0.0453 | D4_7c_minus_Control AP7 on GT4, test fold B (3 seeds each) | `local_d4:d5/gt4_table_v1.json` key `gt/gt4/B/D4_7c_minus_Control/mean` |
| `d4_mask_on_minus_off_A` | 0.0607 | ignore-mask ablation: D4 mask-on - mask-off AP, test fold A | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_mask_on_minus_mask_off/A/mean` |
| `d4_mask_on_minus_off_B` | 0.0720 | ignore-mask ablation: D4 mask-on - mask-off AP, test fold B | `local_d4:d4_decision_2fold_v1.json` key `decision/paired_mask_on_minus_mask_off/B/mean` |
| `r9_human_only_minus_d4_B` | 0.0005 | R9 human labels only (no silver) - D4, fold B | `vault:experiments/2026-10-23-d4-vn-finetune-final.md` (doc line) |
| `silver_rider_boxes` | 1885 | silver pedestrian->rider rule (>= 50 % inside a two-wheeler): boxes changed | `git:docs/reports/review2/Object_Review2_FA26AI71.md` (doc line) |
| `d1_seed_a73_lo` | 0.5980 | worst seed | `vault:experiments/2026-10-26-correction-d4-same-parent-seed-variance.md` (doc line) |
| `d1_seed_a73_hi` | 0.6320 | D1 seeds on A73 fold A (old truth): best seed | `vault:experiments/2026-10-26-correction-d4-same-parent-seed-variance.md` (doc line) |
| `d1_seed_a73_std` | 0.0170 | std of the 3 seeds | `vault:experiments/2026-10-26-correction-d4-same-parent-seed-variance.md` (doc line) |
| `w2_ap7_d1_A` | 0.4360 | W2 AP7 D1 fold A GT4w2 | `local_d4:w2_decision.json` key `folds/A/D1/ap7/mean` |
| `w2_ap7_r1_A` | 0.4928 | W2 AP7 R1 fold A | `local_d4:w2_decision.json` key `folds/A/R1/ap7/mean` |
| `w2_r1_minus_d1_A_lo` | 0.0227 | CI low | `local_d4:w2_decision.json` key `folds/A/R1_minus_D1/ci95/0` |
| `w2_r1_minus_d1_A_hi` | 0.1036 | CI high | `local_d4:w2_decision.json` key `folds/A/R1_minus_D1/ci95/1` |
| `w2_ap7_d1_B` | 0.4213 | AP7 D1 fold B | `local_d4:w2_decision.json` key `folds/B/D1/ap7/mean` |
| `w2_ap7_r1_B` | 0.4799 | AP7 R1 fold B | `local_d4:w2_decision.json` key `folds/B/R1/ap7/mean` |
| `w2_r1_minus_d1_B_lo` | 0.0410 | CI low | `local_d4:w2_decision.json` key `folds/B/R1_minus_D1/ci95/0` |
| `w2_r1_minus_d1_B_hi` | 0.0935 | CI high | `local_d4:w2_decision.json` key `folds/B/R1_minus_D1/ci95/1` |
| `w2_r1_bdd7_min` | 0.3917 | min BDD7 mAP50-95 over 6 R1 runs | `local_d4:w2_decision.json` key `w2/candidates/R1/bdd7/runs/min` |
| `w2_r1_kitti_ttc_mae_A` | -0.0974 | R1 KITTI TTC MAE diff fold A | `local_d4:w2_decision.json` key `w2/candidates/R1/kitti/folds/A/ttc_mae/mean` |
| `w2_r1_inf_p95` | 3.23 | R1 @1280 inference-only p95 ms (RTX 5060 Ti) | `git:docs/reports/review2/w2_w3_preregistration.md` (doc line) |
| `w2_inf_limit` | 2.69 | latency guard on the inference-only reading (1.5 x D1 1.79 ms) | `git:docs/reports/review2/w2_w3_preregistration.md` (doc line) |
| `w2_r1_minconf015_A` | 0.0129 | R1 gain at min-conf 0.15 fold A | `local_d4:w2_decision.json` key `sensitivity/min_conf_0.15/A/R1_minus_D1_ap7/mean` |
| `w2_r1_minconf015_B` | 0.0156 | same fold B | `local_d4:w2_decision.json` key `sensitivity/min_conf_0.15/B/R1_minus_D1_ap7/mean` |
| `r5_moto_drop_A` | 0.0112 | R5 motorcycle AP drop fold A | `local_d4:w2_decision.json` key `r5_verdict/class_drops/A/motorcycle` |
| `r5_rider_drop_B` | 0.0188 | R5 rider AP drop fold B | `local_d4:w2_decision.json` key `r5_verdict/class_drops/B/rider` |
| `sb_range_test_false_before` | 7.33 | test false onsets /10 min before | `local_d4:small_box/fcw_gate_test_v2_range.json` key `a73/cuts/34.2/false_per_10min_before` |
| `sb_range_test_false_after` | 4.00 | after gate | `local_d4:small_box/fcw_gate_test_v2_range.json` key `a73/cuts/34.2/false_per_10min_after` |
| `sb_range_dev_far` | 0.5510 | small-box range gate dev FAR reduction | `local_d4:small_box/fcw_gate_dev_v2_range.json` key `a73/cuts/34.2/FAR_reduction` |
| `gt5_pilot1_recall` | 0.6122 | GT5 agent pilot 1 recall | `local_d4:d5/gt5_agent/pilot/pilot_score_v1.json` key `recall` |
| `gt5_pilot2_recall` | 0.6949 | GT5 pilot 2 recall | `local_d4:d5/gt5_agent/pilot2/pilot_score_v1.json` key `recall` |
| `e5_da_tflite` | 0.5742 | D-a TFLite mAP50 7c | `local_d4:out/E5_m1quan-5060ti_20261101/D-a/result.json` key `tflite/D-a_e2e_544x960_float16.tflite/mAP50` |
| `e5_db_pt` | 0.5800 | D-b .pt mAP50 | `local_d4:out/E5_m1quan-5060ti_20261101/D-b/result.json` key `pt/mAP50` |
| `e5_dd_tflite` | 0.5788 | D-d TFLite | `local_d4:out/E5_m1quan-5060ti_20261101/D-d/result.json` key `tflite/D-d_544x960_float16.tflite/mAP50` |
| `nano10_db` | 0.4060 | D-b 10-class mAP50 | `local_d4:phone_e5/nano10_val.json` key `D-b/mAP50_10` |
| `e5_g2_threshold` | 0.8050 | E5 gate G2 (A73 fold B class accuracy, 'measured elsewhere') | `local_d4:out/E5_m1quan-5060ti_20261101/plan_locked.json` (doc line) |
| `e5_g3_ped_gap_lo` | 0.0600 | G3: nano pedestrian AP50 below D1, low end | `git:docs/reports/e5/E5_report.md` (doc line) |
| `e5_g3_ped_gap_hi` | 0.0700 | G3: high end | `git:docs/reports/e5/E5_report.md` (doc line) |
| `e5_dd_foldB_ap7` | 0.4217 | D-d AP7 A73 fold B | `local_d4:phone_e5/e5dd_foldB_v1.json` key `AP7/D-d (yolo11n, BDD+A73 fold A)` |
| `e5_db_foldB_ap7` | 0.3479 | D-b AP7 fold B | `local_d4:phone_e5/e5dd_foldB_v1.json` key `AP7/D-b (yolo11n, BDD only)` |
| `e5_dd_minus_d1_lo` | -0.0146 | CI low | `local_d4:phone_e5/e5dd_foldB_v1.json` key `D-d_minus_D1_3seeds/ci95/0` |
| `e5_dd_minus_d1_hi` | 0.0322 | CI high | `local_d4:phone_e5/e5dd_foldB_v1.json` key `D-d_minus_D1_3seeds/ci95/1` |
| `e5_lane_f1` | 0.7942 | L-a CULane VAL F1 | `local_d4:out/E5_m1quan-5060ti_20261101/L-a/val_metrics.json` key `f1` |
| `v1_phone_int8_map50` | 0.2855 | validation v1 phone YOLO int8 320 mAP50 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/validation_summary.json` key `gates/object_int8_vs_fp32_mAP50/int8` |
| `v1_phone_int8_parity` | 0.6476 | validation v1 on-device int8 parity IoU>=0.9 | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/validation_summary.json` key `gates/parity_object_int8/rate` |
| `ph_p_parity_gpu_mapdiff` | 0.0034 | part P parity |mAP| GPU | `git:docs/reports/e5/phone_bench_v1.json` key `detector_parity/bdd_acc_yolo11n_gpu/gates/A_map_abs_diff` |
| `ph_p_lane_match` | 0.9967 | part P lane match rate | `git:docs/reports/e5/phone_bench_v1.json` key `lane_parity/culane_acc_clrnet640/all_lanes_match_rate` |
| `ph_lat_y11n_gpu` | 88.74 | A73 yolo11n 544 GPU total p50 (round 1) | `git:docs/reports/e5/phone_bench_v1.json` key `latency/bdd_lat_r1_yolo11n_gpu/total_ms/p50` |
| `ph_lat_v8s_int8` | 71.27 | A73 deployed yolov8s int8 320 total p50 | `git:docs/reports/e5/phone_bench_v1.json` key `latency/bdd_lat_r1_yolov8s_int8_320/total_ms/p50` |
| `ph_lat_clr640` | 351.44 | A73 CLRNet 640 total p50 | `git:docs/reports/e5/phone_bench_v1.json` key `latency/culane_lat_r1_clrnet640/total_ms/p50` |
| `ph_lat_clr800_fp32` | 430.69 | A73 bench CLRNet 800 fp32 total p50 ms | `git:docs/reports/e5/phone_bench_v1.json` key `latency/culane_lat_r1_clrnet800_fp32/total_ms/p50` |
| `ph_q_res_448_map` | 0.5441 | 448x800 mAP50 | `git:docs/reports/e5/phone_fps_v1.json` key `accuracy/pt_448x800_10000/mAP50` |
| `ph_q_res_320_map` | 0.4543 | 320x576 mAP50 | `git:docs/reports/e5/phone_fps_v1.json` key `accuracy/pt_320x576_10000/mAP50` |
| `ph_q_int8gpu_phone_map` | 0.5230 | int8 GPU phone mAP50 (fails parity) | `git:docs/reports/e5/phone_fps_v1.json` (doc line) |
| `ph_app_cap_fps` | 8 | app ThermalPolicy output cap when cool | `git:docs/reports/e5/phone_fps_deviations.json` (doc line) |
| `ph_app_cap_moderate_fps` | 3 | app ThermalPolicy cap at MODERATE | `git:docs/reports/e5/phone_fps_deviations.json` (doc line) |
| `ph_stream_deployed_obj_fps` | 5.06 | A73 10-min stream fps_out_mean, uncapped thermal policy: stream_deployed_uncapped_laneoff | `git:docs/reports/e5/phone_fps_v1.json` key `stream/stream_deployed_uncapped_laneoff/fps_out_mean` |
| `ph_stream_320_lane_fps` | 4.84 | A73 10-min stream fps_out_mean, uncapped thermal policy: stream_320x576_fp16_gpu_uncapped | `git:docs/reports/e5/phone_fps_v1.json` key `stream/stream_320x576_fp16_gpu_uncapped/fps_out_mean` |
| `ph_stream_deployed_lane_fps` | 3.19 | A73 10-min stream fps_out_mean, uncapped thermal policy: stream_deployed_uncapped | `git:docs/reports/e5/phone_fps_v1.json` key `stream/stream_deployed_uncapped/fps_out_mean` |
| `ph_lane_ms_stream_p50` | 484.92 | CLRNet ms per lane frame in the app stream (median of 6 uncapped lane-on runs' p50) | `local_d4:phone_e5/stream_summary_v1.json` key `lane_ms_p50_median_over_runs` |
| `ph_lane_ms_stream_min` | 478.84 | lowest per-run p50 | `local_d4:phone_e5/stream_summary_v1.json` key `lane_ms_p50_min` |
| `ph_lane_ms_stream_max` | 488.13 | highest per-run p50 | `local_d4:phone_e5/stream_summary_v1.json` key `lane_ms_p50_max` |
| `fcw_rule_warns` | 51 | FCW rule warns on 51/51 collision episodes | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_test_result_v1.json` key `pre_registered_rule/warned` |
| `fcw_closed_loop_avoided` | 18 | closed-loop rear-end avoided (<=50 km/h) | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` key `test_highway_b1.0/summary/REAR_le50/avoided` |
| `fcw_closed_loop_n` | 22 | closed-loop rear-end episodes <= 50 km/h | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` key `test_highway_b1.0/summary/REAR_le50/n` |
| `fcw_closed_loop_rate` | 0.8182 | avoid rate | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` key `test_highway_b1.0/summary/REAR_le50/avoid_rate` |
| `fcw_closed_loop_lo` | 0.6148 | CI low | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` key `test_highway_b1.0/summary/REAR_le50/ci95/0` |
| `fcw_closed_loop_hi` | 0.9269 | CI high | `git:docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` key `test_highway_b1.0/summary/REAR_le50/ci95/1` |
| `fcw_a73_pkg10_gated` | 14.31 | pkg10 after 34.2 px gate | `local_d4:w4/fcw_r1_gate_v1.json` key `fcwr1base/per_10min_after_gate` |
| `fcw_a73_r1_gated` | 13.79 | R1 after gate | `local_d4:w4/fcw_r1_gate_v1.json` key `fcwr1r1/per_10min_after_gate` |
| `fcw_clips_pool` | 2860 | frames of the 6 A73 FCW sessions in split pool (object_frames.jsonl) | `local_d4:w4/fcw_clip_overlap_v1.json` key `total/pool` |
| `fcw_clip_130656_foldA` | 54 | fold-A eval frames (R1 training labels) in session 20261004_130656 | `local_d4:w4/fcw_clip_overlap_v1.json` key `clips/20261004_130656/eval_foldA` |
| `fcw_clips_eval_foldB` | 186 | frames of the 6 A73 FCW sessions in split eval_foldB (object_frames.jsonl) | `local_d4:w4/fcw_clip_overlap_v1.json` key `total/eval_foldB` |
| `fcw_clips_embargo` | 465 | frames of the 6 A73 FCW sessions in split embargo (object_frames.jsonl) | `local_d4:w4/fcw_clip_overlap_v1.json` key `total/embargo` |
| `carla_v6_ttc_mae_base` | 8.14 | CARLA v6 TTC MAE s (base) | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/ttc/mae_s` |
| `carla_v6_cov_base` | 0.4517 | CARLA v6 TTC coverage (base) | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/ttc/coverage` |
| `carla_v6_ttc_mae_r1` | 8.47 | CARLA v6 TTC MAE s (r1) | `local_d4:carla_r1/ttc_fcw_v6_r1.json` key `results/ttc/mae_s` |
| `carla_v6_cov_r1` | 0.4444 | CARLA v6 TTC coverage (r1) | `local_d4:carla_r1/ttc_fcw_v6_r1.json` key `results/ttc/coverage` |
| `carla_v6_events` | 10 | CARLA v6 GT TTC<3 s events | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/warn_ttc_lt_3.0s/events` |
| `carla_v6_events_det_base` | 0 | CARLA v6 TTC<3 s events detected (base) | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_v6_events_det_r1` | 0 | CARLA v6 TTC<3 s events detected (r1) | `local_d4:carla_r1/ttc_fcw_v6_r1.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_v6_fa_frames_base` | 24 | CARLA v6 false-alarm frames (base) | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/warn_ttc_lt_3.0s/fp` |
| `carla_v6_fa_base` | 1.26 | CARLA v6 false alarm frames/min pkg10 | `local_d4:carla_r1/ttc_fcw_v6_base.json` key `results/false_alarm_frames_per_min` |
| `carla_v6_fa_frames_r1` | 12 | CARLA v6 false-alarm frames (R1) | `local_d4:carla_r1/ttc_fcw_v6_r1.json` key `results/warn_ttc_lt_3.0s/fp` |
| `carla_v6_fa_r1` | 0.6316 | same R1 | `local_d4:carla_r1/ttc_fcw_v6_r1.json` key `results/false_alarm_frames_per_min` |
| `carla_safegap_events` | 24 | CARLA safegap GT TTC<3 s events | `local_d4:carla_r1/ttc_fcw_safegap_base.json` key `results/warn_ttc_lt_3.0s/events` |
| `carla_safegap_ttc_mae_base` | 9.40 | CARLA safegap TTC MAE s (base) | `local_d4:carla_r1/ttc_fcw_safegap_base.json` key `results/ttc/mae_s` |
| `carla_safegap_events_det_base` | 0 | CARLA safegap TTC<3 s events detected (base) | `local_d4:carla_r1/ttc_fcw_safegap_base.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_safegap_ttc_mae_r1` | 7.13 | CARLA safegap TTC MAE s (r1) | `local_d4:carla_r1/ttc_fcw_safegap_r1.json` key `results/ttc/mae_s` |
| `carla_safegap_events_det_r1` | 0 | CARLA safegap TTC<3 s events detected (r1) | `local_d4:carla_r1/ttc_fcw_safegap_r1.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_safegap_episodes_r1` | 31 | CARLA safegap episodes (r1) | `local_d4:carla_r1/ttc_fcw_safegap_r1.json` key `episodes` |
| `carla_safegap_episodes_base` | 32 | CARLA safegap episodes (base) | `local_d4:carla_r1/ttc_fcw_safegap_base.json` key `episodes` |
| `carla_fcw2_events` | 55 | CARLA fcw2 GT TTC<3 s events | `local_d4:carla_r1/ttc_fcw_fcw2_base.json` key `results/warn_ttc_lt_3.0s/events` |
| `carla_fcw2_events_det_base` | 45 | CARLA fcw2 TTC<3 s events detected (base) | `local_d4:carla_r1/ttc_fcw_fcw2_base.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_fcw2_events_det_r1` | 50 | CARLA fcw2 TTC<3 s events detected (r1) | `local_d4:carla_r1/ttc_fcw_fcw2_r1.json` key `results/warn_ttc_lt_3.0s/events_detected` |
| `carla_fcw2_frame_recall_base` | 0.2089 | CARLA fcw2 frame recall TTC<3 s (base) | `local_d4:carla_r1/ttc_fcw_fcw2_base.json` key `results/warn_ttc_lt_3.0s/recall` |
| `carla_fcw2_lead_base` | -1.90 | CARLA fcw2 median warning lead time s, negative = after GT TTC<3 s (base) | `local_d4:carla_r1/ttc_fcw_fcw2_base.json` key `results/warn_ttc_lt_3.0s/lead_time_s_median` |
| `carla_fcw2_frame_recall_r1` | 0.2346 | CARLA fcw2 frame recall TTC<3 s (r1) | `local_d4:carla_r1/ttc_fcw_fcw2_r1.json` key `results/warn_ttc_lt_3.0s/recall` |
