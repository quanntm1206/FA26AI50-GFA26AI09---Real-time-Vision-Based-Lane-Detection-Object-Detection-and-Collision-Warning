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
| Which detector family? | YOLOv8s: BDD val mAP50-95 {N:t2_v8s_map5095:.4f} vs YOLO11s {N:t2_y11s_map5095:.4f} and YOLOv10s {N:t2_v10s_map5095:.4f} (640, seed 17); over 3 seeds {N:t2_v8s_map5095_3seed_mean:.4f} ± {N:t2_v8s_map5095_3seed_std:.4f}. Margin is small. | moderate |
| Which tracker? | BoT-SORT at 960: KITTI report-split IDF1 {N:trk_rep_botsort_idf1:.4f} vs ByteTrack 640 {N:trk_rep_bytetrack_idf1:.4f}; TRK-01 PASS | moderate |
| Is the detector real-time on the target PC? | TensorRT FP16 at 960: p95 {N:rt01_trt_p95_960:.2f} ms on RTX 4060 (gate 12 ms). Full parallel pipeline: {N:int01_laptop_fps:.1f} fps on RTX 4060 and {N:int01_pc_fps:.1f} fps on RTX 5060 Ti — INT-01 gate ({N:int01_gate_fps:.1f} fps) **not met** on either | strong / negative |
| Does fine-tuning on VN dashcam data help? | Old truth, D1 seed 17 only: D4 (10 classes) fold A {N:d4_minus_d1_foldA:+.3f} [{N:d4_minus_d1_foldA_lo:+.3f}, {N:d4_minus_d1_foldA_hi:+.3f}] → not accepted. Post-hoc rescore on GT4 (AP7, D1 3 seeds): D4 {N:d4_10c_minus_d1_gt4_A:+.3f} / {N:d4_10c_minus_d1_gt4_B:+.3f}, D4-7c {N:d47c_minus_d1_gt4_A:+.3f} / {N:d47c_minus_d1_gt4_B:+.3f} (CI includes 0 on fold A). **R1** (D4-7c recipe at 1280): {N:w2_r1_minus_d1_A:+.3f} / {N:w2_r1_minus_d1_B:+.3f} AP7 vs D1, CI above 0 on both folds → accepted (provisional, agent-verdict truth). Most of the gain is the A73 fine-tune, not 1280: R1 − D4-7c fold A {N:w2_r1_minus_d47c_A:+.3f} [{N:w2_r1_minus_d47c_A_lo:+.3f}, {N:w2_r1_minus_d47c_A_hi:+.3f}], fold B {N:w2_r1_minus_d47c_B:+.3f} [{N:w2_r1_minus_d47c_B_lo:+.3f}, {N:w2_r1_minus_d47c_B_hi:+.3f}] | moderate |
| Drop pedestrian + bicycle (R5)? | No: AP5 {N:r5_ap5_diff_A:+.4f} / {N:r5_ap5_diff_B:+.4f}, motorcycle and rider lose AP | negative |
| Can a nano model keep the quality gate on the phone? | Yes: yolo11n TFLite fp16 at 544x960 {N:e5_db_tflite:.4f} / {N:e5_dc_tflite:.4f} (2 seeds) ≥ G1 {N:e5_g1:.4f} | strong |
| Does VN data help the nano model? | D-d vs D-b on held-out A73 fold B: {N:e5_dd_minus_db:+.3f} AP7; D-d matches BDD-only YOLOv8s D1 ({N:e5_dd_minus_d1:+.4f}, CI includes 0) but stays below R1 | weak (1 seed) |
| Does it run on the phone, matching the PC? | Parity gates pass ({N:ph_p_box_match:pct} of boxes matched); chosen config 544x960 fp16 GPU: {N:ph_q_cand_ms:.1f} ms per image, {N:ph_q_cand_stream_fps:.1f} FPS object-only over one 10-min clip with the app's thermal caps lifted; {N:ph_stream_544_lane_fps:.1f} FPS with lane on | moderate |
| Does a better detector reduce false FCW onsets? | A73: {N:fcw_a73_pkg10_per10:.1f} → {N:fcw_a73_r1_per10:.1f} onsets per 10 min (R1), on clips that are in-domain for R1 (not held out); CARLA fcw_v2 event recall {N:carla_fcw2_recall_base:.2f} → {N:carla_fcw2_recall_r1:.2f} but warnings are late (median lead {N:carla_fcw2_lead_r1:+.1f} s), and CARLA v6 TTC MAE / coverage are slightly worse with R1. FCW stays off by default (false alarms) | weak |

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
- **VN dashcam evaluation pack (597 frames)**: {N:a73_eval_a73_frames} frames from the Samsung A73 and {N:a73_eval_dash_frames}
  frames from a second Vietnamese dashcam (a sampled frame identifies a Polaroid B305), all from **one drive on 2026-10-04,
  Sài Gòn ⇄ Vũng Tàu** (`DATA_LOCATIONS.md`: front dashcam `E:\A73_raw\drive_20261004\dashcam_F`, night scenes, clock offset).
  {N:a73_eval_night_frames} of the 597 frames are dark dashcam frames; their camera clock is wrong (a sampled one is stamped
  2022-10-02), so the dashcam dates are not usable. Frames were reviewed by people (and later agents, below) and split **by
  session** ({N:a73_session_groups} session groups) into fold A (298 = {N:a73_foldA_a73} A73 + {N:a73_foldA_dash} dashcam) and
  fold B (299 = {N:a73_foldB_a73} + {N:a73_foldB_dash}); a model trained with fold A labels is tested on fold B and vice versa.
  **Limitation:** same day, single route, two cameras — the folds are not independent drives, cities or seasons.
- **Silver pool** (training only): 6,064 frames of the same drive labelled by teacher models; frames within
  {N:a73_silver_guard_s} s of an eval or embargo frame are dropped. Near-duplicate check (64-bit dHash): {N:a73_dhash_le4} eval
  frames have a silver frame within 4 bits; {N:a73_dhash_inspected} pairs inspected by eye were all different scenes, so the
  leakage argument rests on the split design, not on the hash (no embedding check).
- **Embargo**: {N:a73_embargo_frames} frames kept for a final test. They were never labelled, scored or used for any selection.
  Caveat: the FCW replays (§9, §12) run whole 10-minute clips, which pass through the time windows of embargo frames as
  runtime input (§12).
- CARLA captures (v6, safegap v2, fcw v2, crash/FA sets) for range/TTC/FCW; CompCars + MIO-TCD for vehicle types.

**Ground truth on A73.** GT1 → GT3c (human review pages) → GT4 (+ agent (Claude) verdicts on {N:gt4_agent_clusters} candidate
clusters nobody had judged; GT4 added {N:gt4_added_objects} objects: {N:gt4_added_lowconf} have their best member below conf 0.25,
and {N:gt4_unreachable} have no same-label member at conf ≥ 0.25 — two definitions, both in `small_box/gt4_additions_v1.json`;
the W2 addendum quotes the second) → **GT4w2** (+409 agent verdicts on the boxes new in W2). Agent verdicts are not human labels:
results that depend on them are marked provisional until a blind human check (κ) is done (§16).

**Privacy and labelling ethics.** Before any A73/dashcam frame left this PC (second training machine), faces and licence plates
were blurred with EgoBlur Gen1 ∪ Gen2 (597 + 6,064 frames: {N:anon_faces} faces, {N:anon_plates} plates; audit of
{N:anon_audit_frames} frames + the largest crops: PASS). The audit is small (professor M13). Agent (LLM) labelling: GT4/GT4w2
verdicts, the GT5 pilot (§9) and the vehicle-type silver labels (§5) were produced by Claude from image crops; BDD100K crops
were among them, which the professor flagged as a licence question (M13, round 2). The privacy law cited in Task 2
(Nghị định 13/2023) was replaced by Luật 91/2025/QH15 and Nghị định 356/2025 from 2026-01-01 (vault note 2026-10-27).
No retention/deletion policy is written yet (§16).

**Metrics.** BDD val mAP50 / mAP50-95 (Ultralytics validator; class sets stated each time: 10 classes, or the 7 safety classes
pedestrian, rider, car, truck, bus, motorcycle, bicycle). On A73: **AP7** = pooled AP50 over the 7 classes at conf ≥ 0.25,
IoU 0.5, auto-mislocalised 0.1, remap on; differences use a paired bootstrap over sessions (2000 resamples, seed 17).
The earlier D4 scorer (`a73-fold-ap-v1`, old truth) is a different pooled AP; rows say which.
Tracking: TrackEval KITTI (IDF1, MOTA). Note that one name can hide several metrics — e.g. D1 has BDD mAP50
{N:d1_bdd_map50_10c:.4f} on 10 classes but {N:d1_bdd_map50_7c:.4f} on 7 classes; each table below states which.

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
| YOLOv8s | {N:t2_v8s_map5095:.4f} |
| YOLOv10s | {N:t2_v10s_map5095:.4f} |
| YOLO11s | {N:t2_y11s_map5095:.4f} |
| YOLOv10n (baseline 1) | {N:t2_v10n_map5095:.4f} |

- YOLOv8s was chosen. Its lead is small: {N:t2_v8s_minus_v10s:+.4f} over YOLOv10s (CI95 [{N:t2_v8s_minus_v10s_lo:+.4f},
  {N:t2_v8s_minus_v10s_hi:+.4f}]) and {N:t2_v8s_minus_y11s:+.4f} over YOLO11s (paired image bootstrap,
  `ch5_assets/p1_detector/bootstrap_v1.json`). Caveats (professor N12): only {N:t2_boot_n} resamples, two comparisons without
  correction, one training seed per model, and the bootstrap runs on the same val split that picked each `best.pt`. Three seeds
  of YOLOv8s give {N:t2_v8s_map5095_3seed_mean:.4f} ± {N:t2_v8s_map5095_3seed_std:.4f}, so the ranking against v10s is within
  seed noise.
- Input size: YOLOv8s at 960 reaches {N:t2_v8s_map5095_960:.4f}; fine-tuned at 960 (`ft960`) {N:t2_v8s_ft960_map5095:.4f}.
  The runtime detector is YOLOv8s at 960.
- Instance segmentation (yolov8s-seg, for masks used by depth fusion): fine-tuned at 960, box {N:seg_ft960_box:.3f} /
  mask {N:seg_ft960_mask:.3f} on the BDD instance-seg val (8 classes, smaller pack); the best epoch was selected on this same
  val split, so these values are slightly optimistic. Not used as the tracking detector.

![Task 2 detectors](figures/fig_task2_detectors.png)

Figures: ![detector mAP](../task2/Task2_Report_charts/figures/o_det_map.png)
![detector versions](../task2/Task2_Report_charts/figures/q_det_versions.png)

## 3. Tracking

Protocol `protocol/tracking_protocol_v2.json`: tracker and detector size selected on KITTI 0000–0010, reported on 0011–0020.

| Configuration | Selection IDF1 | Report IDF1 | Report MOTA |
|---|---|---|---|
| YOLOv8s + BoT-SORT, 960 (chosen) | {N:trk_sel_botsort_idf1:.4f} | {N:trk_rep_botsort_idf1:.4f} | {N:trk_rep_botsort_mota:.4f} |
| same, FP16 (as deployed) | — | {N:trk_rep_fp16_idf1:.4f} | {N:trk_rep_fp16_mota:.4f} |
| YOLOv8s + ByteTrack, 640 (baseline) | {N:trk_sel_bytetrack_idf1:.4f} | {N:trk_rep_bytetrack_idf1:.4f} | — |
| YOLOv8s-seg + ByteTrack, 640 | {N:trk_sel_seg_idf1:.4f} | — | — |

- TRK-01 gate: PASS. The fine-tuned 960 detector tied with the COCO-init one inside the tracker and was not adopted.
- Camera-motion compensation (GMC) downscaling to save CPU: held-out IDF1 {N:trk_gmc_heldout_idf1:.3f} → {N:trk_gmc_w240_idf1:.3f}
  — rejected, protocol GMC kept (negative).
- Cost: BoT-SORT {N:trk_cost_botsort_ms:.1f} ms vs ByteTrack {N:trk_cost_bytetrack_ms:.1f} ms per frame (RTX 4060 laptop CPU side);
  this is part of why the integrated pipeline misses 30 fps (§4).

![trackers](../task2/Task2_Report_charts/figures/r_trackers.png)

## 4. Latency and integration

| Measure | Value | Gate |
|---|---|---|
| RT-01 detector @960, TensorRT FP16, RTX 4060 laptop: p50 / p95 | {N:rt01_trt_p50_960:.2f} / {N:rt01_trt_p95_960:.2f} ms | p95 ≤ 12 ms: PASS |
| same, PyTorch p95 | {N:rt01_pt_p95_960:.2f} ms | FAIL |
| D4.1 engine @960, TensorRT FP16, p95 (GPU not recorded in `trt_report.json`; the vault note says RTX 5060 Ti) | {N:lat_d41_trt_p95:.2f} ms | — |
| R1 engine @1280, total detector step p95, RTX 5060 Ti (W2 guard) | {N:lat_r1_total_p95:.2f} ms | ≤ {N:w2_total_limit:.2f} ms: PASS (total reading only, §8) |
| INT-01 parallel pipeline (lane + object + depth), RTX 4060 laptop | {N:int01_laptop_fps:.1f} fps | ≥ {N:int01_gate_fps:.1f} fps: **FAIL** |
| INT-01, RTX 5060 Ti PC (mean of 3 TensorRT runs) | {N:int01_pc_fps:.1f} fps | ≥ {N:int01_gate_fps:.1f} fps: **FAIL** (just below) |

- RT-01 was first measured at 640 while the runtime used 960 (professor item M4); it was re-measured at 960 (above).
- The laptop pipeline is CPU-bound: tracker (BoT-SORT with GMC), colour conversion and process scheduling dominate; worker
  processes and an RGB→BGR fix raised throughput but not to 30 fps (vault notes 2026-10-16 INT-01).

![latency vs size](../task2/Task2_Report_charts/figures/s_latency_size.png)

## 5. Vehicle-type classification

Goal: pick a physical size prior (length/width/height) per car/truck crop for monocular range (VTC-01).

- **v1** (one classifier, CompCars + MIO-TCD) failed on dashcam crops: {N:vt_v1_car_as_truck:.0f} % of BDD car boxes were predicted
  as a truck type — truck classes came only from surveillance images, so the model learned "dark/blurry = truck" (domain shortcut).
- **v2**: two yolo11s-cls heads selected by the detector class — car (4 size groups: low, tall, minibus_van, pickup; CompCars) and
  truck (MIO-TCD), 50 % of training crops degraded like dashcam images. Unseen-model val top-1: car {N:vt_car_top1:.4f}
  (result JSON; the superseded table in `VEHICLE_TYPE.md` says {N:vt_car_top1_doc:.3f}), truck {N:vt_truck_top1:.4f}. The truck
  top-1 is dominated by pickup ({N:vt_truck_val_pickup_n} of {N:vt_truck_val_n} val crops); mean class accuracy is
  {N:vt_truck_mean_class_acc:.3f}.
- BDD silver (agent-labelled) accuracy: car {N:vt_v2_car_silver:.3f}; truck {N:vt_v2_truck_silver_unmerged:.3f} as trained and
  {N:vt_v2_truck_silver_merged:.3f} only after merging box truck and tractor into `heavy_truck`. The merge and the thresholds
  were chosen on the same silver set (truck n = {N:vt_truck_silver_n}), so the merged number is optimistic. A human check of
  50 stratified silver labels agreed on {N:vt_silver_human_agree}/50 (labels shown to the reviewer, so biased toward agreement).
  Used only above 48 px and a confidence threshold (`protocol/vehicle_type_inference_v1.json`).
- The truck sub-type head is weak in use: in E1 (CARLA) it was right on {N:e1_subtype_acc_frame:.2f} of frames (§6).
- Phone: with the type head, CARLA v6 range AbsRel {N:vt_phone_g1_absrel:.4f} vs class prior {N:vt_phone_g1_class_prior:.4f}
  (gate G1 PASS); on-device parity of the type head (G4) not measured.
- An external dataset (VTID2, Data in Brief 2024: 4,356 crops from a single Thai gate CCTV) was reviewed on 2026-11-03 and **not**
  added: overhead daytime CCTV only, no truck/bus/van, leakage-prone 10-fold split (`deep_research` report, local).

## 6. Range from boxes and size priors

| Check | Result |
|---|---|
| KITTI Tracking, clean test sequences 0000–0012 (pkg10 runtime), object range AbsRel p50 vs LiDAR | fused {N:rng_kitti_absrel_p50:.3f} (≤ 0.12: GO); size cue alone {N:rng_kitti_size_p50:.3f} |
| Range fusion ablation, KITTI Tracking report split, mean AbsRel | runtime fused (size + ground) {N:rng_runtime_fused_absrel:.3f} vs size only {N:rng_size_only_absrel:.3f} — fusion did not beat size only (negative for fusion) |
| CARLA P1 v5 TOO_CLOSE F1 (one-shot test) | {N:p1_v5_too_close_f1:.3f} (GO) |
| E1: trailer/container range bias, merged truck prior vs split | {N:e1_trailer_bias_merged:+.2f} vs {N:e1_trailer_bias_split:+.2f} — split prior **not** adopted (sub-type head right on {N:e1_subtype_acc_frame:.2f} of frames) |
| E2: A73 fold B car recall for boxes < 25 px, D1 vs D4.1 (conf ≥ 0.25) | {N:e2_car_recall_lt25_d1:.2f} vs {N:e2_car_recall_lt25_d41:.2f}; D4.1 at conf 0.10: {N:e2_d41_recall_conf010:.2f} |

E2 caveats: one fold (B) only; the truth pool was built from D1 boxes, which inflates D1's recall; D4.1's small cars exist at
lower confidence ({N:e2_d41_recall_conf010:.2f} at conf 0.10); and on KITTI Tracking D4.1 matched D1 in every 10 m bin up to
80 m (no general far-range loss). The distances assume fy = {N:e2_fy_px} px on the A73, a 1.5 m tall car, a stationary lead,
dry road, 0.5 s system + 1.5 s driver reaction and 6 m/s² braking: then a 25 px box is about {N:e2_dist_25px_m} m away and the
detection distance needed at 80 km/h is about {N:e2_stop_80_m} m. So the D4.1 loss of small boxes *may* cost warning time at
highway speed; it is not shown to.

![range recall](../review2/charts/range_recall_kitti.png)

## 7. Fine-tuning on Vietnamese dashcam data (Review 2)

**D1** = YOLOv8s fine-tuned at 960 on BDD100K RFS (seeds 17/29/43): BDD mAP50 {N:d1_bdd_map50_10c:.4f} (10 classes),
{N:d1_bdd_map50_7c:.4f} / mAP50-95 {N:d1_bdd_map5095_7c:.4f} (7 classes). D1 is the reference for every A73 comparison.

**D3 / D3b (before Review 2)**: fine-tuned on silver A73 labels only (automatic). They collapsed classes: pedestrian predictions
fell {N:d3_ped_pred_before} → {N:d3_ped_pred_after} and bicycle was never predicted (professor M5); objects missed by the silver
teacher were learnt as background. This led to human eval labels, ignore masks and the 2-fold rule below (negative).

| Variant | Change | Truth set / metric | Result vs D1 | Verdict |
|---|---|---|---|---|
| D4 | + human and silver A73 labels, ignore mask, 10 classes | old truth (GT at D4 time), D4 scorer pooled AP, D1 seed 17 only | fold A {N:d4_minus_d1_foldA:+.3f} [{N:d4_minus_d1_foldA_lo:+.3f}, {N:d4_minus_d1_foldA_hi:+.3f}], fold B {N:d4_minus_d1_foldB:+.3f} [{N:d4_minus_d1_foldB_lo:+.3f}, {N:d4_minus_d1_foldB_hi:+.3f}] | not accepted (rule needs both folds) |
| D4 (rescore) | same 3 D4 runs per fold | GT4, AP7, D1 3 seeds (post-hoc) | fold A {N:d4_10c_minus_d1_gt4_A:+.3f} [{N:d4_10c_minus_d1_gt4_A_lo:+.3f}, {N:d4_10c_minus_d1_gt4_A_hi:+.3f}], fold B {N:d4_10c_minus_d1_gt4_B:+.3f} [{N:d4_10c_minus_d1_gt4_B_lo:+.3f}, {N:d4_10c_minus_d1_gt4_B_hi:+.3f}] | post-hoc, not a decision |
| D4.1 | bicycle silver rule fixed (T16/T16b/T17) | old truth | equal to D4 within CI | negative |
| D4.2 | car conf 0.15 at runtime, applied to D4 and D1 | old truth + 299 reviewed low-conf boxes; D4.2 vs D1.2 (D1 with the same car conf 0.15) | fold A {N:d42_minus_d12_foldA:+.3f} [{N:d42_minus_d12_foldA_lo:+.3f}, {N:d42_minus_d12_foldA_hi:+.3f}] | rejected |
| D4-7c | 7 classes, pre-registered | GT4, AP7, 3 seeds per arm | fold A {N:ap7_d1_gt4_A:.4f} → {N:ap7_d47c_gt4_A:.4f} ({N:d47c_minus_d1_gt4_A:+.3f} [{N:d47c_minus_d1_gt4_A_lo:+.3f}, {N:d47c_minus_d1_gt4_A_hi:+.3f}]), fold B {N:d47c_minus_d1_gt4_B:+.3f} [{N:d47c_minus_d1_gt4_B_lo:+.3f}, {N:d47c_minus_d1_gt4_B_hi:+.3f}] | not accepted |
| BDD-only control | D1 seed 17 + 12 more epochs on BDD only, 3 seeds | GT4, AP7 | D1 − control {N:d1_minus_ctl_gt4_A:+.3f} [{N:d1_minus_ctl_gt4_A_lo:+.3f}, {N:d1_minus_ctl_gt4_A_hi:+.3f}] / {N:d1_minus_ctl_gt4_B:+.3f} [{N:d1_minus_ctl_gt4_B_lo:+.3f}, {N:d1_minus_ctl_gt4_B_hi:+.3f}]; D4-7c − control {N:d47c_minus_ctl_gt4_A:+.3f} / {N:d47c_minus_ctl_gt4_B:+.3f} | extra BDD training alone adds little |

Ablations (D4, old truth):
- **Ignore mask**: mask-on − mask-off {N:d4_mask_on_minus_off_A:+.3f} (fold A) / {N:d4_mask_on_minus_off_B:+.3f} (fold B), both CI
  above 0 — the strongest single finding.
- **Human labels only** (R9, no silver, 3 seeds): equal to D4 on fold B ({N:r9_human_only_minus_d4_B:+.4f}, CI includes 0) — the
  silver labels add nothing measurable.
- **Pedestrian→rider remap**: the silver rule (pedestrian ≥ 50 % inside a two-wheeler → rider, {N:silver_rider_boxes} boxes) and
  the scoring remap were set while looking at the eval data, so "remap on" results are not fully pre-registered (professor-check
  2026-10-27, open).
- **Seed variance** (correction 2026-10-26): the three D1 seeds alone range {N:d1_seed_a73_lo:.3f}–{N:d1_seed_a73_hi:.3f} AP on
  fold A (std {N:d1_seed_a73_std:.3f}), so single-seed D4 claims were withdrawn and every later comparison uses 3 seeds and
  paired bootstrap.
- After GT4 (more complete truth) the D4-7c gains grew, which motivated W2.

![A73 versions](../review2/charts/a73_versions_ci_7c.png)
![D4 training curves](../review2/charts/training_curves.png)

## 8. W2 / R5: larger input and fewer classes

Pre-registered in `docs/reports/review2/w2_w3_preregistration.md`; decision `D:\FA26AI71_d4\w2_decision.json`. Rule: AP7
(candidate − D1) CI95 > 0 on both test folds, BDD7 mAP50-95 ≥ 0.3747 on every run, KITTI no-harm, latency guard.

| Fold | D1 AP7 | R1 AP7 | R1 − D1 (CI95) | R1 − D4-7c (CI95) |
|---|---|---|---|---|
| A | {N:w2_ap7_d1_A:.4f} | {N:w2_ap7_r1_A:.4f} | {N:w2_r1_minus_d1_A:+.4f} [{N:w2_r1_minus_d1_A_lo:+.4f}, {N:w2_r1_minus_d1_A_hi:+.4f}] | {N:w2_r1_minus_d47c_A:+.4f} [{N:w2_r1_minus_d47c_A_lo:+.4f}, {N:w2_r1_minus_d47c_A_hi:+.4f}] |
| B | {N:w2_ap7_d1_B:.4f} | {N:w2_ap7_r1_B:.4f} | {N:w2_r1_minus_d1_B:+.4f} [{N:w2_r1_minus_d1_B_lo:+.4f}, {N:w2_r1_minus_d1_B_hi:+.4f}] | {N:w2_r1_minus_d47c_B:+.4f} [{N:w2_r1_minus_d47c_B_lo:+.4f}, {N:w2_r1_minus_d47c_B_hi:+.4f}] |

- **R1** (D4-7c recipe, imgsz 1280) is accepted: BDD7 min {N:w2_r1_bdd7_min:.4f}, KITTI TTC MAE change {N:w2_r1_kitti_ttc_mae_A:+.3f} s
  (fold A, better), latency {N:lat_r1_total_p95:.2f} ms. R3 (same at 960) fails fold A; R2 (P2 head) was not scheduled.
- **Most of the gain is the A73 fine-tune, not the larger input**: R1 − D4-7c is small, and its CI includes 0 on fold B.
- **Latency guard reworded after measurement**: the guard was rewritten on 2026-10-30, after the D1 engine latencies were known
  (before any W2 A73 score), from an unspecified "engine p95" to the total detector step. On the inference-only reading R1
  fails ({N:w2_r1_inf_p95:.2f} ms > {N:w2_inf_limit:.2f} ms); on the total reading it passes ({N:lat_r1_total_p95:.2f} ≤
  {N:w2_total_limit:.2f} ms). Both are on the RTX 5060 Ti, not the RTX 4060 target.
- **Same-parent confound**: every R1 run (both folds, seeds 17/29/43) starts from D1 seed 17, while the D1 arm averages D1 seeds
  17/29/43. Part of the R1 − D1 difference can be seed choice; the BDD-only control (§7) shows how much extra training from the
  same parent gives.
- **Provisional**: the GT4w2 truth includes 409 agent verdicts; the blind human check is pending (§16).
- Sensitivity (does not change the decision): at min-conf 0.15 the gain shrinks to {N:w2_r1_minconf015_A:+.3f} /
  {N:w2_r1_minconf015_B:+.3f} with CI including 0 — most of the gain is boxes between conf 0.15 and 0.25.
- **R5** (drop pedestrian + bicycle, AP5 vs D4-7c): {N:r5_ap5_diff_A:+.4f} (A), {N:r5_ap5_diff_B:+.4f} (B); motorcycle AP drops by
  {N:r5_moto_drop_A:.3f} on fold A and rider AP by {N:r5_rider_drop_B:.3f} on fold B (rule allows at most 0.010) → **NO-WIN**.
  R5 would also stop boxing most pedestrians.
- W3 (per-class thresholds) would cut most pedestrian true positives and all bicycles; not proposed.
- Runtime package: `D:\FA26AI71_d4\pipeline_material\object_r1\` (R1 `best.pt` of run `w2_r1_foldA_s17`, ONNX 1280, result JSON).

## 9. Small objects, agent labels (GT5) and the D5 plan

- **Small-box study** (`small_box_preregistration.md`, exploratory): dropping small boxes in the detector is the wrong layer;
  a range gate on warnings (D = 56 m) reduced false FCW onsets on the study's test A73 clips {N:sb_range_test_false_before:.2f} →
  {N:sb_range_test_false_after:.2f} per 10 min (dev FAR reduction {N:sb_range_dev_far:pct}) without losing CARLA collision
  warnings, but CARLA did not prove safety above 60 km/h. Proposal to the pipeline only; runtime unchanged.
- **GT5** (agent labelling of the 597 frames, blind to model boxes): pilot recall {N:gt5_pilot1_recall:.3f}, pilot 2 (new ignore
  rule) {N:gt5_pilot2_recall:.3f} < 0.85 gate → closed (negative); human labelling in CVAT with model pre-labels instead.
- **D5** (pre-registered `d5_preregistration.md`): retrain on `human_pack_v2` (independent human labels), 2 folds × 3 seeds,
  AP7 rule vs D1 and a BDD-only control. Not started; waits for the human labels. The pre-registration states the same-day,
  single-city limitation in advance.

## 10. E5: nano models for the phone

Brief: nano detector + CLRNet-R18 640x256 for a tablet/phone, TFLite fp16, gate G1 = TFLite BDD val mAP50 (7 classes) ≥
{N:e5_g1:.4f}. Recipe from D1 `args.yaml` (30 epochs, lr0 0.002, 960), locked before training. Report:
[`docs/reports/e5/E5_report.md`](../e5/E5_report.md).

| Run | Model | Data | TFLite mAP50 (544x960) | G1 |
|---|---|---|---|---|
| D-a | yolo26n, seed 17 | BDD RFS | {N:e5_da_tflite:.4f} | PASS |
| D-b | yolo11n, seed 17 | BDD RFS | {N:e5_db_tflite:.4f} (.pt {N:e5_db_pt:.4f}) | PASS |
| D-c | yolo11n, seed 29 | BDD RFS | {N:e5_dc_tflite:.4f} | PASS |
| D-d | yolo11n, seed 17 | BDD RFS + A73 fold A ×10 | {N:e5_dd_tflite:.4f} | PASS |

- On all 10 classes D-b reaches {N:nano10_db:.3f} mAP50.
- G2 (A73 fold B class accuracy ≥ {N:e5_g2_threshold:.3f}, "measured elsewhere" in `plan_locked.json`): no result file found —
  not measured. G3 (report only): every nano run's pedestrian AP50 is {N:e5_g3_ped_gap_lo:.2f}–{N:e5_g3_ped_gap_hi:.2f} below D1.
- **A73 held-out fold B** (299 frames never seen by D-d; truth GT4w2, provisional): AP7 D-d {N:e5_dd_foldB_ap7:.4f} vs D-b
  {N:e5_db_foldB_ap7:.4f} ({N:e5_dd_minus_db:+.3f}, CI above 0). D-d matches the BDD-only YOLOv8s D1 (D-d − D1 3 seeds
  {N:e5_dd_minus_d1:+.4f} [{N:e5_dd_minus_d1_lo:+.4f}, {N:e5_dd_minus_d1_hi:+.4f}]) but stays below R1 on the same fold
  ({N:w2_ap7_r1_B:.3f} vs {N:e5_dd_foldB_ap7:.3f}). One seed per nano arm: weak.
![A73 fold B](figures/fig_a73_foldB_ap7.png)

- Lane model of the same batch: CLRNet-R18 640x256 CULane VAL F1 {N:e5_lane_f1:.4f} (G4 ≥ 0.779).

## 11. Phone deployment on the Samsung A73

**Earlier phone builds (validation v1/v2, 2026-10-14).** YOLOv8s int8 at 320 in the app: mAP50 {N:v1_phone_int8_map50:.4f}
(gate PASS vs fp32 − 0.03), but on-device box identity parity {N:v1_phone_int8_parity:.3f} < 0.95 — int8 Conv numerics, not a
pipeline bug (incident: quantising the detection head broke boxes; Conv-only QDQ fixed it).

**Part P — E5 models on the A73** (`phone_bench_protocol_v1.json`): LiteRT 1.4.2 Interpreter for TFLite, onnxruntime-android
for CLRNet; 300 BDD val / 300 CULane val images; PC replica of the exact app code. Parity: mAP difference
{N:ph_p_parity_gpu_mapdiff:.4f}, boxes matched {N:ph_p_box_match:pct}, lanes matched {N:ph_p_lane_match:pct} — all gates pass.
Latency (total p50): yolo11n 544x960 GPU {N:ph_lat_y11n_gpu:.1f} ms; deployed yolov8s int8 320 {N:ph_lat_v8s_int8:.1f} ms;
CLRNet 640 {N:ph_lat_clr640:.1f} ms, CLRNet 800 fp32 {N:ph_lat_clr800_fp32:.1f} ms.

**Part Q — fastest configuration that keeps G1** (`phone_fps_protocol_v1.json`): 4 input sizes × fp16/int8 × GPU/CPU from the same
D-b weights, accuracy on BDD val, parity, 10-minute streams of one own A73 clip (session 20261004_130656) through the full app.

![Pareto](../e5/phone_fps_v1_pareto.png)

- Smaller inputs are much faster but fail G1: 448x800 mAP50 {N:ph_q_res_448_map:.3f}, 320x576 {N:ph_q_res_320_map:.3f}.
- int8 on the GPU delegate is faster but fails parity (phone mAP50 {N:ph_q_int8gpu_phone_map:.3f}) → excluded.
- **Stream conditions** (`phone_fps_deviations.json`): all streams used below ran with `thermal_policy = uncapped`. The app's own
  policy caps output at {N:ph_app_cap_fps} FPS when cool and {N:ph_app_cap_moderate_fps} FPS at thermal MODERATE and pauses at
  SEVERE; the first two capped streams measured that policy, not the detector, and were not used.
- **Chosen: yolo11n D-b 544x960 fp16, LiteRT GpuDelegate (precision loss allowed, sustained speed)**: {N:ph_q_cand_ms:.1f} ms
  per image; **{N:ph_q_cand_stream_fps:.1f} FPS** over a 10-minute stream with only the object path (reached thermal MODERATE,
  so the shipped policy would cap it at {N:ph_app_cap_moderate_fps} FPS). The deployed yolov8s reached
  {N:ph_stream_deployed_obj_fps:.1f} FPS and hit SEVERE. The app default is unchanged; this is a recommendation.
- With lane enabled, throughput falls to {N:ph_stream_544_lane_fps:.1f}–{N:ph_stream_320_lane_fps:.1f} FPS for the E5 variants
  and {N:ph_stream_deployed_lane_fps:.2f} FPS for the deployed yolov8s. CLRNet runs serially: about
  {N:ph_lane_ms_stream_p50:.0f} ms per lane frame in the stream (per-run p50 {N:ph_lane_ms_stream_min:.0f}–{N:ph_lane_ms_stream_max:.0f} ms,
  `D:\FA26AI71_d4\phone_e5\stream_summary_v1.json` from the runs' `metrics.csv`), slower than the bench values above (thermal
  and contention in the full app). Handed to the lane work (separate thread, faster CLRNet). The thermal policy also needs
  revisiting.
- Evidence level moderate: one clip, one phone, uncapped policy.
- Demo screenshots and screen recordings with a README: `D:\FA26AI71_d4\phone_e5\media\` (not in git: size).

## 12. Forward-collision warning as affected by detection

- The FCW rule warns on {N:fcw_rule_warns} collision-course CARLA episodes; in closed loop, rear-end collisions at ≤ 50 km/h were
  avoided in {N:fcw_closed_loop_avoided}/{N:fcw_closed_loop_n} episodes ({N:fcw_closed_loop_rate:.2f}, CI95
  {N:fcw_closed_loop_lo:.2f}–{N:fcw_closed_loop_hi:.2f}). On real A73 driving, false onsets are far too frequent (mostly tiny far
  boxes and adjacent-lane vehicles), so FCW stays **off by default**; several gates were tried and recorded as negative.
- **R1 vs runtime detector (pkg10, D1)**, same code and flags, 6 A73 clips (~59 min): onsets per 10 min
  {N:fcw_a73_pkg10_per10:.1f} → {N:fcw_a73_r1_per10:.1f}; with a 34.2 px lead-height gate {N:fcw_a73_pkg10_gated:.1f} →
  {N:fcw_a73_r1_gated:.1f}. Onsets of the new runs are not yet labelled true/false.
- **These clips are not held out for R1.** They are whole sessions of the 2026-10-04 drive (20261004_090054 … 20261004_130656).
  The packaged R1 (run `w2_r1_foldA_s17`) was trained on silver labels of {N:fcw_clips_pool} frames from these sessions and on
  {N:fcw_clip_130656_foldA} fold-A human labels of session 130656; their other {N:fcw_clips_eval_foldB} eval frames are fold B.
  D1 saw no A73 data, so the comparison favours R1 (in-domain). The full-clip replays also pass through the time windows of
  {N:fcw_clips_embargo} embargo frames; those frames were runtime input only, never labelled, scored or used for selection
  (`D:\FA26AI71_d4\w4\fcw_clip_overlap_v1.json`).
- **CARLA** (`D:\FA26AI71_d4\carla_r1\ttc_fcw_{v6,safegap,fcw2}_{base,r1}.json`, pkg10 → R1):

  | Capture | Measure | pkg10 | R1 |
  |---|---|---|---|
  | v6 | TTC MAE (s) / coverage | {N:carla_v6_ttc_mae_base:.2f} / {N:carla_v6_cov_base:.3f} | {N:carla_v6_ttc_mae_r1:.2f} / {N:carla_v6_cov_r1:.3f} (worse) |
  | v6 | TTC < 3 s events detected (of {N:carla_v6_events}) | {N:carla_v6_events_det_base} | {N:carla_v6_events_det_r1} |
  | v6 | false-alarm frames (per min) | {N:carla_v6_fa_frames_base} ({N:carla_v6_fa_base:.2f}) | {N:carla_v6_fa_frames_r1} ({N:carla_v6_fa_r1:.2f}) |
  | safegap | TTC MAE (s); events detected (of {N:carla_safegap_events}) | {N:carla_safegap_ttc_mae_base:.2f}; {N:carla_safegap_events_det_base} | {N:carla_safegap_ttc_mae_r1:.2f}; {N:carla_safegap_events_det_r1} ({N:carla_safegap_episodes_r1} of {N:carla_safegap_episodes_base} episodes) |
  | fcw_v2 | events detected (of {N:carla_fcw2_events}) / event recall | {N:carla_fcw2_events_det_base} / {N:carla_fcw2_recall_base:.2f} | {N:carla_fcw2_events_det_r1} / {N:carla_fcw2_recall_r1:.2f} |
  | fcw_v2 | frame recall TTC < 3 s / median lead time (s) | {N:carla_fcw2_frame_recall_base:.2f} / {N:carla_fcw2_lead_base:+.1f} | {N:carla_fcw2_frame_recall_r1:.2f} / {N:carla_fcw2_lead_r1:+.1f} |

  A negative lead time means the warning starts after the true TTC drops below 3 s (late). v6 and safegap have too few positive
  events to show any effect (no event detected by either detector; professor round-2 item N1: v6 is underpowered). The fewer
  v6 false-alarm frames and the extra fcw_v2 events are the only CARLA gains. **Evidence: weak.**

![FCW onsets](figures/fig_fcw_a73_onsets.png)

## 13. Negative results

| Item | What failed | Where |
|---|---|---|
| D3 / D3b silver-only fine-tune | class collapse (pedestrian {N:d3_ped_pred_before} → {N:d3_ped_pred_after} predictions) | §7 |
| D4 / D4.1 / D4.2 / D4-7c | fine-tunes not accepted by the 2-fold rule | §7 |
| Silver labels | no gain over human labels only | §7 |
| R3, R5, W3 | not accepted / not proposed | §8 |
| GT5 agent labels | recall < 0.85 twice | §9 |
| GMC downscaling | IDF1 drop | §3 |
| Range fusion | did not beat size-only | §6 |
| E1 split truck prior | sub-type head too weak per frame | §6 |
| Vehicle type v1 | domain shortcut | §5 |
| int8 on GPU delegate (phone) | parity fail | §11 |
| INT-01 | {N:int01_laptop_fps:.1f} fps on RTX 4060, {N:int01_pc_fps:.1f} fps on RTX 5060 Ti (gate {N:int01_gate_fps:.1f}) | §4 |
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
| C4 | "real-time 10 fps" | corrected to measured {N:int01_laptop_fps:.1f} fps, INT-01 FAIL (§4) |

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
