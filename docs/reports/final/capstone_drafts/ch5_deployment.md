# Chapter 5. Implementation and Deployment

This chapter covers the AI side of deployment: how the models were made small and fast enough for one mid-range phone, what was measured on the
device, how close the phone is to the PC reference, and how the two alert tiers were built. Software-engineering topics (screens, packaging,
CI/CD, monitoring) are handled elsewhere in the thesis and are marked in the text. Every number carries its source. A number that depends on
a pending run is a placeholder, not an estimate.

## 5.1 Deployment target and build

The target is one device, the Samsung Galaxy A73 (SM-A736B, Snapdragon 778G SM7325: Adreno 642L GPU, Hexagon 770 HTP v68), as written in the
protocol goal [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#goal]. All phone numbers in this chapter come from that device, on battery, unless a row says otherwise. The PC
reference runs on an RTX 5060 Ti under WSL2 [src: E:/wt_app_test/scripts/ext75/bench_runtime.py#L1-L8] [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L8].

The app has several build flavours. Two matter here.

- The **adastest** flavour is the measurement build. It uses `onnxruntime-android-qnn` 1.29.0 (QNN runtime 2.42.0), because the lane student runs
  on the HTP through the QNN execution provider [22], with CPU fallback switched off
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.runtime] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.app_change]. The earlier frame-rate rounds F0-F10 kept a campaign
  APK with ONNX Runtime 1.20.0, which only changes the ORT CPU models (the vehicle-type classifiers), not the detector or the HTP lane
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.comparability].
- The **proto** flavour is the interactive prototype. It has ONNX Runtime on the CPU only, so its lane model falls back to the CPU. The demo of
  Section 5.6 was therefore recorded in the adastest build [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_a.build].

The interactive default is one Kotlin object, `AppDefaults`, so that "the app opened without extras" is the measured configuration (Chapter 3,
Table 3.1) [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:48-58]. The detector variant is `544x960_fp16_dd` with rollback `544x960_fp16`
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:16-17], and the lane model is `ufldv2s800_a13d2_htp` with rollback `ufldv2s800_htp`
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-11].

{{SE_SECTION: app UI screens and workflow}}

## 5.2 Model optimisation

### 5.2.1 Why the detector is on the GPU and the lane on the HTP

Before the HTP decision of amendment 1c, a runtime spike timed both models on the A73 with LiteRT 2.3.2 (`CompiledModel`). The spike timed the
`run()` call only, with the input written once and the output not read back. The protocol itself records that the verdict was "not decided" for
this reason, so the numbers below are a comparison between settings inside one spike, not latency figures for the app.

**Table 5.1. Runtime spike on the A73: p50 per call, in ms (LiteRT 2.3.2, input 544×960 for the detector).**

| Setting | Detector YOLO11n | Lane student |
|---|---|---|
| GPU, fp16 | 28.5 | 33.0 |
| GPU, default | 28.7 | n/a |
| GPU, fp16 with fp32 accumulation | 42.5 | 66.1 |
| GPU, fp32 | 60.5 | 43.4 |
| `npu` setting | 309.0 | 533.2 |
| Earlier LiteRT 1.4.2 bench, GPU (copies included) | 54.3 (tuned GPU) | 80.7 (fp16) |

Source: [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.detector_yolo11n_544x960_p50_ms] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.student_p50_ms]
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.baseline_litert_1_4_2_bench_infer_p50_ms] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.verdict].

Two readings are safe. fp16 on the GPU is the fast setting for both models, and the `npu` setting was far slower than the GPU for both. The lane
model was then moved to the HTP through a different path, ONNX Runtime with the QNN provider (Section 5.2.3), so that the GPU stays free for the
detector [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.variants.F11].

### 5.2.2 Detector: D-d in TFLite fp16 at 544×960

The shipped detector is D-d, a YOLO11n model with 2,591,790 parameters [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_32b.result_phase1]. It is exported to TFLite fp16 at
544×960 and run through the LiteRT GPU delegate with precision loss allowed and the sustained-speed preference
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TfliteYoloDetector.kt:52-56]. The file is 5,397,928 bytes
[src: E:/wt_app_test/apps/android/app/build/intermediates/assets/adastestDebug/mergeAdastestDebugAssets/models/yolo11n_e5_544x960_fp16_dd.tflite#size_bytes], and the D-b file of the 17/11 report is 5,397,929 bytes
[src: E:/wt_app_test/apps/android/app/build/intermediates/assets/adastestDebug/mergeAdastestDebugAssets/models/yolo11n_e5_544x960_fp16.tflite#size_bytes]. The D-d size answers the placeholder left open in Section 3.4.3.

Three checks stand behind this export.

1. **Export loss.** The TFLite fp16 model loses at most 0.0001 mAP50 against the PyTorch weights at the same 544×960 input. The larger drop from
   0.580 to 0.575 for D-b comes from the smaller input size [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#L36].
2. **Deployment gate G1.** TFLite mAP50 on BDD100K validation (seven classes) of at least 0.5673. D-d reaches 0.5788 and passes
   [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#L31].
3. **Phone data.** D-d adds the A73 fold A frames. On the held-out fold B (299 frames) its AP7 is 0.4217 against 0.3479 for D-b, a difference of
   +0.074 with a 95 % interval of [+0.059, +0.100] [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#L38].

A 448×800 detector was also tried. The distilled version (O2) reached mAP50 0.5513 and failed the same gate, so it was dropped
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L628].

Latency of the detector depends on what is timed. **Table 5.2** lists every figure in the sources with its definition. They must not be
compared as if they were one measurement.

**Table 5.2. Detector latency figures and what each one measures.**

| Figure | What is timed | Value |
|---|---|---|
| In-app `det_ms`, D-b | detector stage inside the running app | 63.75 ms (p50) |
| LiteRT 1.4.2 bench, tuned GPU | inference with copies | 54.3 ms (p50) |
| LiteRT 2.3.2 spike, GPU fp16 | `run()` only | 28.5 ms (p50) |
| PC forward pass, D1 teacher | PyTorch forward on the PC | 7.03 ms (p50) |

Source: [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L627] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.baseline_litert_1_4_2_bench_infer_p50_ms] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.detector_yolo11n_544x960_p50_ms].

### 5.2.3 Lane student: from fp16 on the GPU to QDQ on the HTP

CLRNet-R18 is accurate but runs on the phone CPU only. In the F0 runs its lane stage had a p50 of 402.9, 378.4 and 379.4 ms for the three runs
[src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#variants.F0.runs]. The student of Section 3.4.1 was built to replace it. It went through three phone formats before the shipped one.

**Table 5.3. Formats of the UFLDv2 student on the A73 and the gates they faced.** Gates: validation F1 at least 0.755368; phone parity G1 at least
0.95; HTP p50 at most 40 ms.

| Format and backend | CULane val F1 | G1 parity | p50 on the A73 | Verdict |
|---|---|---|---|---|
| fp16 TFLite, GPU delegate (54.6 MB file) | 0.7687 | 0.9033 | 80.6 ms (infer) | G1 FAIL |
| QDQ u8, HTP | 0.761928 | 0.617 (PC ORT) | 9.64 ms (battery) | NO-GO |
| QDQ u16 per-tensor, HTP | 0.767895 | 0.93 (PC ORT), 0.913 (HTP dump) | n/a | below gate |
| QDQ u16 per-channel weights, HTP | 0.768517 | 0.953 (app, cv2 resize) | 18.96 ms (battery) | GO |
| fp32 ONNX (control) | 0.768541 | 0.993 | n/a | control |

Note on the parity column: the 17/11 report calls the 0.9033 of row 1 "strict parity" [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L605], while the HTP rows are the protocol's "tolerant"
G1 against the group-D replica. Both are held against the same 0.95 gate. The sources do not say whether row 1 was ever re-scored tolerantly.

Source: row 1 [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-10-lane-gpu-student-distill.md#L38-L45]; rows 2-5
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.val_f1_ort_cpu] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.lane_G1_tolerant_vs_group_D_replica_lane_ufldv2s800_gpu]
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.latency_ms] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict].

The history in this table is the main lesson of the lane deployment.

- **fp16 on the GPU kept accuracy but not parity.** The lanes differed in length because the end rows switched on and off under fp16
  [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-10-lane-gpu-student-distill.md#L45]. The gate was not changed.
- **8-bit activations were not enough.** QDQ with u8 activations scored 0.617 on parity, far under the 0.95 gate. The registered verdict was NO-GO
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict].
- **16-bit activations with per-channel 8-bit weights passed.** The shipped file is the `qdq_u16_pc` export (300 CULane training images,
  seed 17), run with `session.disable_cpu_ep_fallback=1` and HTP burst mode [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.runtime]. The D2 weights
  are the same graph and the same export, 27,916,776 bytes [src: E:/wt_app_test/apps/android/app/build/intermediates/assets/adastestDebug/mergeAdastestDebugAssets/models/ufldv2s800_student_a13d2_qdq_u16_pc.onnx#size_bytes].
- **The resize step matters as much as the quantiser.** The app always uses a cv2-style resize because the Android canvas resize cost 0.023 of
  G1 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.app_change]. Parity was 0.93 with the canvas resize and 0.953 with the cv2-style one
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.lane_G1_tolerant_vs_group_D_replica_lane_ufldv2s800_gpu].

The decision was GO for `ufldv2s800_htp`: validation F1 0.7685 (gate 0.755368), parity 0.953 (gate 0.95), HTP p50 about 19 ms, and the HTP
backend on 330 of 330 lane results [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict]. The app's bench measured 19.6 ms for inference and 23.1 ms in
total on AC power [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.latency_ms]. In the running stream the lane stage p50 was 53.6, 56.4 and 55.9 ms for F11
and 70.9, 70.8 and 70.9 ms for F13 (the stream figure includes more than the model call; the source does not define the key further)
[src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#variants.F11.runs] [src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#variants.F13.runs]. The GPU student F2 had 142.7, 141.1 and 141.5 ms in the same stream
[src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#variants.F2.runs].

### 5.2.4 INT8 attempts and failures

Table 5.4 lists the int8 attempts. Two failed outright (CLRNet full graph, student with 8-bit activations), one failed and was repaired (the YOLOv8
head), and one succeeded on a model that is not shipped (CLRNet with a float head). The shipped student keeps 16-bit activations. The failures are
kept because each gave a rule. The approach follows the standard advice to use per-channel weights [Jacob2018] and to keep sensitive layers in float
[Krishnamoorthi2018] [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-10-15-int8-clrnet-ptq.md#L32-L36].

**Table 5.4. Int8 attempts.**

| Date | Model | Method | Result | Verdict |
|---|---|---|---|---|
| 2026-10-14 | YOLOv8 (ONNX, earlier prototype detector) | static QDQ, per-channel, 120 A73 calibration frames, all ops | 61 of 141 boxes match fp32 (43 %) at IoU 0.5 | FAIL |
| 2026-10-14 | same | QDQ on Conv only | 133 of 141 boxes match (94.3 %); 11.5 MB against 44.6 MB fp32 | PASS (accuracy parity) |
| 2026-10-15 | CLRNet-R18 (phone ONNX) | full-graph MinMax QDQ, default ops, 500 CULane train calibration images | CULane val F1 0.805368 (fp32) to 0 | FAIL (collapse) |
| 2026-10-15 | CLRNet-R18 | backbone and neck int8, `/heads/` fp32 (candidate B) | val 0.8041; test F1 0.7927 against 0.7934 fp32; CPU 1.59× faster (4 threads) | GO |
| 2026-10-16 | CLRNet-R18 int8 (B) | on the A73, 6 alternating runs | p50 273 ms against 378 / 423 / 423 ms fp32; median speed-up 1.55× | GO (gate 1.5×) |
| amendment 1c | UFLDv2 student | QDQ u8 on the HTP | parity 0.617 | NO-GO |

Source: rows 1-2 [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-14-yolov8-int8-head-quantisation.md#L14-L20]; rows 3-4
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse.md#L12-L23] [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-10-15-int8-clrnet-ptq.md#L23-L28]; row 5
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-10-16-int8-clrnet-a73-on-device.md#L26-L33]; row 6 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.lane_G1_tolerant_vs_group_D_replica_lane_ufldv2s800_gpu].

What went wrong, and the cause that was measured:

- **YOLOv8 head.** The output concatenates box coordinates in pixels (0-320) and class scores (0-1). Quantising the concat and multiply nodes forces one
  scale on both. Keeping the head in float fixed it [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-14-yolov8-int8-head-quantisation.md#L16-L20].
- **CLRNet full graph.** Per-tensor signal-to-quantisation-noise between int8 and fp32 stayed at 18-29 dB in the backbone, neck and first head
  stage, then fell to about 0 dB at `/heads/Div`, the arithmetic that builds the GridSample sampling grid for refinement stages 2 and 3. Only 196
  of 9,675 images had any lane, and every point had x = 0 [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse.md#L12-L16].
  The evaluator printed `-nan`, which crashed the selection script until the parser mapped NaN to 0.
- **Process.** The protocol had said "no op-level exclusions". Its amendment 3 added two fixed candidates before any new build was scored (A: Conv,
  Gemm and MatMul only; B: every `/heads/` node excluded). B was picked on validation (0.8041 against 0.7993) and scored once on test
  [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse.md#L20-L23].

Two limits apply to the CLRNet success. The x86 latency proxy was a laptop CPU, and the A73 evidence is 3 pairs with no interval
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-10-16-int8-clrnet-a73-on-device.md#L22-L33]. More important for the system: the shipped lane model is the HTP student,
not CLRNet. The interactive default names `ufldv2s800_a13d2_htp` [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-11]. The int8 CLRNet file
(13,596,685 bytes) remains an app asset but is not in the default chain
[src: E:/wt_app_test/apps/android/app/build/intermediates/assets/adastestDebug/mergeAdastestDebugAssets/models/clrnet-r18.int8.backbone_neck.onnx#size_bytes].

**Rules kept from these failures.** (1) Before full-graph quantisation of a model with a sampling or coordinate head, run a per-tensor noise
check on 4-8 images and keep the coordinate arithmetic in float. (2) Treat `-nan` as failure, never as missing. (3) A diagnosed failure needs a
registered amendment, not a tuned exclusion list [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse.md#L25-L28].

## 5.3 On-device benchmark

### 5.3.1 Protocol and number of runs

The frame-rate campaign is registered in `app_fps_protocol_v1.json`. A run is 1200 s of real-time replay of one 20-minute clip, on battery, with
a cool-down to thermal status NONE and skin temperature at most 34.0 C held for 120 s before it
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#run_conditions]. Targets are T10 (mean FPS over minutes 5-20 of at least 10) and T15 (mean FPS over minutes 0-5 of at least 15).
Targets are reported pass or fail, and gates are never relaxed to reach them [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets].

**Table 5.5. Runs behind each measurement in this chapter.**

| Measurement | Runs | Source |
|---|---|---|
| FPS campaign, per variant (F0-F13) | 3 valid runs of 1200 s; F11U 1 run | [src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#variants.F11U.n_runs] |
| FPS campaign, all valid runs | 40 (28 in the first campaign, plus 6 in amendment 2 and 6 in amendment 3) | [src: E:/wt_app_test/docs/reports/app/app_fps_v1.json#n_valid] [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L26] |
| Hot-phone ABBA (amendment 18) | 4 runs of 20 min (A1, B1, B2, A2) | [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L7-L11] |
| Cool-phone ABBA G1 (default) | 2 runs (A1, A2) | [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L31] |
| OURS against NAIVE (amendment 74) | 6 runs per arm, 6 segments | [src: E:/week_runs/a74/runtime_74.json#OURS.runs] [src: E:/week_runs/a74/runtime_74.json#NAIVE.runs] |
| CLRNet int8 on the A73 | 6 runs, 3 pairs, 300 timed images and 30 warm-up each | [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-10-16-int8-clrnet-a73-on-device.md#L22] |
| KITTI replay, PC-to-phone ladder | 1 run per rung, 16 clips | [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L22] |

### 5.3.2 Before and after: from the CLRNet baseline to the shipped schedule

**Table 5.6. Frame rate by variant (mean of 3 valid runs; F11U 1 run, report only).** Variants build on each other: F2 puts the student on the
GPU; F3 adds the replay pipeline; F4 adds thermal policy v8; F7 adds the adaptive detector schedule; F8 is the fixed-every-3 control of F7; F11
moves the lane to the HTP; F12 adds thermal policy app_v9 and the lane cleaner; F13 adds smoother v2 and lane spacing by speed.

| Variant | FPS 0-5 min | `warn_rate` 5-20 min | det_rate 5-20 min | T10 | T15 |
|---|---|---|---|---|---|
| F0 (CLRNet on CPU, start point) | 5.24 | 3.19 | 3.19 | fail | fail |
| F2 | 5.84 | 4.06 | 4.06 | fail | fail |
| F3 | 6.66 | 5.69 | 5.69 | fail | fail |
| F4 | 8.11 | 7.47 | 7.47 | fail | fail |
| F7 | 9.60 | 8.63 | 5.30 | fail | fail |
| F8 | 10.16 | 9.55 | 3.18 | fail | fail |
| F11 | 10.93 | 10.27 | 6.36 | pass | fail |
| F12 | 14.05 | 12.18 | 6.72 | pass | fail |
| F13 (shipped) | 14.44 | 12.17 | 6.77 | pass | fail |
| F11U (uncapped, 1 run) | 17.50 | 14.75 | 7.61 | (1 run) | (1 run) |

Source: F0-F11U [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L15-L24]; F13 [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L72-L75]; variant definitions
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#variants] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1.new_variants] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.variants.F11] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1e.variant].

The column `warn_rate` is the quantity that T10 tests: the protocol names it `fps_5_20min`, and the report's conclusion writes "T10 (warn_rate 5-20 min at least 10)"
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets] [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L164]. The source does not define the name further. It is a frame rate of the warning path, not a count of
warnings as in Chapter 4.

![Figure 5.1. Frame rate by variant from the CLRNet baseline F0 to the shipped F13, with the T10 and T15 targets.](charts/fig_fps_ladder.png)

*Figure 5.1. FPS 0-5 min and 5-20 min per variant, with T10 and T15 as reference lines. Drawn by code from `app_fps_v1.json`; see `frag/sys_figures.md`.*

What the table shows, without attributing more than the steps allow:

- **T10 is met from F11 on, and T15 is met by no variant with three runs.** The best is F13 at 14.44. The report states this as a failed target
  and the targets were not relaxed [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L164-L165].
- **F8 is faster than F7 but was not chosen.** F8 (fixed, every third frame) has 10.16 FPS in minutes 0-5 against 9.60 for F7, but its det_rate is
  3.18, under the gate of 5, while F7 has 5.30 [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L19-L20]. Adaptive keyframes keep detections where the lead is.
- **The thermal cap is what separates F11 from F11U.** The uncapped run is higher by 6.57 FPS in minutes 0-5 for F11, by 3.45 for F12 and by 3.06 for
  F13 [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L171-L174]. It is one run, so there is no spread to report.
- **Decisions were by rule.** Of the amendment 3 candidates only F12L and F13 passed the default-change rule (F12S failed T10 at 9.88); F13 had the
  higher rate and became the default in a separate commit [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L129-L137] [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L178].
- **Heat confounds one variant.** F12S spent 62.9 % and 63.8 % of two runs in MODERATE and 0.0 % of the third, so its result is an association with
  heat, not a tested cause [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L180-L188].

The 17/11 report stated that the earlier full Task 2 pipeline ran at 0.7 FPS on the phone and 3.21 after the first optimisation round
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L675]. Those figures come from a different pipeline and are quoted for context only.

### 5.3.3 The hot phone: thermal behaviour and the failed 10 Hz gate

Table 5.6 is a cool-start result. Amendment 18 measured the default when the phone was hot. Candidate B changed one thing, the MODERATE headroom
step of the thermal policy, from 5 to 10 FPS, and was registered with a gate before any run [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L3-L5].

**Table 5.7. Hot-phone ABBA (amendment 18), 20 min per run, battery 96 % to 63 %.**

| Run | Frame Hz | det Hz | lane Hz | Real 560 s warning kept | Battery max (C) | Worst thermal |
|---|---|---|---|---|---|---|
| A1 (default, app_v9) | 9.80 | 5.54 | 2.01 | no | 38.2 | MODERATE |
| B1 (app_v10) | 8.90 | 5.36 | 1.81 | yes | 39.5 | SEVERE |
| B2 (app_v10) | 5.75 | 4.33 | 1.01 | yes | 39.8 | SEVERE |
| A2 (default, app_v9) | 5.17 | 3.47 | 0.96 | no | 39.8 | MODERATE |

Source: [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L17-L20].

**Table 5.8. Share of time and frame rate by thermal status (time share / Hz; cap p50 in brackets).**

| Run | NONE | LIGHT | MODERATE | SEVERE |
|---|---|---|---|---|
| A1 | 0.14 / 13.7 | 0.23 / 11.9 | 0.62 / 8.1 (12) | none |
| A2 | 0.09 / 13.4 | 0.13 / 12.4 | 0.78 / 5.2 (5) | none |
| B1 | 0.11 / 13.7 | 0.23 / 12.2 | 0.57 / 8.3 (10) | 0.10 / 2.4 (2.5) |
| B2 | 0.07 / 13.2 | 0.14 / 12.3 | 0.33 / 8.6 (10) | 0.47 / 2.7 (2.5) |

Source: [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L28-L31]. Figure 5.2 draws these shares from `g3_thermal.json`.

![Figure 5.2. Frame rate and time share by thermal status for the four hot-phone runs of amendment 18.](charts/fig_thermal_v18.png)

*Figure 5.2. Time share and frame rate by thermal status, runs A1, A2, B1, B2. Data file and columns in `frag/sys_figures.md`.*

**Gate result.** The gate required the frame rate of every B run to be at least 10 Hz. B had 8.90 and 5.75. **Verdict: FAIL**, and the default stays at
app_v9. The conditions that passed (real 560 s onset kept, false warnings not above A, lead agreement, power, battery at most 40 C) do not rescue the
rule [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L33-L43]. The observed failure mode:

1. In MODERATE the stack is compute bound at about 8 Hz: 8.1 Hz at cap 12 and 8.3-8.6 Hz at cap 10 [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L46-L48].
2. App_v10 pushed the phone into SEVERE for 10 % and 47 % of the two runs, where the cap is 2.5 FPS [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L49-L50].
3. The default lost the real 560 s warning in both hot runs. The lead's minimum TTC in that window was 2.77 s in A1 against a threshold of 2.7 s, so
   the event is marginal and depends on frame rate [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L51-L56].

A follow-up candidate (app_v11, detector every second frame at MODERATE and above) was registered and withdrawn before any run, because at about
8 Hz it would leave 0.25 s between detections and break the 0.2 s lead-gap rule [src: E:/wt_app_test/docs/reports/app/thermal_fps_v18.md#L60-L63].

### 5.3.4 Status against the final KPIs

**Table 5.9. Final KPI table for the interactive default (draft status in the source, not released).**

| KPI | Target | Value | Status |
|---|---|---|---|
| A73 mean FPS per 20-min run (cool phone, G1 A1 / A2) | at least 10 | 12.64 / 12.20 | met in these runs |
| A73 real warning at 560 s | kept in every run | kept in A1, A2 | met in these runs |
| A73 lane G3 | at least 0.90 | 0.943 / 0.951 | met in these runs |
| A73 default when hot (G3 A1 / A2) | FPS at least 10 and 560 s kept | 9.80 / 5.17 Hz; 560 s lost in both | **NOT MET** |
| A73 four consecutive 20-min runs including hot | all of the above | not run as one block; the hot runs already fail | **NOT MET** |
| Phone KITTI false warnings | at most 1.0 per min | 1.637 per min | **NOT MET** |
| Phone KITTI FCW recall | at least 0.70 | 0.709 | met |

Source: [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L28-L37]. The same source says that the G1 A runs were cooled before each run and stayed at LIGHT or lower
[src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L39-L42].

The 17/11 report summarised the phone as "12 to 14 FPS with all modules on"
<!--changed: 1117=12 to 14 FPS with every part active; why=amendment 18 (thermal_fps_v18.md): 9.80 / 5.17 Hz when hot, default misses the FPS KPI-->
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L728]. The honest form is: 12.20-12.64 FPS on a cool phone and 5.17-9.80 FPS on a hot one.

### 5.3.5 OURS against NAIVE on the same hardware

Amendment 74 ran the shipped pipeline (OURS) and a simple monocular FCW baseline (NAIVE) in the same APK on six A73 segments. NAIVE uses the app's
raw box-scale TTC (in the spirit of Dagan et al. [1]), no EKF, no on40 gate and no S12; detector, lane and lead selection are identical
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.arms]. A fan blew on the phone during every run and cool-down for both arms, so these figures are "with fan" and can be
compared with the no-fan numbers of Table 5.9 only descriptively [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.addendum_74a.fan].

**Table 5.10. Runtime of OURS and NAIVE (6 runs each).**

| Arm | FPS mean | FPS min | p95 total frame time, median (ms) | Minutes at thermal at least MODERATE | Battery % per h, mean |
|---|---|---|---|---|---|
| OURS | 13.50 | 13.30 | 82.25 | 0.0 | 24.92 |
| NAIVE | 13.51 | 13.28 | 81.67 | 0.0 | 25.42 |

Source: [src: E:/week_runs/a74/runtime_74.json#OURS.fps_mean] [src: E:/week_runs/a74/runtime_74.json#OURS.fps_min] [src: E:/week_runs/a74/runtime_74.json#OURS.p95_total_ms_median] [src: E:/week_runs/a74/runtime_74.json#OURS.hot_min_total]
[src: E:/week_runs/a74/runtime_74.json#OURS.battery_pct_per_h_mean] [src: E:/week_runs/a74/runtime_74.json#NAIVE.fps_mean] [src: E:/week_runs/a74/runtime_74.json#NAIVE.fps_min] [src: E:/week_runs/a74/runtime_74.json#NAIVE.p95_total_ms_median]
[src: E:/week_runs/a74/runtime_74.json#NAIVE.hot_min_total] [src: E:/week_runs/a74/runtime_74.json#NAIVE.battery_pct_per_h_mean].

![Figure 5.3. Per-run frame rate and p95 frame time of OURS and NAIVE on six A73 segments.](charts/fig_runtime_74.png)

*Figure 5.3. Six paired runs, OURS and NAIVE, from `runtime_74.json`.*

The two arms run at the same speed: 13.50 against 13.51 FPS. The largest gap between the two arms of one segment is |13.299 - 13.453| = 0.154 FPS
(run 20261004_105903; OURS 13.299 and NAIVE 13.453, both read from the per-run lists) [src: E:/week_runs/a74/runtime_74.json#OURS.per_run] [src: E:/week_runs/a74/runtime_74.json#NAIVE.per_run]. So the EKF-h filter, the on40 gate and S12 cost no measurable frame rate here. This is a
statement about speed only. Whether OURS warns better than NAIVE is a separate, pre-registered comparison (Chapter 4). The fan makes
this a cool-phone result, and one battery value (34.83 % per h for OURS and 34.81 % per h for NAIVE in the run 20261004_113904) is far above the others in both arms, which
points to that segment and not to the arm [src: E:/week_runs/a74/runtime_74.json#OURS.per_run] [src: E:/week_runs/a74/runtime_74.json#NAIVE.per_run]. The protocol says the first OURS run
(20261004_082052) was stopped without a fan and excluded; the json lists a run with that id, and the file does not show whether it is the
repeat [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.addendum_74a].

**Other systems.** For the external comparison the runtime of the other systems' neural models is measured on the same PC GPU and, where a phone
port exists, on the A73. One phone port has a result: the Kotlin FCW of Lyne-ADAS ran at a median of 14.87 FPS with p50 52.0 ms and p95 55.0 ms
over 6 runs (battery 27.0 % per hour, 4.0 thermal minutes in total) on the same six segments
[src: E:/week_runs/a75/LYNE_PHONE_runtime.json#median_over_runs]. The other phone benches are not yet aggregated.

**Table 5.11. Phone runtime of the other systems' models (pending aggregation).**

| Model | Backend | p50 per call (ms) | Source script |
|---|---|---|---|
| VCA YOLOv10n 640 | ORT CPU, 4 threads | {{BENCH_VCA_ORT_CPU_MS_P50}} | `scripts/ext75/bench_runtime.py` |
| SDI YOLOX-nano | ORT CPU | {{BENCH_SDI_YOLOXNANO_ORT_CPU_MS_P50}} | same |
| SDI LapDepth | ORT CPU | {{BENCH_SDI_LDRN_ORT_CPU_MS_P50}} | same |
| SDI UFLD CULane | ORT CPU | {{BENCH_SDI_UFLD_ORT_CPU_MS_P50}} | same |

Source: raw runs in `E:/week_runs/a75/phone_bench/bench_raw/*.json`
[src: E:/wt_app_test/scripts/ext75/bench_runtime.py#L1-L8].

## 5.4 PC against phone: parity and where the gap comes from

A system that runs on the phone should be compared with its PC reference. Two ladders do this on 16 KITTI clips, with the same scorer and the on40
gate everywhere. Both are single runs with no gate and are descriptive [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L1-L6] [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L3-L6].

**Table 5.12. Ladder v27: each rung swaps one part towards the phone.**

| Rung | What changes | Precision | Recall | False warnings per min | Missed events |
|---|---|---|---|---|---|
| L0 | PC: D1 at 960, ByteTrack, EKF-h, GeoCorridor | 0.717 | 0.743 | 0.935 | 0 of 10 |
| L1 | L0 with the phone detector D-d (Ultralytics, 960) | 0.695 | 0.817 | 1.403 | 1 of 10 |
| L2 | phone app with geo_hold lead | 0.583 | 0.827 | 1.637 | 1 of 10 |
| L3 | phone default (app lead) | 0.510 | 0.709 | 1.637 | 2 of 10 |

Source: [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L13-L16].

**Table 5.13. Attribution v28: the same question with the app's own warning logic mirrored on the PC (`warn_rules_replay.py`).**

| Step | Pipeline | False per min | Precision | Recall |
|---|---|---|---|---|
| 0 | PC D1 (teacher) on PNG, ByteTrack, GeoCorridor | 0.585 | 0.743 | 0.743 |
| 1 | PC D-d on PNG | 0.935 | 0.744 | 0.826 |
| 2 | PC D-d on the phone's H.264 clips | 1.052 | 0.724 | 0.844 |
| 3 | phone detections (TFLite fp16, 544×960), ByteTrack, geo_hold | 1.403 | 0.611 | 0.827 |
| 4 | phone with SimpleTracker | 1.637 | 0.583 | 0.827 |
| 5 | phone default (app lead) | 1.637 | 0.510 | 0.709 |

Source: [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L8-L13].

The two tables report different numbers for the same rungs (L0 0.935 against step 0 0.585; L1 1.403 against step 1 0.935). The reason is the scorer
path: v27 uses `pc_ttc_kitti.py`, while v28 replays the app's warning logic, which the source states is exact on phone logs
[src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L3-L4]. Rows with the phone's own detections (v27 L2 and L3, v28 steps 4 and 5) agree. The reader should
use v28 for the attribution of the phone loss and v27 for the claim that the KPI is reachable on the PC path.

**Table 5.14. Contribution of each part to the false warnings, 0.585 to 1.637 per minute (v28).**

| Change | Change in false per min | Other effect |
|---|---|---|
| Model D1 to D-d | +0.35 | recall +0.08 |
| PNG to H.264 clip | +0.12 | box jitter unchanged |
| PC PyTorch to the phone TFLite fp16 544×960 path | +0.35 | precision -0.11; box jitter 0.52 to 0.75 px |
| ByteTrack to SimpleTracker | +0.23 | precision -0.03; 2.7× more tracks |
| GeoCorridor plus hold to the app lead | 0 | recall -0.12, precision -0.07 |

Source: [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L19-L23].

Reading, as the sources state it:

- **The detector runtime path costs as much as the model change.** Same weights on the phone give about 45 % more box jitter (fp16, preprocessing,
  YUV conversion); phone and PC boxes have an IoU p50 of 0.857 [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L21] [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L28-L30].
  This ties Section 5.2.2 to Chapter 4: fp16 is lossless in mAP (at most 0.0001) but not in box stability, and TTC depends on box height.
- **The tracker is a second source.** SimpleTracker has no motion model; a ByteTrack-style port was not adopted (Section 3.3.5).
- **Fixing both would approach, not reach, the KPI.** The PC-on-clip value is about 1.05 per min, which is borderline against the 1.0 target
  [src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L31-L32].
- **TTC error is not the driver.** TTC MAE is lower on the phone (0.63 s) than on the PC path (1.40 s); the false onsets come from short TTC dips on
  particular tracks [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L33].
- **The lane part is close.** The A73 has an ego lane on about 97 % of lane frames, so lane-dependent logic acts on only about 3 % of frames
  [src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L44]. Lane parity of the HTP student against the PC replica is 0.953 (Table 5.3).

![Figure 5.4. False warnings per minute along the PC-to-phone ladder (v28 steps 0 to 5).](charts/fig_pc_phone_ladder.png)

*Figure 5.4. v28 ladder, steps 0-5, from the table in `phone_gap_attribution_v28.md`; see `frag/sys_figures.md`.*

## 5.5 Alert tiers and sound design

The alert tiers are a presentation layer. They show and sound the lead level that the rest of the pipeline already computes. They change no
threshold, rule, model or logged metric, and the measurement builds keep the sound off so that tracks are identical
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.scope].

### 5.5.1 The two tiers and the sounds

**Table 5.15. Alert tiers (interactive prototype).**

| Tier | Trigger | Display | Sound | Repeat rule |
|---|---|---|---|---|
| ADVISORY | level 1 (TTC at most 2.7 s) | yellow border and banner | soft two-note chime, 880 then 1320 Hz, 120 ms each | at most one chime per 3.0 s; short vibration |
| IMMINENT | level 2 (TTC at most 1.5 s) | flashing red border and banner "ĐANG GẦN XE TRƯỚC [TTC] s", 2 Hz | one burst of 9 pulses, 50 ms each, 30 ms gaps, about 0.7 s, components 700 / 1100 / 1500 Hz, amplitude 0.75 | only after level 2 has been held at least 0.5 s and ego speed is above 15 km/h; at most once per 3.0 s |
| TAILGATE | headway at most 0.8 s, ego above 30 km/h, held at least 1.0 s | visual only | none | off by default |

Source: tiers and sounds [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.tiers] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_b.rule]; code
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertSounds.kt:113-123] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertTiers.kt:70-76] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TailgateTier.kt:4-5].

The advisory chime plays at 0.55 of the master volume and the imminent burst at full volume, with a default master volume of 0.8
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertSounds.kt:31] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertSounds.kt:65-74]. The imminent sound uses the alarm audio stream and the advisory sound the navigation-guidance
stream. For demo recordings only, an extra switches both to the media stream, because Android playback capture records media but not alarm
streams [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertSounds.kt:26-29].

The sound parameters follow three public sources: NHTSA DOT HS 812 360 (auditory warnings in 500-2500 Hz, cautionary quieter than imminent),
the NHTSA crash-warning-interface human-factors report (do not repeat a warning more than three times per situation), and the IVBSS light-vehicle
FCW alert metrics (50 ms pulses, 30 ms gaps, bursts of about 700 ms) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.sources]. The source list sits in the
protocol; the full citations are in the reference list [NHTSA812360] [NHTSACWS] [IVBSS].

### 5.5.2 How the design changed, and why

The tier design was registered on 2026-11-26 at 11:48 before any code change [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.registered]. Two addenda followed the
first trials, each before the next recording.

- **Addendum a (12:00), after a 60 s smoke replay.** The replay had 14 level-2 onsets in 60 s, several 0.2-0.5 s apart because the level flickered
  between 2 and 0 or 1. Starting and stopping the sound on every onset gave chopped, repeated bursts. The rule became one full sound per situation,
  not cut when the tier ends, and an onset within 3.0 s of the previous sound start stays silent (still shown and logged)
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_a.finding] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_a.rule].
- **Addendum b (12:21), after the owner heard the recorded demo (12:15-12:19).** The owner judged the first imminent sound ("PHANH!" and three fast
  bursts) too strong for situations that were not that dangerous; the demo window had 13 imminent onsets in 60 s, many of them short flickers and
  low-speed stop-and-go. The change: one burst instead of three, components 700 / 1100 / 1500 Hz instead of 1000 / 1500 / 2500 Hz, amplitude 0.75
  instead of 0.9, border flash 2 Hz instead of 4 Hz, and the sound only after a 0.5 s hold above 15 km/h
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_b.finding] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_b.rule].

The level itself was not changed in either addendum. The red tier is still shown every frame; only its sound is filtered.

### 5.5.3 The imminent rule failed its pre-registered gate

This has to be stated plainly. The imminent tier was given a registered evaluation in amendment 64 before any tier number. The owner, as the single
rater, labelled every valid-threat onset as imminent, advisory or unsure. The rule I0 (every level-2 onset is audible) was compared with stricter
rules based on the required deceleration. The result on the held-out test segments:

**Table 5.16. Amendment 64: imminent (audible) tier, registered gate against result.**

| Condition | Registered gate | Result | Verdict |
|---|---|---|---|
| (1) imminent threats without an audible warning | 0 | imminent 1 of 92 tiered test onsets; caught 1, missed 0 | true |
| (2) audible invalid per hour | at most 13.1 (half of 26.2 per h) | 9.75 per h (95 % interval 6.53-14.00), against 26.21 per h for level at least 1 | true |
| (3) median TTC at the audible onset of caught imminent threats | at least 1.0 s | 0.90 s | **false** |
| (4) intra-rater kappa | at least 0.6 | 0.0 (n = 26) | **false** |
| **Overall** | all four | | **FAIL** |

Source: [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.gate] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.stage2_test_loso] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.retest]
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.gate].

Reading, as the protocol records it: imminent threats are rare in the drives (5 of 128 valid threats), so neither the rule selection nor the kappa has
power. On the development segments even a level-2 onset on every lead caught only 2 of 4 imminent threats
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.stage1_dev] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.result.reading]. The tier line stopped, as registered. The app's footer
says that the imminent rule failed amendment 64, and the protocol calls the prototype a research prototype and not a safety system
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.disclosed].

Two further limits belong with it. First, the hold-and-speed filter of the sound (Section 5.5.2) is a presentation choice that was not evaluated;
amendment 64 found that stricter audible rules lose real threats on the A73, so any claim about these audible rules needs a new amendment
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.addendum_b.note]. Second, the optional tailgate tier failed its gate in amendment 70 (cars 12 of 12 warned at 1.2 s
before impact, motorcycles 14 of 24, overall 26 of 36 = 0.722 against 0.8) and ships off
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.G_tailgate] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_70.result.descriptive]. The collision-course audit of the imminent tier in CARLA
(amendments 65, 71, 72) is a separate line and is reported in Chapter 4.

## 5.6 Demo evidence

The demo of the two tiers is a screen recording of the app replaying 120 s of the segment `LaneTeach_20261004_082052` in real time, in the
adastest build (lane on the HTP) with the default stack and `demo=1`, with the sound routed through the media stream so that the recorder captures
it. The recording and a per-warning table (clip time, tier, TTC, the owner's label where one exists) are described in the demo README
[src: D:/FA26AI71_demo_v2/one120/README.md#L3-L9]. The README lists owner labels of "true, with danger" for most warnings, "not yet labelled" for others, and a stretch near 84-86 s that the owner
labelled as false [src: D:/FA26AI71_demo_v2/one120/README.md#L16-L58]. The protocol records the status of such clips: selected windows chosen by a fixed script from the
owner's labels, replayed with sound, "selected demos, not measurements" [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.demo]. The README repeats that real-time replay shifts a few warnings from run to run and that the imminent tier has not passed the amendment 64
gate. It is evidence that the tiers work end to end on the phone, not evidence of warning quality.

## 5.7 Packaging, CI/CD and monitoring

{{SE_SECTION: packaging, CI/CD, monitoring}}

For the AI side, the deployable artefacts are the detector TFLite file, the lane QDQ ONNX file and the generated parameter file `depth_ttc_v1.json`,
which records the sha256 of the PC protocol files it was generated from [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#sources].
Each default has a documented rollback value in `AppDefaults` [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-17].

## 5.8 Limits and summary

**Limits of this chapter.**

- One phone model, one clip for the main frame-rate campaign, and the first round of F0-F9 ran on another day and PC with no room temperature logged
  [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L44-L46]. The APKs of the new PC use a different debug key, so the app was reinstalled and the clips restored (50 files,
  sha256 checked) [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L47-L48].
- The G3 lane-event gate of the first campaign used a six-event reference and could not tell a good lane model from a bad one; the amendments after it
  moved to a per-frame agreement score [src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L40-L43].
- The final KPI document is a draft. The four-run consecutive block on the final default has not been run, and the hot-phone default fails
  [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L1-L8] [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L36-L37].
- D-d trained on A73 fold A frames, and the replay clip of the FPS runs lies in fold A. The phone runs on that clip show speed and stability only,
  never accuracy [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_4.leakage].
- Latency numbers come from several tools with different definitions (Table 5.2). Only numbers inside one table are comparable.

**Summary.** The phone runs a fp16 TFLite detector on the GPU and a 16-bit-activation QDQ lane student on the HTP. The int8 work gave a clear
negative result for 8-bit activations on the student (parity 0.617) and for naive full-graph quantisation of a sampling-grid head, and a positive
result only where the coordinate arithmetic stayed in float. The registered targets were T10 met (12.17 FPS for the shipped F13) and T15 missed
(14.44 FPS), with a cool phone at 12.20-12.64 FPS and a hot phone at 5.17-9.80 FPS losing a marginal real warning. OURS and NAIVE run at the same
speed (13.50 and 13.51 FPS). Against the PC, the phone adds false warnings through its detector runtime path and its tracker, not through the TTC
filter. The two alert tiers follow public human-factors guidance, were softened after the owner heard the first demo, and the imminent rule
failed its registered gate. Chapter 4 reports what these systems achieved on the warning task.
