# Chapter 5. On-device deployment

This chapter answers RQ4: whether the shipped pipeline meets its processed-frame-rate targets on one Galaxy A73, and how selected phone and PC configurations compare. It reports the deployed models, the frame-rate and thermal measurements on one Samsung Galaxy A73, and the attribution of the false-warning gap between PC and phone. Screens, alert sound design and packaging are outside the AI scope.

## 5.1 Target and model optimisation

**The detector runs on the GPU and the lane student on the Hexagon HTP, so the two models do not compete for one processor.** The target is one device, the Samsung Galaxy A73 (SM-A736B, Snapdragon 778G: Adreno 642L GPU, Hexagon 770 HTP v68) [src: docs/reports/app/app_fps_protocol_v1.json#goal]. All phone numbers in this chapter come from it, on battery, unless a row says otherwise. The PC reference is an RTX 5060 Ti under WSL2. A runtime spike with LiteRT 2.3.2 timed only the `run()` call. Under fp16 the GPU gave a p50 of 28.5 ms for the detector (YOLO11n, 544×960) and 33.0 ms for the lane student, whereas the `npu` setting gave 309.0 and 533.2 ms [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2]. The spike compares settings inside one test; it is not an app latency. The lane student was therefore moved to the HTP through ONNX Runtime with the QNN provider [22], with CPU fallback switched off, which leaves the GPU to the detector [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.runtime]. The other LiteRT settings are in Appendix C.

**The detector is D-d, a YOLO11n exported to TFLite fp16 at 544×960 and run through the LiteRT GPU delegate.** Three checks stand behind the export. (1) The export loses at most 0.0001 mAP50 against the PyTorch weights at the same input [src: docs/reports/e5/E5_report.md#L26]. (2) Gate G1 asks for a TFLite mAP50 on BDD100K validation (seven classes) of at least 0.5673; D-d reaches 0.5788 and passes [src: docs/reports/e5/E5_report.md#L21]. (3) On the held-out A73 fold B (299 frames) its AP7 is 0.4217 against 0.3479 for D-b, a difference of +0.074 with a 95 % interval of [+0.059, +0.100] [src: offrepo:ResearchVault/2026-11-04-e5-phone-students]. The file sizes are in Appendix C.

**The lane student passes its gates only with 16-bit activations and per-channel 8-bit weights.** CLRNet-R18 runs on the phone CPU with a lane-stage p50 of 402.9, 378.4 and 379.4 ms in the three F0 runs [src: docs/reports/app/app_fps_v1.json#variants.F0.runs]. The UFLDv2 student (Section 3.3) replaces it. Table 5.1 follows the student through its formats.

Table 5.1. Which format of the lane student meets the validation, parity and latency gates on the A73?

| Format and backend | CULane val F1 (gate 0.755368) | Parity with PC replica (gate 0.95) | p50 on the A73 (gate 40 ms) | Verdict |
|---|---|---|---|---|
| fp16 TFLite, GPU delegate | 0.7687 | 0.9033 | 80.6 ms | parity FAIL |
| QDQ u8, HTP | 0.761928 | 0.617 (PC ORT) | 9.64 ms | NO-GO |
| QDQ u16 per-tensor, HTP | 0.767895 | 0.93 (PC ORT), 0.913 (HTP dump) | n/a | parity FAIL |
| QDQ u16, per-channel weights, HTP | 0.768517 | 0.953 (app) | 18.96 ms | GO |
| fp32 ONNX (control) | 0.768541 | 0.993 | n/a | control |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp]. Row 1 was scored as strict parity and the HTP rows as the protocol's tolerant parity, both against 0.95.

The fp16 GPU model kept accuracy but not parity, because the end rows of the lane switched on and off. With 8-bit activations the parity was 0.617. The shipped file is the u16 per-channel export, calibrated on 300 CULane training images (seed 17). The resize step matters as much as the quantiser: the Android canvas resize cost 0.023 of parity (0.93 against 0.953), so the app always uses a cv2-style resize [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.app_change]. The HTP served 330 of 330 lane results, and the app bench measured 19.6 ms for inference and 23.1 ms in total on AC power. In the running stream the lane stage p50 fell from 141.1-142.7 ms (GPU student, F2) to 53.6-56.4 ms (HTP, F11) [src: docs/reports/app/app_fps_v1.json#variants.F11.runs].

**Three int8 attempts failed outright (the student with u8 activations, the full-graph CLRNet and the YOLOv8 head in all ops), and each failure gave a rule.** Table 5.2 lists the other int8 attempts; the student with u8 activations is the NO-GO row of Table 5.1.

Table 5.2. Which int8 attempts on the detector and on CLRNet kept accuracy?

| Model | Method | Result | Verdict |
|---|---|---|---|
| YOLOv8 (earlier prototype) | static QDQ, per-channel, 120 A73 frames, all ops | 61 of 141 boxes match fp32 (43 %) | FAIL |
| YOLOv8 | QDQ on Conv only | 133 of 141 boxes match (94.3 %); 11.5 MB against 44.6 MB | PASS |
| CLRNet-R18 | full-graph MinMax QDQ, 500 CULane images | val F1 0.805368 (fp32) to 0 | FAIL |
| CLRNet-R18 | backbone and neck int8, heads fp32 | test F1 0.7927 against 0.7934; CPU 1.59× faster | GO |
| same, on the A73 | 6 alternating runs (3 pairs) | p50 273 ms against 378 / 423 / 423 ms fp32; 1.55× (gate 1.5×) | GO |

Source: [src: offrepo:ResearchVault/incidents/2026-10-15-int8-clrnet-full-graph-qdq-collapse]. Rows 1-2 [src: offrepo:ResearchVault/incidents/2026-10-14-yolov8-int8-head-quantisation]; rows 4-5 [src: offrepo:ResearchVault/experiments/2026-10-16-int8-clrnet-a73-on-device].

The YOLOv8 head concatenates box coordinates in pixels (0-320) and class scores (0-1), so quantising it forces one scale on both. In CLRNet the signal-to-noise ratio of the int8 graph fell from 18-29 dB to about 0 dB at `/heads/Div`, the arithmetic that builds the sampling grid of the refinement stages, and only 196 of 9,675 images kept any lane. Two rules follow: keep coordinate arithmetic in float, and treat `-nan` as failure, not as missing. The CLRNet success is a side result, with a laptop CPU as latency proxy and no interval on three A73 pairs. The shipped lane model is the HTP student, not CLRNet.

## 5.2 On-device benchmark

**F13 met the cool-start T10 target for processed-frame throughput and missed T15.** These verdicts do not test amendment 1's original objective of at least 10 fresh TTC updates per second: intermediate frames can reuse the last TTC, and Table 5.3 does not report the fresh-update rate. A run is 1200 s of real-time replay of one 20-minute clip, on battery, after a cool-down to thermal status NONE with skin temperature at most 34.0 C held for 120 s [src: docs/reports/app/app_fps_protocol_v1.json#run_conditions]. T10 is the mean frame rate over minutes 5-20 (at least 10) and T15 the mean over minutes 0-5 (at least 15), each over three valid runs. Targets are reported pass or fail, and no gate was relaxed to reach one [src: docs/reports/app/app_fps_protocol_v1.json#targets]. Table 5.3 reports nine variants with three valid runs each, and the single-run F11U variant; the campaign is reported as 40 valid runs in all, of which Table 5.3 shows only part, and the run counts of the other measurements are in Appendix C.

![Figure 5.1. Processed frames per second during cool-start replay on the Galaxy A73, from the initial CPU lane model (F0) to the shipped configuration (F13); T10 requires a mean of at least 10 frames/s in minutes 5 to 20 and T15 at least 15 frames/s in minutes 0 to 5.](charts/fig_fps_ladder.png)


Table 5.3. How far does each step of the optimisation ladder move the frame rate against the T10 and T15 gates?

| Variant | FPS 0-5 min (T15) | FPS 5-20 min (T10) | det_rate 5-20 min | T10 | T15 |
|---|---|---|---|---|---|
| F0 (CLRNet on CPU, start) | 5.24 | 3.19 | 3.19 | fail | fail |
| F2 (student on GPU) | 5.84 | 4.06 | 4.06 | fail | fail |
| F3 (replay pipeline) | 6.66 | 5.69 | 5.69 | fail | fail |
| F4 (thermal policy v8) | 8.11 | 7.47 | 7.47 | fail | fail |
| F7 (adaptive detector schedule) | 9.60 | 8.63 | 5.30 | fail | fail |
| F8 (fixed every 3rd frame) | 10.16 | 9.55 | 3.18 | fail | fail |
| F11 (lane on HTP) | 10.93 | 10.27 | 6.36 | pass | fail |
| F12 (thermal policy v9, lane cleaner) | 14.05 | 12.18 | 6.72 | pass | fail |
| F13 (shipped; lane spaced by speed) | 14.44 | 12.17 | 6.77 | pass | fail |
| F11U (uncapped, 1 run) | 17.50 | 14.75 | 7.61 | (1 run) | (1 run) |

Source: mean of 3 valid runs [src: docs/reports/app/app_fps_v1.md#L15-L24]; F13 [src: docs/reports/app/app_fps_v1.md#L72-L75]. The T10 column is the protocol key `fps_5_20min`, written `warn_rate` in the report; it is a frame rate, not a warning count.

T10 is met from F11 on and T15 by no variant with three runs; the best is F13 at 14.44. F8 is faster than F7 but its detection rate of 3.18 is under the gate of 5, whereas F7 keeps 5.30, so adaptive keyframes were kept [src: docs/reports/app/app_fps_v1.md#L19-L20]. The single uncapped F11U run reached 17.50 FPS in minutes 0-5, against a mean of 10.93 FPS for the three capped F11 runs; Table 5.3 shows no matched uncapped runs for F12 or F13, so it does not estimate the effect of removing their caps [src: docs/reports/app/app_fps_v1.md#L171-L174]. Of the later candidates only F12L and F13 passed the default-change rule, and F13 had the higher rate [src: docs/reports/app/app_fps_v1.md#L129-L137].

**On a hot phone the default ran at 9.80 and 5.17 Hz (mean over the whole 20-minute run, two runs), outside the cool-start conditions of the registered 10 Hz gate.** Table 5.3 is a cool-start result. A registered ABBA run on a hot phone changed one thing: the MODERATE step of the thermal policy was raised from 5 to 10 FPS (candidate app_v10, amendment 18) [src: docs/reports/app/thermal_fps_v18.md#L3-L5]. Table 5.4 sets the hot runs against the cool runs and the final KPIs.

Table 5.4. Does the shipped default meet the final KPIs on a cool phone and on a hot phone?

| KPI | Target | Cool phone (G1 A1 / A2) | Hot phone (default A1 / A2) | Status |
|---|---|---|---|---|
| Mean FPS per 20-min run | at least 10 | 12.64 / 12.20 | 9.80 / 5.17 | cool met; hot NOT MET |
| Worst thermal status | n/a | LIGHT or lower | MODERATE / MODERATE | n/a |
| Real warning at 560 s | kept in every run | kept in both | lost in both | cool met; hot NOT MET |
| Lane G3 | at least 0.90 | 0.943 / 0.951 | 0.939 / 0.925 | met |
| Candidate app_v10: frame rate of each run (B1 / B2) | at least 10 Hz | n/a | 8.90 / 5.75; worst thermal SEVERE | FAIL |
| Phone KITTI false warnings (16 clips) | at most 1.0 per min | 1.637 | n/a | NOT MET |
| Phone KITTI FCW recall (16 clips) | at least 0.70 | 0.709 | n/a | met (margin 0.009) |

Source: [src: docs/reports/app/final_kpi_v1.md#L28-L37]; hot runs [src: docs/reports/app/thermal_fps_v18.md#L17-L20].

![Figure 5.2. Frame rate and thermal state, cool against hot phone, for the cool G1 runs and the four hot ABBA runs.](charts/fig_thermal.png)


The gate required every B run to reach 10 Hz; B reached 8.90 and 5.75, so the verdict is FAIL and the default stays at app_v9. The other conditions passed and do not rescue the rule [src: docs/reports/app/thermal_fps_v18.md#L33-L43]. In MODERATE the stack is compute bound at about 8 Hz (8.1 Hz at cap 12, 8.3-8.6 Hz at cap 10). App_v10 pushed the phone into SEVERE for 10 % and 47 % of the two runs, where the cap is 2.5 FPS, while the default spent 62 % and 78 % of its runs in MODERATE. The default lost the real 560 s warning in both hot runs; the lead's minimum TTC in that window was 2.77 s in A1 against a threshold of 2.7 s, so the event is marginal and depends on frame rate [src: docs/reports/app/thermal_fps_v18.md#L46-L56]. Over whole 20-minute runs, the default reached 12.20-12.64 FPS on a cool phone and 5.17-9.80 FPS on a hot one. A candidate with the detector on every second frame at MODERATE and above was withdrawn before any run, because at about 8 Hz it would leave 0.25 s between detections and break the 0.2 s lead-gap rule.

**Fan-cooled mean throughput was 13.50 FPS for OURS and 13.51 FPS for NAIVE.** The shipped pipeline (OURS) and a monocular baseline (NAIVE) ran in the same APK on six A73 segments, six runs per arm, with a fan on the phone during every run for both arms. NAIVE uses the app's raw box-scale TTC in the spirit of Dagan et al. [1], with no EKF, no on40 gate and no map gate (S12); detector, lane and lead selection are identical [src: docs/reports/app/app_fps_protocol_v1.json#amendment_74.arms]. The first OURS run on segment 20261004_082052 was stopped mid-run without a fan and is excluded by addendum 74a; the six OURS runs counted here, one per segment with the fan, include its rerun. The mean frame rate is 13.50 for OURS (minimum 13.30) and 13.51 for NAIVE (minimum 13.28); the median p95 frame time is 82.25 and 81.67 ms, neither arm spent a minute at MODERATE or above, and the battery drain is 24.92 and 25.42 % per hour [src: docs/reports/final_RP_data/a74_runtime/runtime_74.json#OURS.fps_mean]. The largest gap between the two arms in one segment is 0.154 FPS. In the six fan-cooled segment pairs the mean throughput was 13.50 FPS for OURS and 13.51 FPS for NAIVE; the three stages were removed together, so the comparison does not isolate their individual runtime costs or establish throughput equivalence. The fan makes this a cool-phone result, and one segment (20261004_113904) drains 34.8 % per hour in both arms, which points to the segment and not to the arm. This is a statement about speed only; the warning comparison is in Section 4.5. The Kotlin FCW of Lyne-ADAS ran on the same segments at a median 14.87 FPS with a p95 of 55.0 ms over six runs [src: docs/reports/final_RP_data/a75_scores/LYNE_PHONE_runtime.json#median_over_runs].

## 5.3 PC against phone

**Along the v28 ladder false warnings rise at the detector steps and the tracker step; step 3 also changes the lead rule, and the TTC filter is not varied, so its share is not measured.** Attribution v28 replays the app's warning logic on the PC (exact on phone logs, per its source) over 16 KITTI clips with the on40 gate everywhere; the steps move toward the phone configuration, but step 3 changes both the detector path and the lead selection [src: docs/reports/app/phone_gap_attribution_v28.md#L3-L13]. False warnings per minute, with precision and recall:

- Step 0, PC D1 on PNG, ByteTrack, GeoCorridor: 0.585 (0.743, 0.743).
- Step 1, PC D-d on PNG: 0.935 (0.744, 0.826), +0.35.
- Step 2, D-d on the phone's H.264 clips: 1.052 (0.724, 0.844), +0.12.
- Step 3, phone TFLite fp16 544×960 detections, ByteTrack, geo_hold: 1.403 (0.611, 0.827), +0.35.
- Step 4, phone with the SimpleTracker: 1.637 (0.583, 0.827), +0.23.
- Step 5, KITTI replay baseline lead, without the geo_hold change tested in amendment 25: 1.637 (0.510, 0.709), +0.00, with recall -0.12.

![Figure 5.3. False warnings per minute from the PC to the phone, steps 0 to 5 of attribution v28.](charts/fig_gap.png)


The v27 ladder, a different scorer, is in Appendix C; this chapter does not mix the two. The same weights on the phone give about 45 % more box jitter (fp16, preprocessing, YUV conversion), and phone and PC boxes have an IoU p50 of 0.857 [src: docs/reports/app/phone_gap_attribution_v28.md#L19-L30]. The fp16 export is lossless in mAP (Section 5.1) but not in box stability, and TTC depends on box height. The SimpleTracker has no motion model and gives 2.7 times more tracks. The PC-on-clip configuration of step 2 produced 1.052 false warnings per minute; this is a measured configuration, not a forecast for the app after two fixes. The ladder does not isolate the effect of TTC estimation error on false warnings: the v27 scorer reports a TTC MAE of 0.63 s on the phone against 1.40 s on the PC path (Appendix C), which does not show how TTC errors near the warning thresholds contribute to false warnings [src: docs/reports/app/pc_phone_ladder_v27.md#L33]. The lane part is close: the A73 has an ego lane on about 97 % of lane frames, and lane parity of the HTP student is 0.953 (Table 5.1).

The phone also shows the imminent tier (TTC at most 1.5 s) beside the advisory one (2.7 s). Both are a presentation of the lead level that the pipeline already computes and change no threshold or model. Its registered gate and result are in Section 4.4.

## 5.4 The app on the phone

Figure 5.4 shows the pipeline of Chapter 3 running as the Android prototype on the Galaxy A73. The recording replays the first 120 s of segment 20261004_082052 in real time with the default stack (D-d detector, lane student, v2m range, ekf_h TTC, on40 gate, geo_hold lead, S12 gate). The status bar displays the prototype's literal labels SAFE, UNKNOWN (no lead) and TOO_CLOSE; SAFE denotes an inactive warning, not a verified safe scene, and the interface should read NO ACTIVE WARNING instead. It also shows the speed, the range and the TTC; the boxes carry the class and the range, the lane boundaries are drawn over the road, and a banner appears at level 1 (yellow, TTC <= 2.7 s) and at level 2 (red, TTC <= 1.5 s). The footer of the screen states that the app is a research prototype and not a safety system, and that level 2 has not passed its gate (amendment 64, Section 4.4.3).

![Figure 5.4. What does the app show while it runs? Selected frames of a screen recording of the Android prototype replaying 120 s of segment 20261004_082052 (a demonstration chosen from the owner's labels, not measured data): (a) and (b) detections with no active warning (the prototype displays SAFE), (c) no lead, (d) level 1, "chu y xe truoc 1.7 s", (e) and (f) level 2, "dang gan xe truoc 1.3 s" and "0.6 s". The banner text is in Vietnamese. Faces and licence plates are blurred with EgoBlur.](media/fig_app_storyboard.jpg)

## 5.5 Limits

- One phone model and one clip for the frame-rate campaign. The first round F0-F9 ran on another day and PC with no room temperature logged [src: docs/reports/app/app_fps_v1.md#L44-L46].
- D-d trained on A73 fold A frames and the replay clip lies in fold A, so the phone runs on that clip show speed and stability, never accuracy [src: docs/reports/app/app_fps_protocol_v1.json#amendment_4.leakage].
- The first lane-event gate used a six-event reference and could not tell a good lane model from a bad one; later gates use a per-frame agreement score [src: docs/reports/app/app_fps_v1.md#L40-L43].
- The block of four consecutive 20-minute runs on the final default was not run, because the hot runs already fail.
- The OURS phone runs record the detector hash d830bc82... and the lane hash 71ff14e1..., not an app commit, so the app code of a run is not identified.
- The latency figures come from tools with different definitions; only numbers inside one table are comparable.
- The OURS-NAIVE comparison on six A73 segments used a fan for both arms (Section 5.2; amendment 74); LYNE_PHONE is a different pipeline run on the same segments.

In the registered cool-start replay, F13 (D-d on the GPU, the lane student on the HTP) averaged 12.17 processed frames/s in minutes 5 to 20 and 14.44 in minutes 0 to 5; it met T10 and missed T15. In separate hot runs outside that test the default averaged 9.80 and 5.17 frames/s over the whole run and lost the marginal real 560 s warning in both. Across six fan-cooled segment pairs the mean throughput was 13.50 FPS for OURS and 13.51 FPS for NAIVE; throughput equivalence was not tested. Across the tested KITTI ladder configurations the false-warning frame count rose from 0.585 to 1.637 per minute; the ladder changes detector weights, input encoding, runtime, lead selection and tracking, one step changes runtime and lead selection together, and it neither assigns the gap to the detector runtime nor measures a separate TTC-filter effect.
