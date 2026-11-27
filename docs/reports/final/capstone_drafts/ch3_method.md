# Chapter 3. System and method

The phone pipeline combines learned lane and vehicle detection with geometric and temporal rules for selecting a lead vehicle and issuing a warning. This chapter defines the shipped configuration and explains how training, warning evaluation and default-change decisions were conducted; results are in Chapters 4 and 5.

## 3.1 Problem and requirements

The task is to turn one forward camera stream into a timely, rare and correct collision warning on a mid-range phone, with no ground truth for the real drive.

The forward scene is observed through one camera: either live video from a windscreen-mounted Samsung Galaxy A73 (Snapdragon 778G, Adreno 642L GPU, Hexagon 770 HTP v68) or a recorded clip replayed in real time through the same code. The pipeline can also use ego speed and, for S12, GPS matched to an offline road table. The A73 evaluation drive has 15 segments of 1080p, 30 fps video (4.31 h) with a 1 Hz GPS log and an IMU log. Public data (KITTI tracking, CARLA, comma2k19) is replayed on the same path. Besides the image the pipeline may use the ego speed and, for one gate, the GPS position matched to an offline road table. No radar, LiDAR, vehicle bus or network is used at run time. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.a73_drive]

For every frame the system outputs up to four lane boundaries and the ego-lane pair; tracked boxes of seven road-user classes; a range Z to each ranged object; a time to collision (TTC) per track under constant relative velocity [ISO15623]; and one lead track in the ego path. The lead carries a warning level: 0 none, 1 Warning, 2 Critical. The report writes only "level 1" (visual, TTC ≤ 2.7 s) and "level 2" (audible, TTC ≤ 1.5 s); the app displays them as ADVISORY and IMMINENT. "False warnings" and "invalid onsets" are used interchangeably for onsets labelled invalid, and a "valid-threat onset" is an onset labelled valid with a threat developed; a neutral onset is one labelled valid with no threat developed. A nuisance flag marks valid but unnecessary warnings, in practice warnings on far, non-closing leads. A warning onset is a frame where the lead level rises from 0 to at least 1. A fall to 0 ends it, and a move from 1 to 2 is not a new level >= 1 onset; this report does not specify how repeated level-2 entries are counted in the audible rates or at which timestamp the audible label is assigned. Onsets, not frames, are the unit of every false-warning metric in Chapter 4. The driver sees the level as an alert tier: ADVISORY for level 1, IMMINENT for level 2, and an optional TAILGATE tier that is off by default. The tiers are presentation only; they change no threshold, model or logged metric. [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertTiers.kt:3-12]

Two relations carry the warning chain and are defined once in Section 3.2.5: range Z from the box height and a class height prior, and TTC from the growth of the box height alone. Range is not a direct input to the box-scale TTC estimate; range-dependent lead eligibility and warning gates (corridor, 40 m gate, closing-speed bound, S12) can nevertheless delay or suppress an onset, and range is displayed.

Four things make the problem hard. Compute and heat: every model shares one phone that throttles as it warms (Chapter 5). Mixed traffic: two-wheeler boxes are narrow, and in the CARLA oracle ladder their monocular range was biased by +73 % below 10 m, +39 % at 10-20 m and +30 % at 20-40 m. False warnings: oncoming vehicles across a median, vehicles in the next lane and far vehicles cause short TTC dips, and the shipped stack without the map gate (S0, Section 3.2) raised 26.2 invalid onsets per hour on the 11 A73 test segments. No ground truth: the drive has no range or TTC labels, so a person must judge each warning on video (Section 3.4). A 40 m range limit has a further cost: at a constant closing speed of 20.1 m/s an accurate 40 m gate would allow an onset no earlier than about 2.0 s before impact; the app uses estimated range, so this is not a bound on its observed warning lead time (Section 4.4). [src: docs/reports/app/research_framing_v1.md#L40]

Table 3.1 merges the requirements with the quantitative targets, which were written into the protocol before the runs that test them. They are requirements, not results, with one exception: A1 is a retrospective benchmark. The group first set A1 at 1 false onset per hour and, after the A73 results were known, replaced it with 17.2 per hour, the median of the nine other rows of Table 4.5.2 (similar systems run under the same protocol, including our PC pipeline). The decision rule, a Poisson 95 % upper bound below the target, is unchanged. Neither the original value nor the revised one is met, and A1 means the revised value in the rest of this report.

Table 3.1. Which requirements and registered targets must the system meet, and where is each tested?

| ID | Requirement or target | Value | Tested in |
|---|---|---|---|
| FR1 | Detect and track the seven classes in every processed frame | – | 4.2 |
| FR2 | Detect ego-lane boundaries; fall back to a geometric corridor when missing | – | 4.2 |
| FR3 | Estimate range and TTC per track; select one lead in the ego path | – | 4.2, 4.3 |
| FR4 | Raise a two-level warning on the lead from its TTC, with hysteresis | – | 4.4 |
| FR5 | Show the level as alert tiers without changing it | – | Chapter 5 |
| FR6 | Same code for live camera and recorded clip; every frame logged | – | 4.1 |
| FR7 | Every stage switchable by configuration, so a candidate runs against the default in one app | – | 4.3 |
| NFR1 | Real time: mean frame rate in minutes 5-20 (T10) and 0-5 (T15) of a 20 min run, 3 runs per variant | ≥ 10 Hz; ≥ 15 Hz | Chapter 5 |
| NFR2 | Fully on the device; the road table is an offline asset; no location leaves the phone | – | by design |
| NFR3 | Thermal: battery temperature in every measured run | ≤ 40 °C | Chapter 5 |
| NFR4 | PC-phone parity of each ported stage | within 0.001 on ≥ 99 % of rows | Chapter 5 |
| NFR5 | Reversibility: every default change is one commit with a stated rollback | – | 3.4 |
| G1 | Phone detector accuracy, BDD100K validation mAP50, seven classes | ≥ 0.5673 | 4.2 |
| G3 | A73 lane agreement with CLRNet-R18 | ≥ 0.90 | 4.2 |
| K1 | Phone KITTI false warnings | ≤ 1.0 /min | 4.2 |
| K2 | Phone KITTI FCW recall | ≥ 0.70 | 4.2 |
| K3 | Phone KITTI missed events | ≤ 2 / 10 | 4.2 |
| A1 | False FCW onsets on the A73 drive; claimed only if the Poisson 95 % upper bound is ≤ 17.2/h | ≤ 17.2 /h | 4.3 |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#targets]

## 3.2 The shipped pipeline

The shipped pipeline runs entirely on the phone: a GPU detector and an HTP lane model feed a chain of non-learned stages that ends in a warning level. Two names recur. S0 is the measured TTC stack (the v2m range estimate, the ekf_h TTC filter, the on40 gate that ignores leads beyond 40 m, and the geo_hold lead rule; Sections 3.2.5 to 3.2.7) that became the app default after every on-device test had used it. S12 is S0 plus the map gate and is the shipped system. In the external comparison (Section 4.5) it appears as OURS (its PC mirror replayed on the phone logs of the 11 test segments) and as PHONE_OURS (live phone runs on 6 segments); OURS_PC is not the shipped pipeline but the PC pipeline (the D-d detector run on the PC, ByteTrack and a fixed corridor lead). Figure 3.1 shows the data flow and Table 3.2 lists each stage with its PC counterpart. Six objects are easily confused: S0 (the stack without the map gate; 26.21 false onsets per hour, 11 segments, addendum 58), S12 (S0 plus the map gate, the shipped system; 24.20 per hour in the offline comparison recorded under amendment 59), OURS (S12 as the PC mirror fed with the phone logs of the 11 segments; 26.9 per hour, addendum 75a), PHONE_OURS (the live app on 6 segments; 28.9 per hour), OURS_PC (the PC pipeline; 19.1 per hour) and PHONE_NAIVE (a box-scale TTC baseline on the phone; 14.7 per hour). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_74.arms.OURS]

![Figure 3.1. On-device inference pipeline: which model runs on which compute unit, and where the gates sit on the warning path (the on40 gate ignores leads farther than 40 m).](charts/fig_d1_pipeline.png)

Source: drawn by code from the stage list of Table 3.2.

Table 3.2. What does each stage use on the phone and on the PC reference, and which decision set the phone default?

| Stage | Phone default (unit) | PC reference | Set by (amendment) |
|---|---|---|---|
| Input and clock | camera or real-time replay; times in seconds | recorded clip | – |
| Detector | D-d, YOLO11n 544×960 fp16 (GPU) | D1, YOLOv8s at 960 | 4 |
| Detector schedule | adaptive keyframes | – | 1, 3 |
| Lane model | UFLDv2 student, QDQ (HTP) | CLRNet-R18 ONNX | 1c, 13 |
| Lane schedule and cleaning | one run per about 3 m of travel; cleaner and smoother | – | 1d, 1g, 2, 3 |
| Thermal policy | frame-rate cap and lane rate fall with thermal status | – | 1e |
| Tracking | SimpleTracker, greedy IoU ≥ 0.3 | ByteTrack | 29, 34 (kept) |
| Range | v2m | FUc (v2m fused with a road-plane cue) | 6c, 6d, 16 |
| TTC and level | ekf_h with hysteresis | same filter, same thresholds | 6c, 6d, 16 |
| TTC gate | on40 | on40 in the comparisons of 23 and 27 | 5c, 6d, 16 |
| Lead | geo_hold | lane or geometric corridor | 26 |
| Onset gate | S12 | – | 59 |
| Alert tiers | ADVISORY, IMMINENT, TAILGATE off | – | prototype alerts |

Source: [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-46]

### 3.2.1 Frame timing, scheduling and thermal policy

Every time-based rule uses the frame's capture time (camera) or video time (replay) in seconds, never a frame count; an audit confirmed this for the hysteresis hold. The detector runs every third frame without a lead, every second frame with a lead in the corridor, and every frame when the lead TTC is at most 4.0 s or its range at most 15 m. With a lead, the scheduler targets at most 0.2 s between real detections; this is not a guarantee when the pipeline is throttled or cannot process frames fast enough. The bound comes from a KITTI frame-rate sweep: 5 Hz kept the FCW result, while 3.3 Hz gave no TTC because ekf_h drops a track after a 0.25 s gap. Frames in between carry the tracker's predicted boxes, and range and TTC are copied from the last real detection, so predicted boxes never feed the filters. The lane model runs once per about 3 m of travel (every 2 to 8 frames), because lane lines barely move in the image while driving along them. A thermal policy lowers the frame-rate cap and the lane rate as the thermal status rises; its effect is measured in Chapter 5. [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt:11-35]

### 3.2.2 Detector D-d (GPU)

D-d is a YOLO11n network exported to TFLite fp16 at 544×960 and run through the LiteRT GPU delegate with precision loss allowed and the sustained-speed preference. Section 3.3 gives its training. The replay clip of the frame-rate runs lies in D-d's training fold, so phone runs on that clip serve speed and stability only, never accuracy. The accuracy gate G1 is in Table 3.1. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_4.leakage]

### 3.2.3 Lane student (HTP)

The lane model is the UFLDv2 student of Section 3.3, quantised to QDQ with 16-bit activations and 8-bit per-channel weights, and run on the Hexagon HTP through the ONNX Runtime QNN provider with CPU fallback disabled. Its registered gate is a CULane validation F1 of at least 0.755368 and a phone parity of at least 0.95; the HTP export reached 0.7685 and 0.953, at a median latency of about 19 ms. Putting the lane on the HTP leaves the GPU to the detector, so the two models do not share one unit. Raw student lanes sometimes jump sideways onto the next line, so a cleaner (drops sideways excursions, keeps the longest consistent run) and a smoother (matching by mean |dx| ≤ 70 px, exponential average 0.5) act on the live lanes only; the parity gates score the raw output. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict]

### 3.2.4 Tracking

The phone tracks with SimpleTracker: greedy IoU association at a threshold of 0.3 and no motion model, the simplest member of the SORT family [Bewley2016]. The PC pipeline and the range and TTC study use ByteTrack [12]. The phone tracker is a known weak point: in the PC-to-phone attribution of Section 5.3 the tracker step adds 0.12 to 0.23 false warnings per minute on KITTI, depending on the detections. A ByteTrack-style tracker was ported and did not earn a place (Section 3.3), so the tracker stays simple. [src: docs/reports/app/phone_gap_attribution_v28.md#L22]

### 3.2.5 Range and TTC estimation

The shipped range estimator, V2-M, uses the tracked box height and a class-specific height prior, and the separate time-to-collision estimator uses changes in box height over time; the research variant FUc combines the size-based range with a road-plane estimate. Figure 3.2 shows the module, from box to warning level, and Table 3.3 lists the rungs of the ladder from which the shipped choices were selected; Section 4.2 scores them.

![Figure 3.2. Distance, TTC and warning module: how the size cue and the road-plane cue are fused into a range, why TTC from the box height bypasses the height prior, and where the rungs of Table 3.3 sit.](charts/fig_d5_distance_ttc.png)

Source: drawn by code from the stages of this section.

**Size cue.** For an object of class height H whose box is h pixels high, the pinhole model gives Z = f_y·H/h with vertical focal length f_y [2]. The shipped rung V2-M (v2m) fits H_near[class] against the distance to the nearest face of the 3D box instead of its centre. This corrects a reference error: KITTI's location Z points to the box centre, while the pinhole relation measures to the visible face. The fitted car height becomes 1.544 m against a true mean of 1.510 m; the other priors are truck 2.881 m, pedestrian 1.717 m and cyclist 1.761 m (also used for rider, motorcycle and bicycle), with bus using the truck prior. [src: apps/android/app/src/proto/assets/depth_ttc_v1.json#priors_m]

**Road-plane cue.** On a flat road the bottom row y of the box gives Z_g = f_y·H_cam/(y − y_horizon), with camera height H_cam and horizon row y_horizon. The cue needs no class height, but it is noisy for far, truncated or occluded boxes. FUc fuses the two cues in log space with inverse-variance weights, after an offset between them is calibrated per camera as the median log ratio over detections at least 25 px tall, without labels. FUc was added after the first validation run, so its validation score is optimistic. Two light learned heads, L1 on FUc and L2 camera-invariant, are research rungs fixed on KITTI before nuScenes was opened.

**TTC.** Under a constant closing speed the box height grows inversely with range, so TTC = 1/(d ln h/dt) [1], [2]. For a fixed track and box-height history, the raw box-scale TTC estimate does not use the class-height prior or the range estimator. Changing the range estimator can still change which track is selected, whether a TTC is emitted, and whether the warning gates allow an onset. LS-5 fits ln h by least squares over the last 5 frames. ekf_h is an extended Kalman filter on the state [ln scale, 1/TTC] with an exact constant-closing-speed transition and the box height as its only measurement; its noise model is σ_e = 1.5 px, σ_a = 10, NIS gate 9.0. A TTC is reported only after 5 track updates, with gaps of at most 0.25 s, an implied closing speed above 0.5 m/s and TTC ≤ 10 s. The level comes from a hysteresis on 1/TTC: Warning switches on at TTC ≤ 2.7 s and Critical at ≤ 1.5 s; they switch off only above 3.2 s and 1.8 s, and a lower level is not taken before the current one has lasted 0.5 s. The thresholds are a design choice, not taken from a standard. On the old KITTI development runs the app's original TTC had a mean absolute error of 30.7 s and FCW F1 0.12, against 0.43 s and 0.57 for ekf_h; the original TTC survives only as the NAIVE baseline of the external comparison, a simple monocular FCW in the spirit of [1]. T3 adds a second scale cue from KLT feature tracks inside the box and did not earn a place (Section 3.3). [src: apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.kf]

Table 3.3. Which rungs of the distance and TTC ladder exist, and what does each change?

| Rung | What changes | Where it is scored |
|---|---|---|
| B1 (distance) | textbook class heights in Z = f_y·H/h (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m) | Table 4.2.4, KITTI Object and nuScenes columns |
| B2 (DisNet-style, unscored) | perceptron on inverse box height, width and diagonal with class-size inputs supplied from the ground-truth class | no score is reported in Table 4.2.4; not a quantitative comparator |
| V2 | effective height per class, H_eff = median(Z·h/f) on the training day | Table 4.2.4 (value not recorded in the registered sources) |
| V2-M (shipped as v2m) | heights fitted to the nearest-face distance Z_near | Table 4.2.4 phone replay and nuScenes; gate in Table 4.2.6 |
| FUc | V2-M fused with the road-plane cue in log space | Table 4.2.4; gate in Table 4.2.6 |
| L1, L2 (research) | residual head on FUc; camera-invariant head on the width rung | Table 4.2.4, KITTI Object and nuScenes columns |
| LS-5 (TTC) | least-squares slope of ln h over 5 frames | Table 4.2.4 phone replay and nuScenes |
| EKF-h (shipped as ekf_h) | extended Kalman filter on [ln scale, 1/TTC] with hysteresis | Table 4.2.4; gate in Table 4.2.6 |
| T3 (research) | EKF-h plus a KLT scale cue inside the box | Table 4.2.4; gate in Table 4.2.6 |

Source: [src: offrepo:report_1117#L398-L411]; the estimators are detailed in Appendix C.

### 3.2.6 TTC gate on40

The on40 gate sets the frame's level to 0 when the lead range is unknown or above 40 m, or when the implied closing speed (range/TTC) exceeds 25 m/s. The argument: no same-direction lead closes faster than 25 m/s on these roads, while oncoming traffic beyond the median does. The trigger was a phone variant that raised 6 to 10 false onsets per run on targets at 52 to 60 m. On the same 16 phone KITTI clips, the gate lowered false warnings from 2.69 to 1.64 per minute at an unchanged recall of 0.709. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_16.finding]

### 3.2.7 Lead selection: geo_hold

The lead is the nearest ranged road user inside the ego-lane polygon built from the two ego boundaries. Without an ego lane a flat-road geometric corridor takes over, in the spirit of [Hoiem2006]: the lateral offset at the box's bottom centre, X = (u − c_x)·(f_y/f_x)·H_cam/(y − y_horizon), must satisfy |X| ≤ 1.75 m (both focal lengths in the selector's image coordinates; dropping f_y/f_x assumes f_x = f_y). On the A73 the ego lane exists on about 97 % of lane frames, so the fallback acts on about 3 % of frames. geo_hold adds a hold: the last lead is kept for up to 2.0 s when the selector finds nothing, and without an ego lane a held lead is released once |X| exceeds 1.5 times the half lane width. geo_hold became the default after an ABBA test passed every registered gate (lead agreement with the PC 0.766 to 0.797, lead TTC error 0.978 to 0.890 s, real onsets 2 of 2 in both arms, no false onsets) and the A/B video was approved by the authors. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_26.result]

### 3.2.8 Map gate S12

For collinear motion with exact speeds, a lead moving in the ego direction cannot close faster than the ego vehicle travels. S12 uses an estimated closing speed above ego speed plus a margin as a heuristic, not as proof of opposite-direction travel. S12 blocks a new lead onset on a divided road when the lead closes faster than the ego vehicle drives. From the lead's rows over the last 1.0 s (at least 3), the closing speed is the negated least-squares slope of range and v_lat the slope of the calibrated lateral position. The onset is blocked when the road is divided, the closing speed exceeds v_ego + m and |v_lat| < 0.5 m/s, with m = 2 m/s. An unknown ego speed, a missing GPS fix or an undivided road never blocks. "Divided" comes from an offline OpenStreetMap table of the driven area: a GPS fix is matched to the nearest way within 15 m whose direction is within 30° of the bearing, and the road counts as divided when that way is one-way (or a dual carriageway) and another one-way runs within 40 m in a direction more than 150° away. On a road classified as divided, S12 uses estimated closing and lateral speed to flag a possible opposite-carriageway track. It does not identify the selected vehicle's carriageway or verify that it is outside the ego path. The gate acts after the level is computed and only at the onset. The Kotlin port matched its Python mirror on 246 of 246 gate decisions. Section 4.3.4 reports its selection and how it became the default. [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S12Gate.kt:77-91]

## 3.3 Models and training lineage

Both phone models are students of larger teachers trained on public data and adapted to the A73 with explicit leakage rules. Figure 3.3 shows the lineage; Table 3.4 gives what each model costs.

![Figure 3.3. Model lineage: which data and which teacher produced each model in the shipped pipeline, and where a step failed.](charts/fig_d2_lineage.png)

Source: drawn by code from the training records cited in this section.

Table 3.4. What does each model in the shipped pipeline cost on the phone, against its teacher?

| Model | Role and unit | Parameters | GFLOPs | Median latency (ms) |
|---|---|---|---|---|
| D-d (YOLO11n, 544×960 fp16) | phone detector, GPU | 2,591,790 | 8.3 | 28.5 (model call, A73) |
| D1 (YOLOv8s, 960) | detector teacher, PC | 11,139,470 | 64.49 | 7.03 (forward pass, PC) |
| UFLDv2 student (QDQ 16/8 bit) | phone lane model, HTP | – | – | 19.0 (A73, on battery) |
| CLRNet-R18 | lane teacher, phone CPU | – | – | 378 to 403 (A73, fp32) |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2.detector_yolo11n_544x960_p50_ms; offrepo:report_1117]

**Lane: teacher and student.** CLRNet [6] with a ResNet-18 backbone [19] is the teacher; run on the phone CPU it needs about 0.4 s per frame, so the phone uses a student. The UFLDv2-style student [Qin2022] is a ResNet-18 (ImageNet initialisation) with a 1×1 reduction and a fully connected head that outputs, for 4 lanes and the 72 CLRNet prior rows, a location over 100 grid cells and an existence flag. Training has two stages on CULane: ground truth first, then a distillation term towards the teacher's lane positions computed on all 88,880 training images. The domain fine-tune D2 repairs a failure of the first A73 fine-tune, which dropped the near lane when it was occluded. The cause was that CLRNet pseudo-labels lack an ego lane on 41.5 % of the 1-5 m/s frames and 31.6 % of the 5-10 m/s frames, and these were taught as hard negatives. D2 keeps the same 6,142 pool frames but masks uncertain pseudo-label slots and mixes in twice as many CULane frames, with three seeds. The registered rule picked seed 17 (clip lane agreement 0.9201, CULane validation F1 0.7707, 7 of 7 offline gates); the phone ABBA passed and the owner approved the video. No A73 evaluation frame was trained on. Training hyperparameters are in Appendix C. [src: docs/reports/app/lane_stability_methods.md#L445]

**Detector chain D1, D4, D-b, D-d.** D1 is the PC detector: YOLOv8s fine-tuned at 960 with repeat-factor sampling [18] on BDD100K, and the teacher of the phone models. D4 fine-tunes D1 on the 597 human-labelled A73 frames plus automatic labels with an ignore mask; under its registered rule it was not accepted, because the interval of the gain in one fold contained zero. D-b is a YOLO11n student trained on BDD100K only, and it passed the phone accuracy gate G1 (scored with the TFLite scorer: 0.5748; the 0.5629 below comes from a different script); its mAP50 is 0.0444 below D1 under one scoring script (0.6073 to 0.5629, interval [−0.0641, −0.0247]). D-d is the D-b recipe plus the human-labelled A73 fold A frames repeated ten times. It replaced D-b as default after it passed its keep-BDD, A73-gain, parity and phone gates. Its accuracy on Vietnamese roads is therefore measured on fold B only. The report gives no crosswalk from the detector's training frames (fold A) to the 11 warning-evaluation segments, so the fold B result does not show that the warning evaluation excludes detector-training footage. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_4.detector_default]

**Negative results kept.** Three design choices were tested and rejected, and each stays in the record. First, BoT-SORT [Aharon2022] scored a report IDF1 of 0.7117 at detector input 960 against 0.7068 for ByteTrack at 640 on KITTI (a comparison of configurations, not of trackers alone), at 22.1 ms against 7.2 ms per frame on a laptop CPU. The cheaper ByteTrack was kept for the PC pipeline, and a ByteTrack-style tracker ported to the phone lost the labelled real onset in both ABBA runs, with frame rate confounded by heat. Second, a depth candidate from the team's later study beat v2m on the PC, but on the phone its AbsRel interval crossed zero and false warnings rose from 2.69 to 2.92 per minute, so v2m stays. Third, a TTC filter that adds a second scale cue from KLT feature tracks inside the box was a NO-GO under on40. [src: docs/reports/object/FA26AI71_Object_Report.md#L143]

## 3.4 Evaluation method

The warning stages were selected one change at a time under a registered protocol, and six instruments make each selection auditable. Table 3.5 lists them; Figure 3.4 shows the path a candidate takes and where it can be stopped.

![Figure 3.4. Evaluation protocol: from registration through offline selection and on-device test to a default change, with the stop point at each step.](charts/fig_d4_protocol.png)

Source: drawn by code from the protocol rules described in this section.

Table 3.5. Which instrument answers which question about a candidate?

| Instrument | Question it answers | Unit of analysis | Used in |
|---|---|---|---|
| Pre-registration and gates | Was the rule fixed before the number existed? | one amendment | all of Chapter 4 |
| IVBSS owner labels | Was this warning valid? | one onset | 4.3, 4.5 |
| Leave-one-segment-out (LOSO) | Does a tuned candidate hold on a segment it was not tuned on? | one segment | 4.3 |
| ABBA | Does the ported candidate behave the same on the device? | one 20 min run | 4.3, Chapter 5 |
| Paired bootstrap, Poisson and Wilson intervals | Is the difference larger than noise? | one segment | 4.3, 4.5 |
| Tier A and tier B | Whose perception, and whose warning rule, drives the result? | one system | 4.5 |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.registered]

**Pre-registration and gates.** The team used a self-maintained, version-controlled protocol file to record candidate changes, data, metrics, gates and decision rules, generally before the corresponding run. Decisions made after results were inspected are identified as post hoc. The commit history records the order of the entries but does not independently attest their dates. A candidate differs from the current default in one stage, and a default change is a separate commit with a stated rollback. Gates and rules changed after a result was seen in at least five disclosed places: the S12 default override (amendment 59), the reworded latency guard of the detector gate, the seven-class AP7 scoring, the CARLA R30 gate and capture fix, and addendum 75h; each is marked post-hoc where it occurs in the text, and Appendix A lists those that are protocol entries. A rule corrected after a mistake was itself registered before the affected numbers were read. Amendments are the numbered keys of the protocol file; Appendix A lists them. [src: docs/reports/app/app_fps_protocol_v1.json#targets.rule]

**IVBSS owner labels.** In this report "the owner" is the project owner, who is the first labeller and the final decider on every label. The drive has no range or TTC ground truth, so every onset is labelled on the forward video (±5 s) under the definition of the IVBSS light-vehicle field test [IVBSS-FOT]. The path criterion concerns the vehicle selected by the warning: an onset is valid if that vehicle is in the host's actual or intended forward path at warning time, and invalid if the selected vehicle is outside that path or the alert is spurious. In the external comparison a time-matched label can be transferred without verifying that it refers to the same selected vehicle (Section 4.5.1). A second flag records the labeller's judgement from the onset clip that a threat developed; this report does not specify a reproducible decision rule for that judgement, and the two labellers applied it differently. An optional nuisance flag marks warnings judged valid but unnecessary and feeds secondary metrics only. The owner is the final labeller. New onsets of candidate systems appear on a page without the system name, in shuffled order. An onset with no label in the matching window counts as invalid (pessimistic) and also as neutral (optimistic). A second person labelled clusters 501 to 984 of the 984 merged onset clusters of the external comparison, and the owner reviewed them. The owner's review concurs with the second labeller on the label (Cohen's kappa [29] 0.990 over 484 clusters; review concordance, not independent agreement) but not on whether a threat developed (kappa 0.070), so every metric that uses the threat flag depends on who assigns it. Earlier labels are single-annotator. The split was fixed in advance: 4 development segments used for tuning and 11 test segments of 2.98 h, on which S0 has 78 invalid and 87 valid-threat onsets. [src: docs/reports/final_RP_data/a75_labels/agreement_75f.json#agreement_owner_review_vs_labeller2_0501_0984.label]

**Leave-one-segment-out.** The 11 test segments were labelled and seen, so a candidate with a parameter grid cannot be tuned and scored on them. In LOSO, each of the 11 folds picks the grid point on 10 segments by the gate score and evaluates it on the held-out segment; held-out counts are summed. The score is the invalid onsets removed minus 10 times the valid threats lost. It must be positive, and no held-out segment may lose two or more valid threats. This criterion allows a loss; S12 happened to lose none of the 87 valid-threat onsets of S0. For S12 each fold held out a segment for the margin only, so the pooled result does not test the selected gate or its fixed parameters. LOSO is stronger than development selection but weaker than a fresh test set, and about 3 h of driving gives wide intervals. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_59.gate]

**ABBA on the device.** An offline replay does not prove that the Kotlin port behaves like its Python mirror under real timing, heat and battery. A candidate that passes offline is therefore ported behind a switch (default off), checked for parity, and run in the order A1, B1, B2, A2 (A the default, B the candidate), 20 min each on the same clip, on battery, after cooling to thermal status NONE. The order balances slow drifts across the arms. B must pass the thermal limit of Table 3.1 and show real onsets ≥ A, false onsets ≤ A, lead TTC error ≤ A + 0.10 s, lead agreement with the PC ≥ A − 0.02, object recall × precision ≥ A − 0.01, lane G4 ≤ A and lane G3 ≥ A − 0.02. A default change also needs the owner's approval of an A/B video. Four runs on one clip cannot resolve an effect below the run-to-run variation of the live app: two A runs gave 4 and 11 false onsets. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_26.gate_B_vs_A]

**Paired bootstrap, Poisson and Wilson intervals.** We report paired 95 % percentile bootstrap intervals from 10,000 segment resamples [27]; the procedure treats segments as exchangeable resampling units and does not account for dependence between segments of the same drive or for selection on those segments, so the intervals describe within-drive contrasts, not uncertainty across independent drives. Segments are resampling units from one drive, so the intervals do not quantify between-drive variation, and a percentile bootstrap over 6 or 11 segments is coarse. Where reported, exact Poisson intervals use an onset count and its exposure and Wilson intervals use a binomial model for an onset proportion (the phone block of Table 4.5.2 has no Poisson interval); clustering can make either onset-level interval too narrow, so both are descriptive. Alarm positive predictive value, valid/(valid + invalid) after Parasuraman et al. [Parasuraman1997], carries a Wilson 95 % interval [30]. The claims rule applies to the whole thesis: a difference is claimed only when the bootstrap interval (10,000 resamples, seed 74 or 75 by comparison) excludes 0 under both the pessimistic and the optimistic counting; otherwise the result is "no measurable difference". An interval bound within 1.5 per hour of 0 is called borderline (a descriptive label added in writing, not part of the registered rule). The two-counting rule checks sensitivity to unlabelled onsets; it does not adjust for multiple comparisons or for candidate selection, so contrasts that meet it are unadjusted, exploratory findings and results outside it are descriptive. [src: docs/reports/app/app_fps_protocol_v1.json#amendment_74.claims_rule]

**Tier A and tier B.** The shipped pipeline is compared with open-source systems (openpilot, flowpilot, Vehicle-CV-ADAS, Lyne-ADAS, open-adas, self-driving-ish). One score would mix two questions: whose perception and range are more accurate, and whose warning rule suits these roads. The comparison uses two tiers where the available components permit them. Tier A evaluates project-specific warning rules in our replay setup; some rules are reimplemented, and OADAS uses our detector. In tier B its detections and range feed our corridor, nearest-lead, on40 and ekf_h rule; this standardises lead selection and much of the warning logic but does not fully isolate perception and range. The rows draw on the same source recordings and calibration files, with differences in processing rate and scored coverage; the other projects were not tuned on these segments, whereas OURS was adapted using data from the A73 drive. Home advantages are disclosed: Lyne-ADAS is trained on Indian roads, and openpilot and flowpilot were developed on comma-fleet data (comma2k19 is of that kind; its use in their training is not verified). [src: docs/reports/app/app_fps_protocol_v1.json#amendment_75.tiers]

## 3.5 Design limits

The design keeps limits that the evaluation cannot remove, and they are stated before the results. All evidence comes from one phone, one driver, one city and one drive day, in daylight (the object pack adds second-dashcam frames, some dark); conclusions do not extend to night, rain, other phones or other cities. No new drive was recorded for the thesis, and LOSO selects on segments that have been seen, so no future hold-out exists. Detector D-d is a single-seed model (seed 17). The threat flag depends on the labeller (Section 3.4), so threat-based metrics carry that dependence. The phone runs record model hashes (detector d830bc82..., lane 71ff14e1...) but not an app commit, so the app code of a run is not identified. [src: docs/reports/app/research_framing_v1.md#L78-L79]

Two design properties limit what S12 and the 40 m gate can do. S12 needs the offline OpenStreetMap table: outside the Ho Chi Minh City area, or without GPS, it never blocks. The gate can delay warning eligibility at high closing speeds (Sections 3.1 and 4.4.1). The system is a research prototype; it does not control the vehicle and has not been validated as a safety device. [src: apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:40-45]

## 3.6 Data protection and ethics

The drive was recorded by the authors: the driver is a member of the project group and agreed to the recording, and no data on passengers were collected. The second dashcam that supplies 197 object frames is the group's own device, and its video is not shared outside the group. Other road users did not consent and cannot be asked. Raw video is stored in the group's private Google Drive. Frames sent to language-model agents and frames reproduced in the thesis were processed with EgoBlur [31] (4,301 faces and 13,110 plates were blurred in the labelling pack). The audit of 50 frames did not estimate the recall of the blur, so residual identifiers may remain; this is a limit, not a guarantee. The frames that language-model agents judged (Section 4.1, GT4) were blurred in the same way before they were sent; which language-model service received them, and under which data terms, is not recorded in the sources.

GPS and IMU logs were used for ego speed, one IMU path experiment (amendment 47) and the match of the drive to the offline OpenStreetMap table of divided roads; no coordinates are published. The raw videos are stored in the group's private Google Drive, with access restricted to the authors and the supervisor, and the group plans to delete those copies after grading; the report does not document retention or deletion for GPS and IMU logs, derived files, backups or copies held by external services. No ethics review was sought, and no applicable university policy or formal exemption determination is cited. Appendix E describes the reproduction artifacts of this report; no versioned release URL or licence is specified, weights are available only on request and raw video is not public. With the corresponding tables and scorer a reader could recompute the reported scores but not independently relabel the footage, and exact phone reruns or model retraining are not established without the run-specific app build, runtime and configuration versions, the S12 map extract and complete training records. Re-scoring released onset tables is distinct from reproducing the labels or rerunning the pipeline on the recordings. It publishes no raw video and no frames other than the blurred frames of Figures 1.2 and 5.4. The system is a research prototype and makes no safety claim (Section 3.5).

## 3.7 Summary

The shipped system is one GPU detector, one HTP lane student and five non-learned stages (v2m, ekf_h, on40, geo_hold, S12). Only geo_hold became a default by a passed gate; v2m, ekf_h and on40 became defaults because every on-device test had used them (no verdict is recorded for amendments 14 to 16), and S12 by an author override after a failed ABBA run (Section 4.3.4). The registration is a self-maintained file in the project repository, its commit history records the order of the entries, but the dates are not independently attested. The real-road evaluation used segments from one drive, with no independent drive held out for confirmation, and the run logs identify the model files by hash but not the app build (Section 3.5).
