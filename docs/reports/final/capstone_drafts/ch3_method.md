# Chapter 3. Analysis and System Design

This chapter states the problem, the requirements and the design of the system that was finally shipped on the phone. Section 3.1
formulates the problem. Section 3.2 lists the requirements, including the quantitative targets that were registered before any
measurement. Section 3.3 walks through the end-to-end pipeline stage by stage: for every stage it names the default choice, the
protocol amendment that selected it, and the code that implements it. Section 3.4 describes the models (lane, object, tracking,
distance, TTC). Section 3.5 describes the research method used for the warning work: pre-registration, owner labels, leave-one-segment-out
selection, ABBA tests on the device, paired segment bootstrap and the two-tier idea for the external comparison. Results are left to
Chapter 4, and the on-device optimisation and measurement to Chapter 5.

A note on names. The warning work was run as one long registered protocol, `app_fps_protocol_v1.json`, extended by numbered
amendments [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#registered_utc]. "Amendment N" in this chapter always refers to
the key `amendment_N` of that file. Candidate systems are named as in the protocol (S0, S12, F13, D-d, ...); each name is defined on
first use and collected in the glossary.

## 3.1 Problem formulation

### 3.1.1 Inputs

The system has one sensor: a single forward-facing camera. Two input sources are supported.

- **Live phone camera.** The prototype app runs on a Samsung Galaxy A73 (SM-A736B, Snapdragon 778G SM7325 with an Adreno 642L GPU and a
  Hexagon 770 HTP v68) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#goal] mounted behind the windscreen.
- **Recorded dash-camera video.** For measurement the same app replays a recorded clip in real time ("headless realtime replay")
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#run_conditions.clip]. The A73 evaluation drive consists of 15 LaneTeach
  segments recorded at 1920×1080, 30 fps, H.264, 4.31 h in total, each with a 1 Hz GPS log, an IMU log at about 50 Hz and the camera
  metadata [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.a73_drive]. Public data (KITTI tracking
  sequences, CARLA captures, comma2k19) is replayed through the same path for scoring.

Besides the image, the pipeline may use the ego speed (GPS, or a simulated speed in demos) and, for one gate (S12, Section 3.3.10), the
GPS position matched against an offline road table. No radar, LiDAR or vehicle bus signal is used at run time.

### 3.1.2 Outputs

For every processed frame the system produces:

1. **Lanes**: up to four lane boundaries as polylines in image coordinates, and the left and right boundary of the ego lane when both
   exist.
2. **Objects**: tracked boxes of seven road-user classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle) with a track id
   [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadSelector.kt:49-51].
3. **Distance**: a range Z in metres to the near face of each ranged object.
4. **TTC**: a time-to-collision estimate per track, defined under a constant relative velocity as in ISO 15623 [ISO15623].
5. **Lead**: one track chosen as the vehicle ahead in the ego path.
6. **Warning level** of the lead: 0 Safe, 1 Warning, 2 Critical
   [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/TtcFilters.kt:15-31].
7. **Alert tier** shown and sounded to the driver: ADVISORY for level 1, IMMINENT for level 2, and an optional TAILGATE tier
   [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertTiers.kt:11-12].

Every run also writes logs (`run.json`, `metrics.csv`, `tracks.csv`, `events.csv`, `thermal.csv`) that the evaluation scripts read on the PC
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L496]. A
warning *onset* is a frame where the lead level rises from 0 to at least 1; a fall back to 0 ends it
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/WarningEvents.kt:27-43]. Onsets, not frames, are the unit of
the false-warning metrics in Chapter 4.

### 3.1.3 The core relations

Two geometric relations carry the whole warning chain.

**Range from box height.** For an object of real height H (a prior per class) whose box is h pixels high in an image with vertical focal
length f_y, the pinhole model gives Z = f_y·H/h [2]. The project's version of this, V2-M (`v2m`), fits H against the distance to the
nearest face of the 3D box (Section 3.4.5).

**TTC from box scale.** Under constant closing speed, the box height grows as the inverse of the range, so TTC = 1 / (d ln h / dt). The
class prior H cancels out: the TTC does not depend on the distance estimate [1], [2]. The system uses the range only to decide which
objects matter (corridor, 40 m gate, closing-speed bound, S12) and to display it; the warning time comes from the change of scale.

The decision rule is then a threshold on TTC with hysteresis: Warning when TTC ≤ 2.7 s, Critical when TTC ≤ 1.5 s
[src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.warn_s] [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.critical_s]. The thresholds are a design choice of the team, not taken from a standard
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L520].

### 3.1.4 What makes the problem hard

- **Compute and heat.** All models run on a mid-range phone. The phone throttles when it heats up, and the frame rate falls with it
  (Chapter 5).
- **Mixed traffic.** Vietnamese roads have many two-wheelers. A narrow two-wheeler box gives a biased monocular range: the CARLA oracle
  ladder of amendment 72 measured +73 % below 10 m, +39 % at 10-20 m and +30 % at 20-40 m for two-wheelers
  [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L40].
- **False warnings.** Oncoming vehicles across a median, vehicles in the next lane and far vehicles produce short TTC dips. On the 11 A73
  test segments the shipped stack before S12 raised 26.2 invalid onsets per hour
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.context].
- **No ground truth on the real drive.** The A73 drive has no range or TTC labels. Warnings on it can only be judged by a person who
  watches the video (Section 3.5.2).

## 3.2 Requirements

### 3.2.1 Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Detect and track the seven road-user classes in every processed frame. |
| FR2 | Detect the ego-lane boundaries; when they are missing, fall back to a geometric corridor. |
| FR3 | Estimate range and TTC per track, and select one lead in the ego path. |
| FR4 | Raise a two-level warning on the lead (Warning, Critical) from its TTC, with hysteresis. |
| FR5 | Present the level as visual and audible alert tiers, without changing the level itself. |
| FR6 | Run from the live camera and from a recorded clip with the same code, and log every frame for offline scoring. |
| FR7 | Allow every stage to be switched by configuration (intent extras or the settings dialog), so that a candidate can be tested against the default in the same APK. |

FR7 follows from the interface design of the 17/11 report: each stage is a Kotlin class behind a small interface, and the run
configuration is chosen on a start screen or passed as intent extras for headless runs
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L496].

### 3.2.2 Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| NFR1 | Real time on the phone: mean frame rate ≥ 10 Hz over minutes 5-20 of a 20-min run (T10), ≥ 15 Hz over minutes 0-5 (T15) | `targets.T10` / `targets.T15`, 3 runs of 1200 s per variant [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets] |
| NFR2 | Fully on the device: no network at run time; the OSM road table is an offline asset and no location leaves the phone | [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.S12_osm_divided] |
| NFR3 | Thermal: battery temperature ≤ 40 °C in every measured run | ABBA gate (1) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.step7_abba_gate.rule] |
| NFR4 | PC-phone parity: a phone stage reproduces its Python reference within a registered tolerance | e.g. range and TTC within 0.001 (relative / s) on ≥ 99 % of rows [src: E:/wt_app_test/docs/reports/app/depth_ttc_parity_v1.json#tolerance] |
| NFR5 | Privacy: images are processed locally; dataset and A73 images are not published | Section 7 of the 17/11 report [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L463-L470] |
| NFR6 | Reversibility: every default change is one commit with a stated rollback | `AppDefaults.kt` comments [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-46] |

### 3.2.3 Registered quantitative targets

The targets below were written into the protocol or the KPI sheet before the runs that test them. They are requirements, not results;
the values reached are in Chapters 4 and 5.

| Target | Value | Source |
|---|---|---|
| A73 frame rate, minutes 5-20 (T10) | ≥ 10 Hz | [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets.T10] |
| A73 frame rate, minutes 0-5 (T15) | ≥ 15 Hz | [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets.T15] |
| Phone detector accuracy floor (G1) | BDD100K val mAP50 (7 classes) ≥ 0.5673 | [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_35.offline_gate] |
| Phone KITTI false warnings | ≤ 1.0 /min | [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L28] |
| Phone KITTI FCW recall | ≥ 0.70 | [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L29] |
| Phone KITTI missed events | ≤ 2 / 10 | [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L30] |
| A73 lane agreement with CLRNet-R18 (G3) | ≥ 0.90 | [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L34] |
| A73 false FCW onsets on the real drive | ≤ 1 per hour, claimed only if the Poisson 95 % upper bound ≤ 1/h | [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.tier2_protocol.target] |

The protocol states the rule that binds all of them: "targets are reported PASS / FAIL; gates are never relaxed to reach a target"
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets.rule].

## 3.3 End-to-end pipeline

Figure 3.1 shows the shipped pipeline. Table 3.1 lists every stage with its default, the amendment that chose it and the code.

![Figure 3.1. The shipped AdasTest pipeline on the Galaxy A73: data flow, compute units and the gates on the warning path.](charts/fig_pipeline_architecture.png)

*Figure 3.1. The shipped pipeline (interactive default). Solid arrows carry per-frame data; dashed arrows carry state between frames.
Drawn by code; node and edge list in `frag/sys_figures.md`.*

**Table 3.1. Pipeline stages, defaults and the decision that set each default.**

| # | Stage | Default (interactive app) | Chosen by | Code |
|---|---|---|---|---|
| 1 | Input | live camera, or real-time replay of a clip | — | `VideoReplay.kt`, `ProtoActivity.kt` |
| 2 | Detector | D-d, YOLO11n 544×960 TFLite fp16 on the GPU (`544x960_fp16_dd`) | a73_adapt_v1 winner; detector default with the F16 decision (amendment 4) | `AppDefaults.kt:16-17`, `TfliteYoloDetector.kt` |
| 3 | Detector schedule | `adaptive` keyframes | amendment 1 (F7), default since amendment 3 (F13) | `AppDefaults.kt:13`, `DetSchedule.kt:10-36` |
| 4 | Lane model | UFLDv2 student `ufldv2s800_a13d2_htp` on the Hexagon HTP | amendment 1c (HTP GO), amendment 13 (D2) | `AppDefaults.kt:9-11`, `QnnLaneRuntime.kt` |
| 5 | Lane schedule and post-processing | lane every ~3 m of travel; LaneCleaner + LaneSmoother v2 | amendments 1d, 1g, 2, 3 | `AppDefaults.kt:14-15`, `LaneSchedule.kt:16-28` |
| 6 | Thermal policy | `app_v9` | amendment 1e (F12) | `AppDefaults.kt:12`, `ThermalPolicy.kt:92-96` |
| 7 | Tracking | SimpleTracker (greedy IoU ≥ 0.3) | kept after amendments 29 and 34 | `FpsConfig.kt:81`, `SimpleTracker.kt:18-19` |
| 8 | Range | V2-M (`v2m`) | amendments 6c / 6d, default by amendment 16 | `AppDefaults.kt:29`, `depth/RangeEstimators.kt:26-29` |
| 9 | TTC | EKF-h (`ekf_h`) + hysteresis | amendments 6c / 6d, default by amendment 16 | `AppDefaults.kt:30`, `depth/TtcFilters.kt:73-194` |
| 10 | TTC gate | `on40` | amendments 5c, 6d, default by amendment 16 | `AppDefaults.kt:31`, `TtcGate.kt:10-80` |
| 11 | Lead selection | `geo_hold` | amendment 26 (ABBA G7 PASS) | `AppDefaults.kt:38`, `LeadSelector.kt`, `LeadHold.kt`, `AdasPipeline.kt:716-746` |
| 12 | Onset gate | S12 (OSM divided road, m = 2) | amendment 59 (LOSO PASS; owner decision with ABBA FAIL disclosed) | `AppDefaults.kt:46`, `S12Gate.kt`, `OsmRoadIndex.kt` |
| 13 | Warning level and onsets | lead level 0/1/2; onset = rise from 0 | amendment 5 (EV), 6d fix | `WarningEvents.kt:17-97` |
| 14 | Alert tiers and sound | ADVISORY / IMMINENT (+ TAILGATE off) | `prototype_v2_alerts` + addenda a, b | `AlertTiers.kt`, `AlertSounds.kt`, `TailgateTier.kt` |

Source: code paths under `E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/`; decisions
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_4.detector_default] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_16.default_change] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.default_change] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.default_change_s12].

The 17/11 report described the phone default as configuration F13, with detector D-b, the app's own size-prior range and a fixed corridor
<!--changed: 1117=F13 with D-b, size-prior range, fixed corridor |X| <= 1.75 m; why=amendments 4, 16, 26, 59 changed the interactive default-->
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L485-L491].
F13 is still the base of the FPS settings (schedule, lane spacing, smoother, thermal policy), but the warning path has changed since. In
the rest of this thesis:

- **S0** is the measured TTC stack (range v2m, TTC ekf_h, gate on40) made the interactive default by amendment 16
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_16.default_change], plus the geo_hold lead from amendment 26
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.default_change]. S0 is the baseline of amendments 58-64.
- **S12** is S0 plus the S12 onset gate. S12 is the shipped system, called OURS in the external comparison
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.arms.OURS].

The same defaults are collected in one Kotlin object, `AppDefaults`, so that "the app opened without extras" runs exactly the measured
stack [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:48-58]. This was itself a finding:
before amendment 16 the interactive app still used range `app` / TTC `app` while every ABBA since amendment 9 had measured the
v2m / ekf_h / on40 stack [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_16.finding].

### 3.3.1 Input and frame timing

A frame carries its capture time (camera) or its video time (replay). Every time-based rule below (hysteresis hold, TTC history span,
S12 window, alert gaps) uses this clock in seconds, not a frame count. An audit in amendment 37 confirmed that the hysteresis hold is in
seconds [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.audit.hysteresis]. In replay, the decoder converts frame
N+1 while frame N is processed, with one latest-frame slot (lever L2 `replay_pipeline`)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#levers.L2_replay_pipeline].

### 3.3.2 Detector D-d on the GPU

The detector is **D-d**: a YOLO11n model (seed 17) trained on the BDD100K repeat-factor pack plus the human-labelled A73 fold A frames
repeated ×10, then exported to TFLite fp16 at 544×960 [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#Results].
It runs through the LiteRT GPU delegate with precision loss allowed and the sustained-speed preference
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TfliteYoloDetector.kt:52-56]. It replaced D-b (the same
architecture without the A73 frames) as the detector default with the F16 decision of amendment 4, after a73_adapt_v1 passed its
keep-BDD, A73-gain, parity and phone gates [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_4.detector_default].
Because the replay clip of the FPS runs (session 20261004_130656) is in D-d's fold A, phone runs on that clip are used for speed and
stability only, never for accuracy [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_4.leakage].

### 3.3.3 Lane student on the HTP

The lane model is a UFLDv2-style row-anchor student [Qin2022] distilled from CLRNet-R18 (Section 3.4.1), quantised to QDQ with 16-bit
activations and 8-bit per-channel weights and run on the Hexagon HTP through the ONNX Runtime QNN execution provider [22], with CPU
fallback disabled [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/QnnLaneRuntime.kt:55-75]. The HTP was
chosen in amendment 1c (spike 7: VAL F1 0.7685 ≥ 0.755368, lane parity G1 0.953 ≥ 0.95, HTP p50 about 19 ms)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict]. Putting the lane on the HTP leaves the
GPU to the detector, so the two models do not compete for one unit
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.variants.F11]. The current weights, D2 (`a13d2`), come from
amendment 13 (Section 3.4.1) [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-11].

Raw student lanes sometimes "bar" sideways onto the next line. LaneCleaner (drops sideways excursions, keeps the longest consistent run)
and LaneSmoother (matching by mean |dx| ≤ 70 px, EMA 0.5) act on the live lanes only; the parity gates keep the raw model output
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1d.lane_postprocess]. Lanes run on their own thread and the
frame takes the latest lane snapshot [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt:640-664].

### 3.3.4 Scheduling and the thermal policy

Three rules decide how often each model runs. They are introduced here because they shape the data the warning stages see; their
effect on frame rate is measured in Chapter 5.

- **Detector keyframes (`adaptive`).** The detector runs every 3rd frame without a lead, every 2nd frame with a lead in the corridor, and
  every frame when the lead TTC ≤ 4.0 s or its range ≤ 15 m
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt:11-21]. With a lead, it also runs whenever
  waiting one more frame would leave more than 0.2 s between real detections
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt:32-35]. That bound comes from the KITTI
  frame-rate sweep of amendment 1b: 5 Hz kept the FCW result, 3.3 Hz gave no TTC because EKF-h drops a track after a 0.25 s gap
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt:28-30]. Frames in between carry the
  tracker's predicted boxes, and their range and TTC are copied from the last real detection, so predicted boxes never feed the filters
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/DetSchedule.kt:38-58].
- **Lane spacing by distance (`lane_every = speed`).** The lane runs once per about 3 m of travel: N = round(3 m / v · fps), clamped to
  2-8 frames, 3 when no speed is known [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneSchedule.kt:8-28].
  The rationale registered in amendment 1g is that lane lines barely move in the image while driving along them
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1g.rationale].
- **Thermal policy `app_v9`.** Frame-rate caps of 20 / 17 / 12 / 5 FPS at thermal status NONE / LIGHT / MODERATE / SEVERE, one step lower
  when the thermal headroom is ≥ 0.95, lane every 3 frames at NONE / LIGHT and every 5 at MODERATE / SEVERE
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1e.thermal_policy_app_v9]
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ThermalPolicy.kt:92-96].

### 3.3.5 Tracking

The app uses SimpleTracker: greedy IoU association with a threshold of 0.3 and no motion model
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/SimpleTracker.kt:18-19] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/FpsConfig.kt:81].
A ByteTrack-style tracker (`bt`, `bt_k`) [12] was ported and tested. On KITTI dev it did not show the expected gain, so no phone run was made
at first (amendment 29) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_29.decision], and the ABBA G8 of
amendment 34 was NOT PASS (B lost the labelled real onset in both runs; frame rate confounded by heat)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_34.result]. The tracker therefore stays `simple`. This is a known
weak point: the PC-phone attribution puts +0.23 false warnings per minute on KITTI on the tracker change
[src: E:/wt_app_test/docs/reports/app/phone_gap_attribution_v28.md#L22].

### 3.3.6 Range: V2-M

Each tracked box gets Z = f_y · H_near[class] / h (`RangeV2M`)
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/RangeEstimators.kt:26-29]. The near-face heights are
car 1.544 m, truck 2.881 m, pedestrian 1.717 m, cyclist 1.761 m (also used for rider, motorcycle and bicycle), van 2.053 m, tram 3.629 m;
bus uses the truck prior [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#priors_m]
[src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#class_to_prior]. The phone copy of these parameters is generated
from the PC protocol files and records their sha256
[src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#sources].

### 3.3.7 TTC: EKF-h with hysteresis

TTC is computed per track by **EKF-h** (`TtcEkfH`): an extended Kalman filter with state [l = ln scale, r = 1/TTC], an exact
constant-closing-speed transition and the box height as the only measurement, m = ln h with variance 2σ_e²/h²
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/TtcFilters.kt:73-143]. Its parameters are those
locked for the PC pipeline: σ_e = 1.5 px, σ_a = 10, NIS gate 9.0, at most 3 skipped measurements, a 0.25 s maximum gap and a minimum
track age of 5 updates before a TTC is reported [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.kf]. A TTC
is reported only when the implied closing speed r·Z exceeds 0.5 m/s and TTC ≤ 10 s
[src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.min_closing_mps] [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.max_ttc_s]
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/TtcFilters.kt:186-188].

The level comes from `TtcHysteresis` on the rate r: it switches on at TTC ≤ 2.7 s (Warning) or ≤ 1.5 s (Critical), off only above 3.2 s
or 1.8 s, and a lower level is not taken before the current one has lasted 0.5 s
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/TtcFilters.kt:146-165]
[src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.kf.warn_off_s] [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.kf.critical_off_s] [src: E:/wt_app_test/apps/android/app/src/proto/assets/depth_ttc_v1.json#ttc.kf.min_hold_s].

EKF-h replaced the app's original TTC. On the old group B KITTI dev runs, `ttc=app` had a TTC MAE of 30.7 s and FCW F1 0.12, `ls5` 0.91 s
and 0.52, `ekf_h` 0.43 s and 0.57 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_6c.status]. Amendment 6c
proposed v2m + ekf_h as F22, and amendment 6d added the on40 gate to that path as F23
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_6d.candidate.F23]. Amendment 16 made this stack the interactive
default after the ABBA G1 and the owner's review of the A/B video
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:23-31].

### 3.3.8 TTC gate on40

The **on40** gate (S1d) drops a lead TTC when the lead range is unknown or above 40 m, or when the implied closing speed range/TTC exceeds
25 m/s [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TtcGate.kt:21-23] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TtcGate.kt:76-80].
The argument registered in amendment 5c: no same-direction lead closes faster than 25 m/s on these roads, while oncoming traffic beyond the
median does. The trigger was the phone variant F18, which raised 6-10 false onsets per run on targets at 52-60 m
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_5c.status]. A gated TTC gives level 0 for that frame
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/WarningEvents.kt:92-97]. On the 16 phone KITTI clips, on40
against no gate lowered false warnings from 2.69 to 1.64 per minute at equal recall 0.709
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_16.finding].

The 40 m limit has a cost that the method must state. At 72.4 km/h a 40 m range limit leaves at most about 2.0 s of warning time
[src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L41]. This trade-off is analysed in Chapter 4.

### 3.3.9 Lead selection: geo_hold

The lead is the nearest ranged road user inside the ego-lane polygon built from the two ego boundaries
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadSelector.kt:69-91]. When there is no ego lane, the
fallback is a flat-road geometric corridor (`GeoCorridor`): X = (u − c_x)·H_cam/(y − y_horizon) at the box bottom centre, in the corridor
when |X| ≤ 1.75 m [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadSelector.kt:8-21], a ground-plane
construction in the spirit of Hoiem et al. [Hoiem2006]. **geo_hold** adds LeadHold: the last lead is kept for up to 2.0 s when the
selector finds nothing [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadHold.kt:20-25], and, without an
ego lane, a held lead is released once its |X| exceeds 1.5 times the half lane width
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt:737-744].

geo_hold became the default with amendment 26. Its ABBA G7 passed every amendment-10 gate (lead agreement with the PC 0.766 → 0.797, lead
TTC MAE 0.978 → 0.890 s, real onsets 2/2 in both arms, false 0 / 0), and the owner approved the A/B video
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.result]. On the A73 the ego lane exists on about 97 % of lane
frames, so the geometric fallback acts on only about 3 % of frames
[src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L44].

The 17/11 report described a fixed corridor and an optional lead-only policy switched off by default
<!--changed: 1117=fixed corridor |X| <= 1.75 m, lead-only off; why=phone warns on the lead only (WarningEvents.leadLevel), lane polygon first, GeoCorridor fallback (amendment 26)-->
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L514].
That remains true for the PC pipeline. The phone warns on the lead only.

### 3.3.10 S12: the map gate

**S12** blocks a *new* lead onset on a divided road when the lead closes faster than the ego vehicle can drive towards it. With the rows
of the lead track over the last 1.0 s (at least 3 rows), closing = −(least-squares slope of range over time) and v_lat = slope of the
calibrated lateral position. The onset is blocked when the road is divided AND closing > v_ego + m AND |v_lat| < 0.5 m/s, with m = 2 m/s
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S12Gate.kt:19-23] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S12Gate.kt:77-91].
An unknown ego speed, a missing GPS fix or a road that is not divided never blocks.

"Divided" comes from an offline OpenStreetMap table of the driven area (Geofabrik Vietnam extract, processed offline). A GPS fix is matched
to the nearest way segment within 15 m whose direction differs from the GPS bearing by less than 30°; the road counts as divided when the
matched way is one-way (or tagged dual carriageway) and another one-way way runs within 40 m in a direction more than 150° away
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/OsmRoadIndex.kt:25-35] [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/OsmRoadIndex.kt:198-202].
The idea is simple: on a divided road, a track "in our lane" that closes faster than we drive is the opposite carriageway or an artefact
of the median barrier [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S12Gate.kt:6-18]. The gate acts after
the level is computed and only at the onset; a blocked onset is logged as an `S12_BLOCK` row
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt:849-878].

S12 was selected by leave-one-segment-out on the 11 owner-labelled A73 segments (26.2 → 24.2 invalid onsets/h, 0 of 87 valid threats
lost, m = 2 chosen in all 11 folds) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final]. Its
Kotlin port matched the Python mirror on 246 of 246 gate decisions
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.step7_s12_kotlin.parity]. The on-device ABBA then FAILED its
false and real conditions, which the protocol attributes to run-to-run variation (one B run had 0 blocks); the owner made S12 the default
with that FAIL disclosed and without an A/B video [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.step7_abba_result.gate]
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.default_change_s12.deviation]. This is a deviation from the
standing rule and is reported as such. Three other fixes registered with S12 failed the same LOSO gate (S13 range persistence lost 23
threats, S14 standstill launch lost 5, the combination lost 28)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final].

### 3.3.11 Warning levels and onsets

`WarningEvents.leadLevel` gives the frame's lead level: 0 without a lead, 0 when on40 dropped the lead TTC, otherwise the level of the
lead's EKF-h hysteresis [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/WarningEvents.kt:92-97]. The
on40 check on this path was itself a bug fix (amendment 6d): without it, the F23 phone runs warned on the ungated level
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/WarningEvents.kt:89-91]. `WarningEvents.update` writes a
`warning` row at each rise from 0 and a `warning_end` row at each fall to 0; a change from 1 to 2 while held is not a new onset
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/WarningEvents.kt:27-43].

### 3.3.12 Alert tiers

The alert tiers are a presentation layer on top of the level. They do not change any threshold, rule, model or logged metric
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#prototype_v2_alerts.scope]. Level 1 maps to ADVISORY, level 2 to IMMINENT, and
an optional TAILGATE tier (amendment 70, off by default) is shown only when no FCW tier is active
[src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AlertTiers.kt:3-11]. Their sound design and the honest status of
the imminent tier are described in Chapter 5.

## 3.4 Models

This section takes the model descriptions of the 17/11 report (Chapter IV, Sections 4.1-4.8, and Chapter V, Section 1) and corrects them
to the shipped state. Results are in Chapter 4.

### 3.4.1 Lane: CLRNet-R18 teacher, baselines and the UFLDv2 student

**Teacher and baselines.** CLRNet [6] predicts lanes as anchors refined across the feature levels of a ResNet-18 backbone [19]. The two
baselines are UFLD-R18 [4], which classifies the lane position per row, and LaneATT-R18 [5], which uses anchor-based attention. Each was
trained with the configuration of its official repository; hardware, data, seeds, evaluator (official CULane) and checkpoint rule (last
epoch, locked by hash on validation before the test set is scored) are shared
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L345].

**Table 3.2. Training settings of the three lane models (repository configurations).**

| Item | UFLD-R18 (B1) | LaneATT-R18 (B2) | CLRNet-R18 (V1) |
|---|---|---|---|
| Hardware | RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 | same | same |
| Seeds | 17, 29, 43 | 17, 29, 43 | 17, 29, 43 |
| Optimiser / learning rate | SGD 0.1, momentum 0.9 (repo config; paper: Adam, cosine, lr 4e-4) <!--changed: 1117=SGD 0.1 presented as the recipe; why=stale_numbers.md corrections from reading the papers (UFLD p. 10)--> | Adam 3e-4 | AdamW 6e-4 (repo config; paper: AdamW lr 1e-3) <!--changed: 1117=AdamW 6e-4 presented as the paper's; why=stale_numbers.md (CLRNet p. 5)--> |
| Schedule | multi-step (25, 38), warm-up 695 iterations | cosine | cosine |
| Epochs / batch | 50 / 32 | 15 / 8 | 15 / 16 (repo config batch 24, reduced for memory; the paper gives no batch size) <!--changed: 1117=paper: 24; why=stale_numbers.md (CLRNet paper has no batch size)--> |
| Input | 288×800 | 360×640 | 320×800 |
| Checkpoint | last epoch | last epoch | last epoch |

Source: rows from [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L348-L355];
corrections from [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#§Corrections from reading the papers in full].

Because the recipes differ, the comparison is between three complete systems, not between architectures alone.

**Student.** CLRNet-R18 runs on the phone CPU only (about 1 result per second in the F0L run)
[src: E:/wt_app_test/docs/reports/app/app_fps_v1.md#L151], so the phone uses a student. The student is a ResNet-18 (ImageNet initialisation)
with a 1×1 reduction and a fully connected head of 512 units; it outputs, for 4 lanes and the 72 CLRNet prior rows, a location over a grid of
100 cells and an existence flag. The input is the same 800×320 CLRNet crop. All operations are friendly to the phone delegates
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-10-lane-gpu-student-distill.md#Model + training].
Training has two stages: stage 1 on CULane ground truth only (30 epochs, AdamW 1e-3 one-cycle, batch 32), stage 2 adds a KL term towards a
Gaussian (σ = 1 cell) around the teacher's x, with weight 0.25 chosen on VAL with seed 17. The teacher predictions come from
`clrnet-r18.onnx` run through the app path on all 88,880 CULane training images
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-10-lane-gpu-student-distill.md#Model + training].
The student's parity gate is a CULane validation F1 of at least 0.755368
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.val_f1_ort_cpu.gate].

**Domain fine-tune D2 (amendment 13).** The first A73 fine-tune (D1 of amendment 12) failed on the phone: it dropped the near lane when it
was occluded. The diagnosis was that CLRNet pseudo-labels have no ego lane on 41.5 % of the 1-5 m/s frames and 31.6 % of the 5-10 m/s
frames, and these were taught as hard negatives [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.motivation].
D2 keeps the same 6,142 pool frames but ignores uncertain pseudo-label slots: a candidate with a score in [0.15, 0.4) (R1), an empty ego slot
below 10 m/s (R2), and the rows below a short ego lane (R3). The loss is masked on ignored cells, each epoch mixes the A73 frames with twice
as many CULane frames, and seeds 17, 29 and 43 are trained for 8 epochs
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.D2]. The rule picked D2 seed 17 (clip G3 0.9201, CULane VAL F1
0.7707, 7/7 offline gates), and the phone ABBA D13 passed
[src: E:/wt_app_test/docs/reports/app/lane_stability_methods.md#L445] [src: E:/wt_app_test/docs/reports/app/lane_stability_methods.md#L477].
The owner approved the A/B video, and `ufldv2s800_a13d2_htp` became the default lane model
[src: E:/wt_app_test/docs/reports/app/lane_stability_methods.md#L489-L490]. No A73 evaluation or embargo frame was trained on
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.registered].

### 3.4.2 Line type and lane events (PC pipeline)

The line-type classifier C16 (a small CNN on a 101-row strip along each ego boundary, an ensemble of three seeds with a 5-frame vote) and the
lane-event state machine (LANE_CHANGE / VIOLATION_SOLID, fail-closed UNKNOWN state, 0.5 s persistence) belong to the PC pipeline
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L360-L363].
They do not change the collision warning level and are not part of the phone default chain in Table 3.1. They are kept here for
completeness; their results are in Chapter 4.

### 3.4.3 Object detectors

**Baselines and D1.** YOLOv10-N [9] and YOLOv8s [10] were trained on BDD100K [14] with the same recipe (SGD, lr0 0.01, 50 epochs,
batch 16, image size 640, COCO initialisation [11], seeds 17, 29 and 43). YOLOv8s was chosen as the base because the three "s" models
were within seed noise of each other and YOLOv8s exported most reliably
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L368].
Each version then fixes one observed error: inference at 960 for small objects, fine-tuning at 960, and repeat-factor sampling (RFS) [18]
with t = 0.2. The threshold 0.2 is our choice; LVIS used 0.001 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#§Corrections from reading the papers in full].
The result, D1, is the PC detector and the teacher of the phone models.

**Table 3.3. Training settings of D1 (from the run's args.yaml).**

| Setting | Value |
|---|---|
| Start weights | YOLOv8s trained at 640 (seed 17, best checkpoint) |
| Data | BDD100K pack with the repeat-factor list |
| Epochs / batch / image size | 12 / 16 / 960 |
| Optimiser | SGD, lr0 0.002, final factor 0.1, momentum 0.937, weight decay 0.0005, no warm-up |
| Augmentation | mosaic 1.0 (off for the last 3 epochs), horizontal flip 0.5, HSV jitter |
| Other | mixed precision, early-stop patience 5, seeds 17, 29 and 43 |

Source: [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L377-L383].

**Phone students (E5).** Four nano detectors were trained with the D1 recipe (30 epochs, lr0 0.002, image size 960), locked before
training [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#config].

**Table 3.4. Phone detector candidates (E5).**

| Run | Model | Data | Seed | Role |
|---|---|---|---|---|
| D-a | YOLO26n | BDD100K RFS | 17 | comparison |
| D-b | YOLO11n | BDD100K RFS | 17 | first phone default |
| D-c | YOLO11n | BDD100K RFS | 29 | seed check |
| D-d | YOLO11n | BDD100K RFS + A73 fold A ×10 | 17 | shipped detector |

Source: [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#Results].

The deployment gate G1 is a TFLite mAP50 of at least 0.5673 on BDD100K validation (seven classes); all four passed it
[src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#Results]. YOLO11n has 2.59 M
parameters and 8.32 GFLOPs at 960×544 [src: E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/experiments/2026-11-04-e5-phone-students.md#Results].
D-d adds the A73 fold A frames, so its accuracy on Vietnamese roads is measured on fold B only. The 17/11 report named D-b as the phone
detector <!--changed: 1117=D-b (YOLO11n, 2,591,790 parameters, 5.40 MB); why=amendment_4.detector_default made D-d the default-->
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L486];
D-d has the same architecture and 2,591,790 parameters [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_32b.result_phase1],
and its TFLite file size is {{MISSING: D-d TFLite fp16 file size; looked: AppDefaults.kt, app_fps_protocol_v1.json amendment_4, vault 2026-11-04-e5-phone-students.md}}.

### 3.4.4 Tracking

The object work selected its tracker on KITTI tracking sequences 0000-0010 and reported on 0011-0020: YOLOv8s at 960 with BoT-SORT
[Aharon2022] (report IDF1 0.7117, MOTA 0.6419) against 0.7068 IDF1 for ByteTrack [12] at 640, with BoT-SORT costing 22.1 ms per frame
against 7.2 ms for ByteTrack on the laptop CPU
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L390].
The PC pipeline and the distance/TTC study use ByteTrack, the cheaper of the two. The phone uses SimpleTracker (Section 3.3.5), the
simplest association in the SORT family [Bewley2016] without its motion model.

### 3.4.5 Distance

All distance methods use Z = f·H/h and differ in how they set H per class
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L397-L404]:

- **B1** uses textbook heights (car 1.5 m, van 2.0 m, truck 3.0 m, tram 3.5 m, pedestrian and cyclist 1.75 m).
- **B2 / B2e** is DisNet [13], a 3×100 MLP, with three seeds averaged in B2e. It uses the ground-truth class even with detector boxes,
  so it is an optimistic reference.
- **V2** fits an effective height per class, H_eff = median(Z·h/f), on the training day.
- **V2-M** corrects a reference error found after Task 2: KITTI's location.Z points to the centre of the 3D box, while f·H/h measures to
  the visible face. V2-M fits heights against the distance to the nearest corner,
  Z_near = Z − (l/2·|sin r_y| + w/2·|cos r_y|). The fitted car height becomes 1.544 m, close to the true mean of 1.510 m.
- **FUc** fuses V2-M with a road-plane cue in log space with inverse-variance weights, using a per-camera offset calibrated without labels.
  FUc was added after the first validation run, so its validation score is optimistic.
- **L1 / L2** (research) are light learned heads on the geometric rungs, fixed on KITTI only.

The phone ships **V2-M**. The 17/11 report listed the app's size prior as the phone default with V2-M selectable
<!--changed: 1117=size prior of the app by default; V2-M selectable; why=amendment_16 default_change (range v2m)-->
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L490].
The PC pipeline keeps FUc. A depth candidate from the distance team (D5 / L1 of the v13 study) was tested on the phone in amendment 14 and did
not pass (AbsRel CI crosses 0; false warnings 2.92 > 2.69 per minute)
[src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L49].

### 3.4.6 TTC filters

- **app (raw).** The app's original TTC from the slope of the range history. On KITTI dev its TTC MAE was 30.7 s
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_6c.status]. It is kept only as the NAIVE baseline of
  amendment 74, a simple monocular FCW in the spirit of Dagan et al. [1]
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.arms.NAIVE].
- **LS-5.** A least-squares slope of ln h over the last 5 frames gives TTC = max(1/s − (w−1)/(2·fps), 0)
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/TtcFilters.kt:33-71].
- **EKF-h** (shipped). Section 3.3.7. The parameters were tuned on development sequences and locked on 09/11/2026
  [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L410].
  The state r = 1/TTC is the same variable as the inverse-TTC thresholds of the CAMP FCW work [Kiefer2003].
- **T3** (research). EKF-h plus a second scale cue from KLT feature tracks inside the box; amendment 15 found it NO-GO under on40
  [src: E:/wt_app_test/docs/reports/app/final_kpi_v1.md#L50].

### 3.4.7 Models in each deployment

**Table 3.5. Models used on the phone and on the PC.**

| Stage | Phone (AdasTest, interactive default) | PC reference pipeline |
|---|---|---|
| Object detection | D-d, YOLO11n 544×960, TFLite fp16 on the GPU | D1 (YOLOv8s fine-tuned at 960 with RFS) |
| Tracking | SimpleTracker | ByteTrack |
| Lane boundaries | UFLDv2 student D2, QDQ (u16 activations / u8 per-channel weights) on the HTP, with cleaner and smoother | CLRNet-R18 ONNX |
| Line type, lane events | — | C16 ensemble, lane-event state machine |
| Distance | V2-M | FUc |
| TTC and level | EKF-h + hysteresis (2.7 / 1.5 s on, 3.2 / 1.8 s off, 0.5 s hold) | EKF-h + hysteresis, same thresholds |
| Gates and lead | on40, geo_hold, S12 | GeoCorridor (or lane corridor) lead; on40 applied in the comparisons of amendments 23 and 27 |

Source: phone column [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:9-46]; PC column
[src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L485-L491]
[src: E:/wt_app_test/docs/reports/app/pc_phone_ladder_v27.md#L13].

The phone and the PC share the warning rule, the TTC filter and its parameters. They differ in the detector, the tracker, the lane model, the
distance estimator and the lead logic. Chapter 5 measures how much of the PC-phone gap each difference explains.

## 3.5 Research method for the warning work

The warning stages (Sections 3.3.7-3.3.12) were not designed in one step. They were selected one change at a time over 75 amendments
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.registered]. This section describes the method that made those
selections auditable. It applies the general rules of the 17/11 report (lock first, select on validation, log every test opening, cluster
bootstrap) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L435-L443]
to the warning problem, where the "test set" is a small set of real drives judged by a person.

### 3.5.1 Pre-registration

Every change is first written into `app_fps_protocol_v1.json` with its candidate, data, metric, gate and decision rule, and committed
before any number of that change exists. The protocol file opens with this status: "registered before any app_fps run (this commit precedes
every runs/fps run.json)" [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#status]. Each amendment repeats it: for example
amendment 59 is "registered ... before any number" [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.registered].
Three further rules hold throughout:

1. **One change at a time.** A candidate differs from the current default in one stage (for example, S12 adds one gate to S0).
2. **Gates are never relaxed after a number is seen** [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#targets.rule]. A
   registered exception exists and is itself pre-registered: amendment 12c allows PASS_conditional when exactly one gate fails within 5 %
   relative [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13.offline_gates.conditional].
3. **Default changes are separate commits** that quote the amendment and state a rollback
   [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_1.default_change].

When a registered rule had to be corrected after a mistake was found, the correction was itself registered before the affected numbers were
read; amendment 13b is an example, which fixed a wrong statement about stopped scenes before any D2 / D3 result was opened
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_13b.registered]. When the owner overrode a failed gate (S12), the
deviation was recorded next to the decision (Section 3.3.10).

### 3.5.2 Owner labels with the IVBSS definition

The A73 drive has no ground truth for range or TTC, so warnings on it are judged by a person. Amendment 37 fixed the procedure: every onset
is hand-labelled on the forward video (±5 s) with the definition of the IVBSS light-vehicle field operational test [IVBSS-FOT]: *valid* when
a vehicle is in the actual or intended forward path at warning time, *invalid* when there is none, the assessment is wrong or the warning
is spurious; an extra column records whether a threat developed (y/n)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.tier2_protocol.label].

The labeller is the owner (the driver). Labels are blind where the protocol requires it: new onsets of candidate systems are shown on a page
without the system name, in shuffled order [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.datasets_metrics.A73].
Onsets with no label within the matching window are counted invalid (pessimistic) and, where reported, also as neutral (optimistic)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.metrics].

The split was fixed in amendment 37: 4 dev segments already used for tuning, and 11 test segments of about 3.0 h
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.tier2_protocol.split_note]. Thresholds are tuned on KITTI dev
0004 / 0009 / 0013 and A73 dev only [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_37.tier2_protocol.split_note].
On the 11 test segments the owner labels give 2.98 h, 78 invalid onsets and 87 valid-threat onsets for S0
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.context].

There is one labeller. Inter-rater agreement (Cohen's κ [29]) needs a second annotator and was not run
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.items.d_inter_rater]. Where a tier label needed consistency,
an intra-rater re-label of a 20 % sample was registered instead (amendment 64)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_64.consistency]. Amendment 75d added an optional "nuisance" flag
for valid but unnecessary warnings (far, not closing), which feeds secondary metrics only
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.addendum_75d.rule].

### 3.5.3 Leave-one-segment-out selection

The 11 test segments were labelled and seen, so a candidate with a parameter grid cannot be tuned on them and scored on them. Amendment 59
uses leave-one-segment-out (LOSO): for each of the 11 folds, the grid point is chosen on 10 segments by the gate score and evaluated on the
held-out segment; the held-out counts are summed [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.evaluation].
The gate score weighs a lost real warning ten times a removed false one:

  score = invalid onsets removed − 10 × valid threats lost, required > 0, and no held-out segment may lose ≥ 2 valid threats
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.gate].

The protocol states the limit plainly: LOSO is stronger than dev selection but weaker than a fresh test set, and about 3 h of driving gives
wide confidence intervals [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.limits]. No new A73 drive was made
for the thesis (owner decision) [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L99].

### 3.5.4 ABBA tests on the device

An offline result (a Python replay of the phone logs) does not prove that the Kotlin port behaves the same on the device, with its timing,
thermal state and battery. Each candidate that passes offline is therefore ported behind a configuration switch (default off), checked for
parity against the Python mirror, and then run on the phone in an **ABBA** order: A1, B1, B2, A2, where A is the current default and B the
candidate, 20 minutes each on the same clip, on battery, with a cool-down to thermal status NONE before each run
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.abba] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#run_conditions.cool_down].
The ABBA order balances slow drifts (battery level, room and phone temperature) across the two arms; one ABBA was also repeated in reverse
order (B1, A1, A2, B2) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_16.abba].

The B-versus-A gate follows amendment 10: battery max ≤ 40 °C; real onsets ≥ A; false onsets ≤ A; lead TTC MAE ≤ A + 0.10 s; lead
agreement with the PC ≥ A − 0.02; object recall × precision ≥ A − 0.01; lane G4 ≤ A; lane G3 ≥ A − 0.02
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.gate_B_vs_A]. A default change also needs the owner's approval
of an A/B video [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_26.next_if_pass].

The design has a known weakness, which the S12 ABBA exposed: four 20-minute runs on one clip cannot resolve an effect smaller than the
run-to-run variation of the live app (two A runs gave 4 and 11 false onsets)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.step7_abba_result.reading].

### 3.5.5 Statistics: paired segment bootstrap, Poisson intervals, PPV

`stats_plan_v1` fixes the statistics for the thesis before re-analysis [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.registered]:

- **Paired segment bootstrap.** Differences between two systems on the A73 (false level ≥ 1 per hour, false audible per hour, valid threats
  lost) use a 95 % percentile bootstrap over segments, 10,000 resamples, paired by segment
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.items.a_bootstrap_s0_s12]. The segment is the independent
  unit, as in the cluster bootstrap of the 17/11 report [27].
- **Exact Poisson intervals** (95 %) for every per-hour rate
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.items.b_poisson].
- **Alarm PPV** = valid / (valid + invalid) warnings, after Parasuraman et al. [Parasuraman1997], with Wilson 95 % intervals [30]
  [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#stats_plan_v1.items.c_ppv].

The claims rule of the comparisons is strict: "a difference is claimed only when the paired segment bootstrap 95 % interval (10000, seed 74)
excludes 0 under BOTH the pessimistic and the optimistic counting; otherwise 'no measurable difference'"
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_74.claims_rule]. Amendment 75 uses the same rule with seed 75
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.claims_rule]. Throughout the thesis, words like "better" are
used only where such an interval excludes zero.

### 3.5.6 Fairness in the external comparison: tier A and tier B

The shipped pipeline is compared with open-source systems (openpilot, flowpilot, Vehicle-CV-ADAS, Lyne-ADAS, open-adas, self-driving-ish)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems]. A single comparison would mix two questions: whose
perception and range are more accurate, and whose warning rule is better tuned for these roads. Amendment 75 therefore scores every system
in two tiers [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.tiers]:

- **Tier A (native).** Each system runs its own models and its own warning rule at repository defaults.
- **Tier B (same rule).** Each system's detections and range are fed into OUR rule (corridor 1.75 m, nearest lead, on40, EKF-h on its
  range, levels 2.7 / 1.5 s). Tier B isolates perception and range quality.

All systems see the same frames at their native rate, use calibration from our files, and are not tuned on test data; training data and home
advantages are disclosed (for example Lyne-ADAS is trained on Indian roads, openpilot and flowpilot on comma2k19)
[src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.fairness]. The protocol, the label sampling rule for the 984
merged onset clusters [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.addendum_75b.finding] and the results are
in Chapter 4.

## 3.6 Design limits stated in advance

The design has limits that the evaluation cannot remove, and the method states them before the results:

- **One phone, one driver, one area, daytime.** Conclusions about the A73 drive do not extend to night, rain, other phones or other cities
  [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L78-L79].
- **One labeller.** No inter-rater κ (Section 3.5.2).
- **S12 needs a map.** Outside the offline OSM table (the Ho Chi Minh City area) and without GPS, S12 never blocks
  [src: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:40-45].
- **The 40 m gate caps the warning time at speed** (Section 3.3.8).
- **Research prototype.** The system does not control the vehicle and has not been validated as a safety device
  [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L470].

## 3.7 Summary

The shipped system is a single-camera pipeline that runs fully on a Galaxy A73: D-d on the GPU, a distilled UFLDv2 lane student on the HTP, a
simple IoU tracker, V2-M range, EKF-h TTC with hysteresis, the on40 gate, geo_hold lead selection, the S12 map gate, and two alert tiers on
top of the unchanged level. Each default was set by a registered amendment with a gate, and the two deviations from the standing rule (S12
default after a failed ABBA; the softened imminent sound, Chapter 5) are recorded. The warning work was run under pre-registration, with
owner labels on the IVBSS definition, LOSO selection, ABBA tests on the device, paired segment bootstrap and a two-tier external comparison.
Chapter 4 reports what this design achieved, including where it failed.
