# Chapter 2. Background and Related Work

This chapter reviews the work the project builds on, in the order of the components of the system: lane detection, object detection, tracking, monocular distance, time to collision (TTC) and forward collision warning (FCW), and on-device inference. Section 2.8 then describes the open-source driver-assistance projects we compared against, using only facts recorded in our protocol. Section 2.9 states the gaps and how the project is positioned. The chapter is based on the Chapter III of the 17/11 report [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L204-L247], extended with the work done after that date and corrected where numbers changed.

A note on numbers. Every number in this chapter is either a published value (quoted from the cited paper, as copied into our own files) or a value from our own protocol. Our own results are not discussed here; they are in Chapter 4. A note on names: "amendment N" means the key `amendment_N` of the registered protocol file [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#registered_utc]; project names (S0, S12, D-d, v2m, ekf_h and so on) are defined where they first appear and collected in the glossary.

## 2.1 Overview of the field

Camera-based driver assistance sits between two kinds of work. On one side are perception tasks that research groups measure on public benchmarks: finding lane boundaries, detecting and tracking road users, and estimating how far away they are. On the other side are warning functions that a driver actually sees, such as a lane departure alert or an FCW. A warning function needs several perception outputs at once, and its quality depends on the weakest of them.

Our project works on both sides with a single forward camera on a mid-range phone. We take published models for each perception task, check how they behave on Vietnamese roads, and join them into one program that outputs lane events and a three-level collision warning (Safe, Warning, Critical). The rest of the chapter follows the same order.

## 2.2 Lane detection

### 2.2.1 Method families

Lane detection methods differ mainly in how they represent a lane. Four families matter for this project.

- **Segmentation-based.** Spatial CNN (SCNN) [3] passes information along rows and columns of the feature map to follow thin, long structures, and introduced the CULane benchmark. RESA [7] is a related recurrent feature-shift design.
- **Row-anchor (selection) methods.** Ultra Fast Lane Detection (UFLD) [4] treats lane detection as choosing a position in each of a small set of image rows. It is built for speed. UFLDv2 [UFLDV2] extends the idea with hybrid anchors (row and column anchors) and ordinal classification. The student model of our phone app is a UFLDv2 (Section 2.2.3).
- **Anchor-based methods.** LaneATT [5] uses line anchors with an attention step that lets one anchor look at others. CLRNet [6] refines lane priors across several feature levels of the backbone and adds a line IoU loss; it is the strongest model in our comparison.
- **Transformer / curve-fitting methods.** LSTR [8] predicts the coefficients of a lane shape with a transformer.

All of these predict lane geometry only. None says whether a line is solid or dashed, which matters for a lane-crossing warning. We therefore add a small line-type classifier and a lane-event state machine on top of the geometry (Chapter 3).

### 2.2.2 Benchmarks

CULane [3] has 133,235 lane-labelled images, split by video into 88,880 training, 9,675 validation and 34,680 test images, and the official metric is F1 at lane IoU 0.5 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.CULane_train.records] [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.CULane_val.records] [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/integrity_v1.json#checks.CULane_test.records]. BDD100K [14] covers many driving scenes and carries both lane and object labels on the same images. Neither benchmark contains Vietnamese roads, and neither labels line type in a form we could use directly: for line type we derive labels from BDD100K and from our own drive (Chapter 4).

### 2.2.3 Published reference numbers

Table 2.1 lists the published CULane test F1 of the models we started from. We copied these numbers into our own file together with their source [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#culane_test_f1_percent.source].

**Table 2.1. Published CULane results of the lane models used as baselines.**

| Model | CULane test F1 (published) | Note |
|---|---|---|
| UFLD-R18 [4] | 68.40 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#culane_test_f1_percent.UFLD-R18] | as copied from the CLRNet paper table |
| LaneATT-R18 [5] | 75.09 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L25] <!--changed: 1117=75.09 in Table 6, but the Task 2 lane report and our data file carry 75.13; why=stale_numbers.md, LaneATT paper Table 3 gives 75.09, 75.13 is the CLRNet re-measurement--> | |
| CLRNet-R18 [6] | 79.58 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#culane_test_f1_percent.CLRNet-R18] | |

Source: E:/wt_app_test/docs/reports/final/stale_numbers.md (LaneATT row, "Corrections from reading the papers in full"); E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json.

Two corrections matter when these numbers are used. First, the value 75.13 that appears in our earlier lane report is the CLRNet authors' re-measurement of LaneATT, not the number in the LaneATT paper, which is 75.09 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L25]. Second, the training settings that our earlier reports called "the paper recipe" for CLRNet (learning rate 6e-4, batch 24) and for UFLD (SGD 0.1, multi-step schedule) are the settings of the official code repositories. The CLRNet paper uses AdamW with learning rate 1e-3 and gives no batch size, and the UFLD paper uses Adam with a cosine schedule and learning rate 4e-4 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L26-L27]. In this report those settings are called "repository configuration".

The student lane model of the phone follows the UFLDv2 design at 800×320 input and is distilled from CLRNet-R18 (Chapter 3). Our own gate for it (CULane validation F1) is defined in Chapter 4.

## 2.3 Object detection

### 2.3.1 The YOLO family

The YOLO family are one-stage detectors trained on COCO [11]. We used three generations. YOLOv8 and YOLO11 are released as software by Ultralytics [10] (we used `ultralytics` version 8.4.171 [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L33]); they share a loss made of box regression, classification and distribution focal loss. YOLOv10 [9] removes the non-maximum suppression (NMS) step from inference by training with two assignment heads. YOLO26 was announced on 14/01/2026 and removes NMS as well; its speed figures are the vendor's and we have not checked them [24].

**Table 2.2. Published COCO accuracy of the detectors we started from.**

| Model | COCO val mAP50-95 (published) |
|---|---|
| YOLOv10-N [9] | 38.5 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#yolov10.YOLOv10-N.APval] |
| YOLOv8s [10] | 44.9 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L232] |
| YOLOv10s [9] | 46.3 [src: E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_charts/data/paper_values_v1.json#yolov10.YOLOv10-S.APval] |
| YOLO11s [10] | 47.0 [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L234] |

Source: as tagged per row. These numbers come from the model authors' benchmarks and are not comparable with our BDD100K numbers: the detectors scored 10 to 13 points lower on BDD100K than on COCO in our own runs (Chapter 4).

### 2.3.2 Long-tailed classes and small objects

BDD100K is dominated by cars. Repeat-Factor Sampling (RFS), introduced for the long-tailed LVIS dataset [18], repeats training images that contain rare classes. LVIS selects its threshold t = 0.001 [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L29]; we use t = 0.2 on BDD100K. That value is our choice and is not taken from the paper [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L29] [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L45]. Small and distant road users are the hardest case for monocular ranging because a box of few pixels carries large relative noise [BYRNE] [DOLLAR]. Pedestrian detection studies define "far" as at most 30 px and "near" as at least 80 px box height [DOLLAR], and the KITTI Moderate level used in our distance study requires a box height of at least 25 px [KITTIOBJ] [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L60].

### 2.3.3 Vehicle type

Vehicle size priors improve ranging, so the object work also trained small classifiers that sort car and truck crops into body-type groups. CompCars [COMPCARS] provides car body types and MIO-TCD [MIOTCD] provides truck types. A first classifier trained on a mix of the two learned image domain instead of vehicle type, and a second version with two heads was used for the range work; Chapter 4 reports what it contributed.

## 2.4 Multi-object tracking

Tracking links detections across frames so that distance and TTC can be filtered per object. SORT [SORT] predicts each box with a Kalman filter and matches it to detections by IoU. ByteTrack [12] keeps low-score detections in the association step instead of dropping them, which recovers occluded objects. BoT-SORT [BOTSORT] adds camera-motion compensation (GMC) and a better Kalman state, and is the tracker of our PC object protocol; its authors report MOTA 80.5 and IDF1 80.2 on MOT17 [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L35].

The tracker choice in this project was made on KITTI tracking sequences (selection on 0000 to 0010, report on 0011 to 0020) under a protocol written before the runs; the result is in Chapter 4. The phone app does not use either tracker: it uses its own lightweight tracker, because BoT-SORT cost 22.1 ms per frame against 7.2 ms for ByteTrack on the laptop CPU [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L390].

## 2.5 Monocular distance and depth

### 2.5.1 Geometry

Under the pinhole model, an object of real height H at distance Z appears with image height h = f·H/Z, so Z = f·H/h once H is known. This is the "size cue". A second cue comes from the road plane: for an object standing on flat ground, the image row of its bottom edge gives Z = f·H_cam/(y_bottom − c_y), where H_cam is the camera height and c_y the horizon row [2]. Hoiem, Efros and Hebert [HOIEM] show that known object heights and image positions together constrain the camera viewpoint (horizon), which we use in a simplified form for the ego corridor. Stein, Mano and Shashua [2] studied the limits of range and range-rate accuracy from a single camera for adaptive cruise control; the paper is available to us only at abstract level, so we do not quote numbers from it [src: E:/wt_app_test/docs/reports/final/stale_numbers.md#L34].

### 2.5.2 Learned approaches

DisNet [13] learns the mapping from box size to distance with a small multilayer perceptron. DistFormer [34] is a transformer for per-object distance with masked object modelling; it reports a car AbsRel of 0.0997 on KITTI [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L656]. Dense monocular depth networks predict a depth value per pixel. Depth Anything V2 [DAV2] predicts relative depth, and Metric3D [M3D] predicts metric depth with a camera-intrinsics normalisation. The team's PC-side distance branch explored depth models in this family [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L36]; the shipped phone app does not run a depth network, because the cost per frame is high on the phone (Chapter 5) and because a geometric model with few parameters can be inspected line by line. nuScenes [35] provided the cross-dataset check of the distance study.

### 2.5.3 What a reviewer should keep in mind

Three limits recur through the thesis. First, the size prior H is a per-class constant, so any vehicle that differs from the class mean (a truck with a container, a two-wheeler seen with its rider) carries a systematic range error. Second, the ground-plane cue assumes flat ground and a calibrated camera height and pitch; on a phone behind a windscreen these are estimated, not measured. Third, no public benchmark has Vietnamese road scenes with measured distance, so ground truth for the local case has to come from our own measurements (Chapter 4).

## 2.6 Time to collision and forward collision warning

### 2.6.1 TTC from image scale

Dagan et al. [1] described an FCW that uses the change in image scale of the vehicle ahead. For a constant closing speed, TTC = 1/(d ln h/dt), where h is the box height: the unknown real height cancels, so TTC does not need metric distance. Kılıçarslan and Zheng [KILIC] show that single-camera TTC from image expansion needs temporal filtering because the expansion rate is noisy. We use this idea in two forms: a least-squares fit of ln h over a short window and an extended Kalman filter on [ln scale, 1/TTC] (Chapter 3).

### 2.6.2 Definitions and timing in standards and consumer tests

ISO 15623 defines TTC under a constant relative velocity and sets requirements on nuisance and false warnings [ISO15623] [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L83]. The CAMP project report [CAMP] derives warning thresholds from inverse TTC, which is the same quantity as the filter state of our EKF [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L84]. NHTSA's NCAP decision notice sets a minimum alert TTC of 2.1 s for a lead vehicle stopped, 2.0 s for a lead vehicle moving and 2.4 s for a lead vehicle decelerating [src: E:/wt_app_test/docs/reports/app/research_framing_v1.md#L91] {{MISSING: URL or docket number of the NHTSA NCAP Final Decision Notice, 11/2024; looked: E:/wt_app_test/docs/reports/app/research_framing_v1.md, E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md}}. Euro NCAP's AEB/LSS VRU protocol places the FCW before a TTC of 1.7 s [NCAPVRU] [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L85]; our app warns at 2.7 s, which is earlier. The Euro NCAP car-to-car protocol (CCRs, CCRm, CCRb) served only as inspiration for our CARLA scenarios and is not used as a compliant test [NCAPC2C] [src: E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md#L81].

### 2.6.3 Warning rates in the field

A forward collision warning that fires too often is switched off by drivers, so false-warning rate is part of its quality. Our protocol quotes two industry references without treating them as comparable data: IVBSS passenger-car field trials with about 0.07 false alerts per hour (0.21 per 100 miles), and openpilot (comma blog, 2018) with about 0.04 per hour [src: E:/wt_app_test/docs/reports/app/fcw_false_warning_v37.md#L17-L18]. {{MISSING: bibliographic reference for the IVBSS field operational test report and the comma 2018 blog post; looked: E:/wt_app_test/docs/reports/app/fcw_false_warning_v37.md, research_framing_v1.md, REFERENCES.md}} The protocol also states that IVBSS and the smartphone-app study it cites (about 3 warnings per hour, valid and invalid together) are "quoted with sources, not comparable data" [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.addendum_59a_final_comparison.industry_context]. IVBSS also gives the way we score warnings: every warning onset is judged by a person on video as valid (the vehicle is on the actual or intended path) or invalid. We call these "IVBSS owner labels" in the rest of the thesis [src: E:/wt_app_test/docs/reports/app/fcw_false_warning_v37.md#L12].

Mobileye's headway monitoring warns when the time gap to the vehicle ahead is 2.5 s or less, and its Series 5 manual shows a red icon below 0.6 s [25]. Phone apps such as Magic Earth's AI DashCam offer driver assistance on a phone camera [26]. Both publish behaviour, not accuracy, so we cannot compare against them quantitatively.

## 2.7 On-device inference

Deployment on phones changed during the project. Android marked NNAPI as deprecated from Android 15 and points developers to LiteRT (the new name of TensorFlow Lite) with a GPU delegate [21]. ONNX Runtime [20] has a QNN execution provider for Snapdragon chips [22], and Qualcomm published a preview GPU backend for it in 05/2025 [23]. The Galaxy A73 used in the project carries a Snapdragon 778G with an Adreno 642L GPU and a Hexagon 770 HTP v68 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#goal]. Integer quantisation [JACOB] reduces cost, but our own tests found that int8 on the GPU delegate failed a parity gate for the detector (Chapter 4 of the object report; Chapter 5 of this thesis).

Three properties make phone measurement different from PC measurement and shape the protocol of Chapter 5. First, a phone throttles under sustained load, so the frame rate of the same configuration falls over a 20-minute run. Second, different chips (CPU, GPU, HTP) can run different models at the same time, so scheduling matters as much as model size. Third, the phone path uses its own runtime (LiteRT, ONNX Runtime with QNN), so a model that is accurate on the PC may drift on the phone; every phone model is therefore checked for parity with a PC replica of the same code. {{SE_SECTION: Android app architecture and camera pipeline}}

## 2.8 Open-source driver-assistance projects

We compared the shipped pipeline (called OURS) with open-source systems. This section records what each system is, from our protocol; the results are in Chapter 4. Source locations are in the third-party folder `F:/ext75` (read only, not in git) [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.storage].

**Table 2.3. Open-source systems in the comparison.**

| Code | System | Licence | What it is (from the protocol) |
|---|---|---|---|
| OP | openpilot v0.11.2 | MIT | supercombo driving model; when not engaged, its only FCW channel is a learned hard-brake predictor (`model_fcw`), not a lead/TTC rule [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_58.openpilot_code_facts.used_definition] |
| FP | flowpilot, commit 59f5cf3f | GPL-3.0 | openpilot-derived driving model for Android phones; same disengaged FCW definition [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_59b.flowpilot] |
| VCA | Vehicle-CV-ADAS | GPL-3.0 | YOLO COCO detector plus its own FCWS [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems.VCA] |
| LYNE | Lyne-ADAS | MIT | Kotlin FCW (ground-plane range with width prior, looming least-squares TTC, closing significance 2 sigma caution and 3 sigma brake, headway) with a YOLOv8n Indian-roads TFLite model [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems.LYNE] |
| OADAS | open-adas | MIT | danger-zone FCW; detector weights unavailable, so its rule runs on our detector [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems.OADAS] |
| SDI | self-driving-ish | Apache-2.0 | YOLOX-nano plus LapDepth; no FCW of its own, so it appears in tier B only [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems.SDI] |

Source: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json (amendments 58, 59 and 75).

Commits used: Vehicle-CV-ADAS d292461 (2024-10-02), Lyne-ADAS 09da6dc (2026-11-25), self-driving-ish b9f72be (2022-02-12) [src: F:/ext75/COMMITS.txt#L1-L3]. The protocol also records which candidates could not be used: IVBSS production radar systems have no released model or raw data and are only quoted; Baidu Apollo has no FCW module; a reference app named "Lilly" that the assignment mentioned was not found [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.addendum_59b_more_open_source.not_possible].

Three facts from amendments 58 and 59b shape how these systems are read.

- **openpilot port check.** Run offline on 188 comma2k19 segments (224,783 frames, 3.12 h), our port of openpilot gave a lead range within a median relative error of 5.9 % of the radar for leads at 10 to 60 m, so its perception is accurate [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_58.result_openpilot.port_check_c2k]. flowpilot's port check gave 6.8 % [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_59b.flowpilot].
- **Disengaged FCW.** With openpilot not engaged, as in dashcam use, the disengaged FCW produced 0 onsets in 3.12 h of comma2k19 and 0 of 4 hard-brake events were warned; the same 0 onsets were found on the 11 A73 test segments [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_58.result_openpilot.fcw_c2k] [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_58.result_openpilot.fcw_a73]. The protocol's reading is that openpilot does not act as a dashcam FCW: zero false alarms and zero recall.
- **open-adas.** Its detector weights could not be downloaded (README links returned errors, the release had no assets), so it was not run with its own models; the rule was ported and tested on synthetic boxes only [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_59b.open_adas].

The comparison has two tiers, registered in amendment 75 [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.tiers]. Tier A runs each system's own models and warning rule at repository defaults. Tier B feeds each system's detections or ranges into our own warning rule (corridor 1.75 m, nearest lead, the `on40` TTC gate, `ekf_h`, levels at 2.7 s and 1.5 s), which isolates perception and range quality from the warning rule. Because training data differs (LYNE was trained for India, VCA and SDI use COCO, OP and FP use comma2k19), the protocol discloses these home advantages [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.fairness]. All comparison results are in Chapter 4; the pending numbers are placeholders there.

## 2.9 Gap analysis and positioning

### 2.9.1 Gaps

Five gaps shaped the project.

1. **Traffic mix.** BDD100K is dominated by cars. In our own counts, motorcycles and riders are 42 % of the 7-class boxes of our Vietnamese labelled frames and 0.88 % of BDD100K (Chapter 4, Section 4.3) [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L241] <!--changed: 1117=same values; basis now shown: see Chapter 4 Section 4.3 formula-->. A detector trained on BDD100K meets a class balance on our roads that it has hardly seen.
2. **Component metrics versus system behaviour.** Papers report F1 for lanes, mAP for objects and AbsRel for distance, each on its own benchmark. A warning depends on all of them and on the rule that turns TTC into an alert. Benchmark metrics do not say how often a driver would get a false alarm.
3. **No local ground truth.** No distance or TTC ground truth existed on Vietnamese roads, so the distance module could only be scored on KITTI and nuScenes. Line types and lane-change events on our footage had to be labelled by the team with help from an LLM [src: C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md#L243].
4. **Hardware.** Published latencies are measured on desktop GPUs. The hardware we care about is a laptop GPU and a mid-range phone that throttles.
5. **Warning evaluation.** Existing open-source projects publish behaviour but no false-warning rate on a common set of drives. Our protocol compares them on the same 11 A73 evaluation segments under the same blind labelling [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.datasets_metrics.A73].

### 2.9.2 Positioning

We did not try to invent new network architectures. The gaps are about data, integration and measurement, so the project puts its effort there. We reproduce published baselines under one protocol first, so that later changes are measured against a known starting point. We fix the specific failures seen on Vietnamese footage, such as two-wheelers being called bicycles or riders being called pedestrians. Distance comes from a geometric model with a handful of parameters, so it can be checked and explained. The parts run in one pipeline that is evaluated as a whole, with the protocols and decision rules written before the test data is scored. A "better than" claim is made only when the paired bootstrap interval excludes zero [src: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json#amendment_75.claims_rule]; where a system fails, the thesis says so.

Compared with commercial products, the system is open: every model, threshold and evaluation file is in the repository. It is also far less mature. It has not been validated as a safety device, it does not control the vehicle, and it was evaluated on one phone, one driver and one drive (Chapter 4).
