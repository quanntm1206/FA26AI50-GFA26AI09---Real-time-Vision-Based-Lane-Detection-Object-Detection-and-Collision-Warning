# Chapter 2. Background and related work

**What this chapter answers.** Which published methods, standards and open-source systems does a single-camera warning pipeline build on, and what is missing from them? The answer sets up the four research questions of Chapter 1: the signals that reduce false warnings (RQ1), the limits of the warning rule and its timing (RQ2), the comparison with open-source systems (RQ3), and feasibility on a phone (RQ4). Our own results are in Chapters 4 and 5; formulas and the system are in Chapter 3.

## 2.1 Lane detection

Lane detectors differ mainly in how they represent a lane, and the choice trades accuracy against speed. Segmentation methods such as SCNN [3], which introduced the CULane benchmark, and RESA [7] pass information along rows and columns to follow thin structures. Row-anchor methods choose a position in each of a few image rows: UFLD [4] is built for speed, and UFLDv2 [UFLDV2] adds hybrid anchors and ordinal classification. Anchor-based methods use line priors; LaneATT [5] adds attention between anchors and CLRNet [6] refines priors across feature levels with a line-IoU loss. LSTR [8] predicts curve coefficients with a transformer. All of them output geometry only, so none says whether a line is solid or dashed, which a lane-crossing warning needs.

CULane has 133,235 labelled images (88,880 training, 9,675 validation, 34,680 test) and scores F1 at lane IoU 0.5 [3]. BDD100K [14] carries lane and object labels on the same images. Neither contains Vietnamese roads, so line type is learned from BDD100K and our own drive (Chapter 4).

Table 2.1 asks whether we reproduce the baselines from which the phone model is derived. The phone lane model follows the UFLDv2 design at 800×320 input and is distilled from CLRNet-R18 (Chapter 3). The LaneATT value is the one in its paper (75.09); the 75.13 found in secondary tables is the CLRNet authors' re-measurement. The training settings that earlier reports called "the paper recipe" are those of the official code repositories, not of the papers; this chapter therefore compares results only.

Table 2.1. Do our CULane baselines reproduce the published test F1?

| Model | Published F1 | This work, mean ± std (3 seeds) | Difference |
|---|---|---|---|
| UFLD-R18 [4] | 68.40 | 69.44 ± 0.10 | +1.04 |
| LaneATT-R18 [5] | 75.09 | 74.95 ± 0.39 | −0.14 |
| CLRNet-R18 [6] | 79.58 | 79.14 ± 0.23 | −0.44 |

Source: this work [src: docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json#summary]; published values from the cited papers.

## 2.2 Object detection and tracking

One-stage YOLO detectors trained on COCO [11] are the common choice for on-device road-user detection: YOLOv8 and YOLO11 [10] use a box-plus-distribution-focal loss, and YOLOv10 [9] removes non-maximum suppression by dual assignment. Their published COCO scores do not transfer: our detectors scored 10 to 13 points lower on BDD100K than on COCO, and the generation-by-generation numbers are in Appendix C. Two data problems matter more than the architecture. BDD100K is dominated by cars, so Repeat-Factor Sampling [18] is used to up-weight rare classes; its threshold t = 0.2 is our choice, not the one of the LVIS paper (t = 0.001). Small and distant objects are the hardest case for ranging because a box of a few pixels carries large relative noise [BYRNE]; pedestrian benchmarks call at most 30 px "far" [DOLLAR]. Vehicle size priors help ranging, but a type classifier trained on car crops from CompCars [COMPCARS] mixed with truck crops from MIO-TCD [MIOTCD] learned the image domain instead: its first version labelled 66 % of BDD100K car boxes as truck types [src: docs/reports/object/FA26AI71_Object_Report.md#L177-L183].

Multi-object tracking links detections across frames so that range and TTC can be filtered per object. SORT [SORT] matches Kalman predictions to boxes by IoU; ByteTrack [12] also associates low-score detections, which recovers occluded objects; BoT-SORT [BOTSORT] adds camera-motion compensation. We selected the PC tracker on KITTI tracking sequences under a protocol written before the runs (Chapter 4). The phone does not use these trackers: BoT-SORT cost 22.1 ms per frame against 7.2 ms for ByteTrack on a laptop CPU, so the phone runs a lightweight tracker of its own (Chapter 3).

## 2.3 Monocular range, TTC and forward collision warning

**Range from one camera is geometry plus priors.** A known object height H and its image height h give range through the pinhole model (the size cue, Chapter 3 gives the formula); a bottom-edge row on flat ground gives a second cue [2]. Hoiem, Efros and Hebert [HOIEM] show that object heights and image positions jointly constrain the viewpoint, which is the idea behind our horizon estimate. Learned methods replace the geometry: DisNet [13] regresses range from box size, DistFormer [34] is a transformer for per-object range, and dense networks such as Depth Anything V2 [DAV2] and Metric3D [M3D] predict depth per pixel. We keep a geometric model with few parameters because it can be inspected line by line and costs almost nothing on the phone (Chapter 5). Three limits recur through the thesis: the size prior is a per-class constant, so a loaded truck or a rider on a two-wheeler carries a systematic error; the ground-plane cue needs a calibrated camera height and pitch that a phone behind a windscreen only estimates; and no public benchmark has Vietnamese roads with measured range, so our evidence comes from KITTI, nuScenes [35] and our own drive.

**TTC from image scale avoids range altogether.** Dagan et al. [1] derived TTC from the growth of the lead vehicle's image under constant closing speed, so the unknown real height cancels. Kılıçarslan and Zheng [KILIC] show that the expansion rate is noisy and needs temporal filtering. Chapter 3 gives our two estimators; Stein et al. [2] studied the accuracy limits of single-camera range and range rate (we read only the abstract and quote no numbers).

**Standards and consumer tests fix the timing.** ISO 15623 [ISO15623] defines TTC under constant relative velocity and sets requirements on nuisance warnings, and the CAMP report [CAMP] derives thresholds from inverse TTC. NHTSA's NCAP decision of 11/2024 [NHTSA-NCAP] requires the alert at TTC of at least 2.1 s for a stopped lead, 2.0 s for a slower moving lead and 2.4 s for a decelerating lead [src: docs/reports/app/app_fps_protocol_v1.json#amendment_71.source]. Euro NCAP's vulnerable-road-user protocol places the FCW before a TTC of 1.7 s [NCAPVRU]. Our app warns at 2.7 s, and Chapter 4 asks whether warning that early is reachable.

**Field evidence shows that false warnings decide acceptance.** A warning that fires too often is switched off, so the false-warning rate is part of quality. The human-factors literature on false alarms [Breznitz1984] and on collision alarms of low reliability [BlissActon2003] gives the same reading, and the time to collision used by every threshold in this report goes back to the optical-expansion account of braking control [Lee1976]. We found no study that reports false warnings per hour for a phone-only pipeline; this is a statement about what we found, not a systematic search. The IVBSS field trial of passenger cars reports about 0.07 false alerts per hour (0.21 per 100 miles) [IVBSS2011] [src: docs/reports/app/fcw_false_warning_v37.md#L17-L18]; we quote it as context and not as comparable data, because its radar-and-camera hardware and drivers differ from ours. IVBSS also supplies our scoring method: a person judges every warning onset on video as valid (the vehicle is on the actual or intended path) or invalid. Mobileye headway monitoring warns at a time gap of 2.5 s or less [25]; commercial phone apps such as Magic Earth's DashCam [26] publish behaviour but no accuracy, so no quantitative comparison with them is possible.

## 2.4 On-device inference

Phone inference changed during the project. Android marked NNAPI as deprecated from Android 15 and points developers to LiteRT with a GPU delegate [21]; ONNX Runtime [20] has a QNN provider for Snapdragon chips [22], and Qualcomm published a preview GPU backend in 05/2025 [23]. The test phone, a Galaxy A73, carries a Snapdragon 778G with an Adreno 642L GPU and a Hexagon 770 HTP v68 [src: docs/reports/app/app_fps_protocol_v1.json#goal]. Integer quantisation [JACOB] cuts cost but did not carry over directly. The lane student quantised to 8-bit activations on the HTP scored a parity of 0.617 against a gate of 0.95, and only 16-bit activations with per-channel weights passed (0.953) [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_7_qnn_htp.verdict]. Three properties make phone measurement differ from PC measurement. A phone throttles under sustained load, so the frame rate falls over a 20-minute run; chips (CPU, GPU, HTP) run different models at once, so scheduling matters as much as model size; and the phone runtime may drift from its PC replica, so every phone model is checked for parity against a replica of the same code (Chapter 5).

## 2.5 Open-source driver-assistance projects

Table 2.2 lists the open-source systems that serve as comparators in Section 4.5. Under tier A each system runs its own models and warning rule; under tier B its detections or ranges feed our warning rule, which isolates perception from the rule. Commits and weights are recorded in the protocol; the code is kept outside git.

Table 2.2. Which open-source systems are compared, and in what role?

| System | Licence | Role in our comparison |
|---|---|---|
| openpilot v0.11.2 | MIT | learned driving model; its only FCW when not engaged is a learned hard-brake predictor |
| flowpilot | GPL-3.0 | openpilot-derived phone port; same disengaged FCW |
| Vehicle-CV-ADAS | GPL-3.0 | COCO detector with its own FCW rule |
| Lyne-ADAS | MIT | own FCW rule (ground-plane range, looming TTC) with an Indian-roads detector |
| open-adas | MIT | danger-zone rule only; its weights are unavailable, so it runs on our detector |
| self-driving-ish | Apache-2.0 | detector and depth, no FCW; tier B only |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_75.systems].

Two facts shape how these systems are read. The openpilot port gave a median lead-range error of 5.9 % against radar on 188 comma2k19 segments [C2K], so its perception is accurate; yet its disengaged FCW raised no onset in 3.12 h of comma2k19 and none on the 11 phone test segments, so its FCW was not exercised in these recordings (openpilot was engaged, and whether its warning is suppressed in that state was not verified) [src: docs/reports/app/app_fps_protocol_v1.json#amendment_58.result_openpilot]. Training data also differs (LYNE was trained for India, VCA on COCO, OP and FP on comma-fleet data of the comma2k19 kind; that comma2k19 itself was in their training is not verified), so the protocol discloses these home advantages instead of correcting them.

## 2.6 Gap and positioning

The literature reports component metrics (F1 for lanes, mAP for objects, AbsRel for range) on benchmarks without Vietnamese roads, with latencies measured on desktop GPUs, and the open-source projects publish behaviour but no false-warning rate on a common set of drives. Nothing says how often a driver of a phone-based system would receive a false warning, whether such a system runs in real time on a mid-range phone, or which of its signals matter. Three limits make the gap hard to close: the size and ground-plane priors of monocular range are approximations, no local range ground truth exists, and the human labels of what counts as a threat are subjective. This thesis therefore invents no new network. It joins published components into one pipeline and asks whether it is which signals reduce false warnings without losing real threats (RQ1), how far the warning rule and its timing can go (RQ2), how the pipeline compares with the open-source systems of Table 2.2 under one protocol (RQ3), and whether it is feasible on a phone (RQ4). All protocols and gates are registered before the test data are scored, and a claim of one system being better than another is made only when a paired bootstrap interval excludes zero.

> **Findings.**
> - Published lane baselines reproduce within −0.44 to +1.04 F1 of their papers (Table 2.1), so the lane stack starts from a verified level.
> - Standards require an alert at TTC of 2.0 to 2.4 s, and field FCW studies treat false warnings as a deciding quality factor, but no published work reports false warnings per hour for a phone-only pipeline on a common drive set.
> - The open-source comparators (Table 2.2) publish behaviour only; the openpilot-derived FCW is learned and raised no onset in our test, so it cannot serve as a dashcam baseline.
