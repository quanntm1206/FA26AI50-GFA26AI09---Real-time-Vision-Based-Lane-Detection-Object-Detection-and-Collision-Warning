<table>
<colgroup>
<col style="width: 36%" />
<col style="width: 63%" />
</colgroup>
<thead>
<tr class="header">
<th><img src="media/image1.png" style="width:1.53846in;height:0.6in" /></th>
<th><blockquote>
<p><strong>MINISTRY OF EDUCATION AND TRAINING</strong></p>
</blockquote></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

| **FPT UNIVERSITY**                                                                                          |
|-------------------------------------------------------------------------------------------------------------|
| Capstone Project Document                                                                                   |
| Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance |

<table>
<colgroup>
<col style="width: 37%" />
<col style="width: 62%" />
</colgroup>
<tbody>
<tr class="odd">
<td colspan="2"><strong>&lt;Group Name&gt;</strong></td>
</tr>
<tr class="even">
<td><strong>Group Members</strong></td>
<td><p>&lt;Member name&gt; &lt;RollNo&gt; &lt;Student code&gt;</p>
<p>&lt;Member name&gt; &lt;RollNo&gt; &lt;Student code&gt;</p>
<p>&lt;Member name&gt; &lt;RollNo&gt; &lt;Student code&gt;</p>
<p>&lt;Member name&gt; &lt;RollNo&gt; &lt;Student code&gt;</p></td>
</tr>
<tr class="odd">
<td><strong>Supervisor</strong></td>
<td></td>
</tr>
<tr class="even">
<td><strong>Ext Supervisor</strong></td>
<td></td>
</tr>
<tr class="odd">
<td><strong>Capstone Project code</strong></td>
<td><strong>FA26AI71</strong></td>
</tr>
</tbody>
</table>

> \- Hanoi, \<month\>/\<year\> -

# **Table of Contents**

Acknowledgement 4

Definition and Acronyms 5

List of tables 7

List of figures 8

I. Project Introduction 9

1\. Overview 9

2\. Project Background 9

3\. Project Objective 10

4\. Problem Statement 10

5\. Significance of the Project 11

6\. Project Scope & Limitations 11

II\. Project Management Plan 12

1\. Team Work 12

2\. Project Management Approach 12

III\. Existing Systems/State of the Art 16

1\. Overview of the Field 16

2\. Historical Context 16

3\. Key Studies and Theories 16

4\. Technological Advancements 17

5\. Comparison of Existing Systems 17

6\. Gaps in the Literature/Technology 17

7\. Justification for the Project 17

IV\. Methodology 19

1\. Research Questions and Objectives 19

2\. Data Collection and Preprocessing 19

3\. Feature Selection and Engineering 20

4\. Model Training and Validation 20

5\. Evaluation Metrics 21

6\. Implementation Plan 21

7\. Ethical Considerations 21

V. System Design and Implementation 23

1\. AI Model Integration 23

2\. Data Flow and Processing 24

3\. Deployment Strategy 24

4\. Scalability and Maintenance 24

VI\. Results and Discussion 26

1\. Results and Analysis 26

2\. Discussion 30

3\. Recommendations 31

4\. Personal Reflection (Optional) 31

VII\. Conclusion 33

1\. Summary of Findings 33

2\. Contributions and Reflections on the Project 33

3\. Limitations and Future Work 33

VIII\. References 34

IX\. Appendices 37

Appendix A. Key numbers and their sources 37

Appendix B. Integration gate thresholds 37

Appendix C. Repository branches 37

Appendix D. Reproduction commands (examples) 38

# Acknowledgement

We would like to express our sincere gratitude to our supervisor, <span class="mark">\<Supervisor name\></span>, for the guidance, critical reviews and encouragement given throughout this capstone project. The two review rounds in October 2026 pushed us to replace single-seed claims with multi-seed evidence and to pre-register every evaluation, which shaped the methodology described in this document.

We also thank FPT University for the learning environment and resources, the authors of the open-source models, datasets and tools on which this work is built (CULane, BDD100K, KITTI, CARLA, Ultralytics, CLRNet, ONNX Runtime, LiteRT), and our families and friends for their support during the project. <span class="mark">\[CONFIRM: add or remove names\]</span>

# Definition and Acronyms 

The following acronyms and terms are used throughout this document.

| **Acronym**        | **Definition**                                                                      |
|--------------------|-------------------------------------------------------------------------------------|
| ADAS               | Advanced Driver Assistance System                                                   |
| AI                 | Artificial Intelligence                                                             |
| AP / AP7           | Average Precision; AP7 = pooled AP50 over the 7 safety classes used on the A73 data |
| BDD100K            | Berkeley DeepDrive 100K driving dataset                                             |
| CI                 | Confidence Interval (95 % unless stated otherwise)                                  |
| CLRNet             | Cross Layer Refinement Network (lane detector)                                      |
| CULane             | Large-scale lane detection benchmark (Pan et al., 2018)                             |
| DL / ML            | Deep Learning / Machine Learning                                                    |
| EP                 | Execution Provider (ONNX Runtime backend, e.g. CUDA, XNNPACK, NNAPI)                |
| F1                 | Harmonic mean of precision and recall                                               |
| FCW                | Forward Collision Warning                                                           |
| FP16 / FP32 / INT8 | 16-bit float / 32-bit float / 8-bit integer precision                               |
| FPS                | Frames Per Second                                                                   |
| GPU / NPU          | Graphics Processing Unit / Neural Processing Unit                                   |
| IDF1 / MOTA        | Identity F1 score / Multi-Object Tracking Accuracy                                  |
| IoU                | Intersection over Union                                                             |
| LDW                | Lane Departure Warning                                                              |
| LiteRT / TFLite    | Google on-device inference runtime (formerly TensorFlow Lite)                       |
| mAP50 / mAP50-95   | Mean AP at IoU 0.5 / averaged over IoU 0.5 to 0.95                                  |
| NMS                | Non-Maximum Suppression                                                             |
| ONNX / ORT         | Open Neural Network Exchange / ONNX Runtime                                         |
| p50 / p95          | 50th / 95th percentile of a latency distribution                                    |
| PM / PMP           | Project Manager / Project Management Plan                                           |
| PTQ / QDQ          | Post-Training Quantization / Quantize-Dequantize graph format                       |
| RFS                | Repeat-Factor Sampling                                                              |
| TRT                | NVIDIA TensorRT                                                                     |
| TTC                | Time To Collision                                                                   |
| UFLD               | Ultra-Fast Lane Detection                                                           |
| WBS                | Work Breakdown Structure                                                            |
| YOLO               | You Only Look Once (single-stage object detector family)                            |

# 

# List of tables 

Table 1: Project information 9

Table 2: Measurable project objectives 10

Table 3: Team structure and roles 12

Table 4: Communication plan 12

Table 5: Work breakdown structure 13

Table 6: Risk register (risks encountered and responses) 14

Table 7: Resources and budget 15

Table 8: Key studies and their relevance 16

Table 9: Comparison of existing approaches 17

Table 10: Datasets used in the project 19

Table 11: Lane training configurations (RTX 5060 Ti) 20

Table 12: Evaluation metrics 21

Table 13: Deployment targets 24

Table 14: Lane detection results on CULane (F1 %, IoU 0.5) 26

Table 15: Effect of Vietnamese fine-tuning on held-out A73 folds (paired session bootstrap 95 % CI) 27

Table 16: Phone-sized students on BDD100K val (544x960 TFLite FP16) 28

Table 17: Detector input-size sweep on Galaxy A73 28

Table 18: Sustained performance on Galaxy A73 with lane on (async lane, XNNPACK 4 threads, one run each) 29

Table 19: Recommendations for sustained real-time performance on the phone 31

# List of figures 

Figure 1: Actual project schedule reconstructed from repository history (grey = planned) 13

Figure 2: PC system architecture: parallel workers joined by frame_id 23

Figure 3: Per-frame processing in the Android prototype (AdasPipeline) 23

Figure 4: CULane test F1: published vs. reproduced (error bars: sd over 3 seeds) 26

Figure 5: CULane test F1 per scenario for the evaluated lane methods 27

Figure 6: Task 2 detector comparison on BDD100K val (640 px, seed 17) 27

Figure 7: E5 phone variants: accuracy vs. benchmark FPS on the Galaxy A73 28

Figure 8: Closed-loop collision avoidance in CARLA 29

Figure 9: Lane results per second over a 10-minute replay for each configuration 30

# I. Project Introduction

## 1. Overview

### 1.1 Project Information

***Table :** Project information*

| **Item**            | **Details**                                                                                                                                                            |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Project name        | Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance                                                            |
| Project code        | FA26AI71                                                                                                                                                               |
| Group name          | <span class="mark">\<Group Name\></span>                                                                                                                               |
| Members             | <span class="mark">\<Member name\></span> <span class="mark">\<RollNo\></span> <span class="mark">\<Student code\></span> (see the team structure table in Chapter II) |
| Supervisor          | <span class="mark">\<Supervisor name\></span>                                                                                                                          |
| External supervisor | <span class="mark">\<Ext Supervisor name\></span>                                                                                                                      |
| Duration            | 15 September 2026 - <span class="mark">\<final defence date\></span>                                                                                                   |
| Code repository     | github.com/quanntm1206/FA26AI71-vision-adas (roll-up branch release/fa26ai71-20261104)                                                                                 |
| Target hardware     | RTX 4060 laptop (PC runtime), Samsung Galaxy A73 / Snapdragon 778G (phone)                                                                                             |

### 1.2 Project Overview

This project builds and evaluates a camera-only driver-assistance system that, from a single forward-facing camera, detects lane boundaries, detects and tracks road users, estimates their distance and time to collision (TTC), and derives forward-collision (FCW) and lane-departure (LDW) events. Two deployment targets are studied: a Windows laptop with an RTX 4060 GPU, and a mid-range Android phone (Samsung Galaxy A73) mounted behind the windscreen.

The work is organised in three technical tracks that are integrated through versioned data contracts: (i) lane detection, where six methods from Canny-Hough to CLRNet were benchmarked on CULane with three seeds; (ii) object detection and tracking, where YOLOv8s, YOLOv10s and YOLO11s were compared on BDD100K, fine-tuned on Vietnamese dash-cam data and distilled into phone-sized students; and (iii) range, TTC and warning logic, evaluated on KITTI and in closed-loop CARLA simulation. The phone track adds an Android application with a thermal-aware scheduler.

The remainder of the document follows the FPT capstone structure: Chapter II presents the management plan, Chapter III reviews the state of the art, Chapter IV describes data, models and evaluation protocol, Chapter V the system design and deployment, Chapter VI the measured results and their discussion, and Chapter VII the conclusions and future work. Appendices list the key numbers with their source files.

## 2. Project Background

Road traffic in Vietnam is dense and heterogeneous: motorcycles, riders and small vehicles dominate, lane markings are frequently worn or missing, and night or rain conditions are common. Most commercial ADAS features rely on dedicated radar or stereo camera hardware fitted to recent car models, which leaves the large existing fleet without assistance. A smartphone or low-cost dash-cam with a vision model is an attractive alternative because the hardware is already in the car.

Public benchmarks such as CULane \[1\] and BDD100K \[2\] make it possible to train strong lane and object models, but they are recorded in China and the United States. Their class balance (few motorcycles and riders, many distant cars) and their scenes differ from Vietnamese roads, so accuracy on the benchmark does not guarantee useful warnings locally. In addition, Circular 38/2024 \[3\] links the safe following distance to speed (for example about 44 m at 50 km/h, 56 m at 60 km/h and 86 m at 80 km/h), which defines how far ahead the perception must remain reliable.

The project was therefore chosen to answer a practical question: how much of a camera-only ADAS pipeline can run in real time on affordable hardware, and how well does it work on Vietnamese roads, when every claim is backed by reproducible, pre-registered measurements rather than single runs.

## 3. Project Objective

The overall objective is to deliver a reproducible research prototype of a real-time, camera-only lane, object and collision-warning pipeline, together with an evidence base that explains which configuration should be used on which device. The measurable objectives, fixed in the integration requirements before the final experiments, are listed in the table below.

***Table :** Measurable project objectives*

| **ID** | **Objective**                                      | **Target / gate**                                                                                           |
|--------|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| O1     | Lane detection accuracy on CULane                  | Reproduce published F1 within about 1 point; select by validation only                                      |
| O2     | Object detection on BDD100K and on Vietnamese data | Select detector by BDD val mAP50-95; improve AP7 on held-out A73 fold                                       |
| O3     | PC detector latency (RT-01)                        | Detector total p95 \<= 12 ms on RTX 4060                                                                    |
| O4     | PC end-to-end real time (INT-01)                   | \>= 29.5 FPS, end-to-end p95 \<= 66 ms, dropped frames \<= 1 %                                              |
| O5     | Range / TTC quality                                | KITTI AbsRel and TTC MAE reported; FCW recall and false alarms in CARLA                                     |
| O6     | Phone deployment (E5)                              | Phone detector mAP50 \>= 0.5673 (G1); phone/PC parity \>= 0.95; sustained FPS reported under thermal limits |
| O7     | Reproducibility                                    | Seeds 17/29/43, pre-registered protocols, SHA-256-pinned artifacts, scripted gates                          |

## 4. Problem Statement

The problem addressed is to obtain lane, object, distance and TTC information from a single monocular camera, quickly enough and reliably enough to produce useful driver warnings, on hardware that a typical Vietnamese driver can afford. Four specific challenges make this difficult:

- **Domain shift.** Models trained on CULane and BDD100K meet different traffic composition, lane-marking quality and camera mounting on Vietnamese roads; labelled local data is scarce and costly to produce.

- **Real-time budget.** A 30 FPS camera leaves 33 ms per frame. Running a detector, a tracker, a lane model, a depth model and the warning logic concurrently exceeds this budget on a laptop GPU, and much more so on a phone.

- **Sustained performance on phones.** A phone can run a model fast for one or two minutes, but heat then forces the operating system to throttle; sustained throughput, not peak latency, determines usefulness.

- **Trustworthy evaluation.** Small differences between models are easily within seed noise, and warning quality (missed collisions, false alarms) is not captured by mAP or F1 alone.

## 5. Significance of the Project

**Practical significance.** The project shows, with measured numbers, which parts of an ADAS pipeline are already feasible on a mid-range phone (a YOLO11n detector at 9.6 FPS sustained for 10 minutes) and which are not yet (a CLRNet lane model on the phone CPU heats the device to its SEVERE thermal state within two to three minutes). This gives a concrete engineering roadmap for low-cost driver assistance in Vietnam.

**Scientific significance.** The work contributes a multi-seed, pre-registered comparison of lane and object detectors, a Vietnamese dash-cam evaluation set with privacy blurring and session-level folds, and an honest record of negative results (for example the PC pipeline missing the 29.5 FPS gate, INT8 failures on the phone GPU and detector-depth fusion not improving range). These results are useful to other student and research teams who would otherwise repeat the same experiments.

**Social significance.** Rear-end and lane-change collisions are among the most frequent crash types; a warning system that runs on existing phones could reach drivers of older vehicles who have no ADAS today, provided its limitations are clearly communicated.

## 6. Project Scope & Limitations

**In scope:**

- Monocular lane detection (CULane-style, up to 4 lanes), lane-marking type and lane events (near, crossing, lane change, solid-line violation).

- Object detection of 10 BDD100K classes (7 safety classes evaluated), multi-object tracking, vehicle-type classification, monocular range and TTC estimation, FCW logic.

- Offline and replayed-video evaluation on CULane, BDD100K, KITTI, CARLA and a Vietnamese A73 drive; a PC live prototype and an Android prototype on the Galaxy A73.

**Out of scope and limitations:**

- The system never controls the vehicle and makes no field-safety claim; warnings stay OFF by default in the released prototype and must not be enabled on a real car.

- Vietnamese evaluation data come from a single day and a single route (Saigon - Vung Tau, 4 October 2026); part of the labels are agent-generated and marked provisional.

- The BDD100K test split and the sealed integration test set are never used for model selection.

- The Galaxy Tab S9 FE target named in the phone-model study was not measured; all phone numbers are from one Galaxy A73 and mostly from video replay rather than the live camera.

# II. Project Management Plan

## 1. Team Work

### 1.1 Team Structure and Roles

The team is organised by technical track, with one owner per track and one member acting as integration and contract owner. Roles below are reconstructed from the assignment documents (docs/assignments/) and commit history of the repository. <span class="mark">\[CONFIRM: member list, leader and roles\]</span>

***Table :** Team structure and roles*

| **Member**                                                                         | **Role**                                                                                            | **Main responsibilities**                                                                                                                                             |
|------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Nguyen Tran Minh Quan <span class="mark">\<RollNo\></span>                         | Team leader <span class="mark">\[CONFIRM\]</span>, lane track owner, integration and contract owner | Lane baselines (Canny-Hough, UFLD, LaneATT, RESA, LSTR, CLRNet), shared data contracts and gates, final integration, Android application, phone benchmarking, reports |
| Triet <span class="mark">\<full name\></span> <span class="mark">\<RollNo\></span> | Detection and tracking track                                                                        | YOLO family training and selection, ByteTrack / BoT-SORT tracking, vehicle-type classifier <span class="mark">\[CONFIRM\]</span>                                      |
| Khang <span class="mark">\<full name\></span> <span class="mark">\<RollNo\></span> | Depth, range and TTC track                                                                          | Depth Anything V2 / Metric3D / UniDepth comparison, GeoDepth range estimator, TTC methods, CARLA scenarios, fusion hook and prototype pipeline v1-v2.2                |
| <span class="mark">\<Member 4, if any\></span>                                     | <span class="mark">\<Role\></span>                                                                  | <span class="mark">\<Responsibilities\></span>                                                                                                                        |

Ownership rules are written into the repository: each member works on their own branches (\<area\>/\<type\>-\<topic\>), protected files (contracts, splits, class order, evaluators) can only be changed through a proposal approved by the contract owner, and every hand-off is checked by the automated gate script gates/gate_handoff.py.

### 1.2 Communication Plan

***Table :** Communication plan*

| **Channel**                                                              | **Participants**  | **Frequency**                                            | **Content**                                                                |
|--------------------------------------------------------------------------|-------------------|----------------------------------------------------------|----------------------------------------------------------------------------|
| Team meeting <span class="mark">\[CONFIRM\]</span>                       | All members       | Weekly <span class="mark">\[CONFIRM\]</span>             | Progress per track, blockers, next tasks                                   |
| Supervisor meeting <span class="mark">\[CONFIRM\]</span>                 | Team + supervisor | Weekly / bi-weekly <span class="mark">\[CONFIRM\]</span> | Review of results, scope decisions                                         |
| Formal reviews                                                           | Team + supervisor | Task 2 review (16 Oct 2026), Review 2 (late Oct 2026)    | Report and demo; findings logged as C/M/N items and tracked to closure     |
| Chat group <span class="mark">\[CONFIRM: Zalo/Discord/Messenger\]</span> | All members       | Daily                                                    | Quick coordination                                                         |
| GitHub repository                                                        | All members       | Continuous                                               | Branches, commits, protocol JSONs, reports, hand-off packages              |
| Shared drive                                                             | All members       | As needed                                                | Large artifacts (weights, videos) excluded from git, referenced by SHA-256 |

## 2. Project Management Approach

### 2.1 WBS

The work breakdown follows the original plan (lock data and contracts, environment, baseline screening, confirmation with seeds and bootstrap, full pipelines, report and demo) and was extended after the Task 2 review with Vietnamese fine-tuning and the phone track. The figure below shows the actual schedule reconstructed from commit dates, and the following table describes each work package.

<img src="media/image2.png" style="width:6in;height:2.61818in" />

***Figure :** Actual project schedule reconstructed from repository history (grey = planned)*

***Table :** Work breakdown structure*

| **WBS** | **Work package**                                       | **Outputs**                                                                        | **Owner**                                   |
|---------|--------------------------------------------------------|------------------------------------------------------------------------------------|---------------------------------------------|
| 1       | Planning and contracts (15-21 Sep)                     | Assignment bundles, data contract v1/v2, class mapping, gate thresholds            | Quan                                        |
| 2       | Environment and baselines (18-28 Sep)                  | Conda/Docker environments, smoke tests, baseline screening                         | All                                         |
| 3       | Lane track (21 Sep - 25 Oct)                           | 6-model CULane screen, 3-seed confirmation, ONNX export, marking type, lane events | Quan                                        |
| 4       | Object track (2-17 Oct)                                | YOLOv8s/v10s/11s on BDD100K, tracking protocol, TensorRT engines                   | Triet <span class="mark">\[CONFIRM\]</span> |
| 5       | Depth / TTC / CARLA (2-11 Oct)                         | GeoDepth range, TTC methods, CARLA scenarios, prototype v1-v2.2                    | Khang                                       |
| 6       | Vietnamese data (4-20 Oct)                             | A73 drive (4.3 h), blurring, GT1-GT4w2 labels, folds A/B                           | All <span class="mark">\[CONFIRM\]</span>   |
| 7       | Task 2 report and review (7-16 Oct)                    | Report, demo, review findings C1-C4 / M1-M13 / N1-N19                              | All                                         |
| 8       | Fine-tuning and Review 2 (18-28 Oct)                   | D4/R1 fine-tunes with bootstrap CIs, repro pack                                    | Quan                                        |
| 9       | Phone track E5 (30 Oct - 4 Nov)                        | yolo11n / yolo26n students, A73 benchmark, lane thermal policy                     | Quan                                        |
| 10      | Release and final documents (1-4 Nov, then to defence) | Branch tidy, release roll-up, final report, slides, Android MVP (15 Nov target)    | All                                         |

### 2.2 Risk Management

Risks were tracked through the review findings and the deviation logs of each protocol. The table below lists the risks that actually occurred and the responses taken.

***Table :** Risk register (risks encountered and responses)*

| **Risk**                      | **Impact**                                                               | **Response / mitigation**                                                                                |
|-------------------------------|--------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Phone thermal throttling      | A73 reaches SEVERE in 110-190 s with lane on; FPS collapses              | Thermal policy v2-v6 studied; v4 adopted; lane moved to its own thread; roadmap to move lane off the CPU |
| Real-time gate missed on PC   | INT-01 FAIL (17.9 FPS on RTX 4060)                                       | TensorRT FP16, depth every 3rd frame, process workers; documented as limitation                          |
| INT8 accuracy loss            | YOLO head broke boxes (43 % matched); phone INT8 GPU parity fail         | Conv-only QDQ (94 % match); FP16 kept on phone GPU                                                       |
| Evaluation / parity bugs      | Wrong schema gave mAP 0; seg checkpoint scored as box model              | Parity tests phone vs PC replica, schema checks in gates                                                 |
| Out-of-memory                 | WSL OOM in INT8 calibration; CUDA OOM in training                        | Calibration set 500 -\> 300 images; documented batch fallback ladder                                     |
| Data scarcity / label quality | One-day Vietnamese data; agent labels unverified                         | Session-level folds, 850-frame embargo set, provisional flags, human review GT3c                         |
| Privacy                       | Unblurred frames risk; about 1,700 frames sent to an LLM before blurring | EgoBlur blurring before data leaves the PC; practice stopped and recorded                                |
| Protocol violations           | Test set scored more than once in Task 2 (finding C1)                    | Pre-registration, test-once rule, amendments append-only                                                 |
| Environment drift             | CPU ORT silently replaced GPU build; invalid FCW run                     | Pinned environments, run discarded and repeated                                                          |

### 2.3 Quality Management

- **Pre-registration.** Every main experiment has a protocol JSON or Markdown file (gates, selection rule, seeds) committed before measurement; later changes are appended as amendments, never edited.

- **Statistics.** Three seeds (17/29/43) for key models, paired session bootstrap with 2,000 resamples \[4\] for AP7 differences, Welch t-test \[5\] for lane F1.

- **Test-once rule.** Model selection uses validation data only; CULane test and the A73 held-out fold are opened once per frozen (SHA-256) checkpoint.

- **Automated gates and tests.** About 279 pytest files (lane, depth, risk, validation, app) and 53 Android JVM tests; recorded runs include 260 passed / 1 skipped for the gate tests and 533 passed / 4 skipped for the lane tests.

- **Parity checks.** Every exported model is compared with its PC reference (box match \>= 0.95, lane match \>= 0.95) before phone results are accepted.

- **Traceability.** Every number in the reports is linked to a source file (docs/key_numbers.json, docs/ARTIFACTS.md); the object report alone checks 250 numbers automatically.

### 2.4 Budget and Funding (Optional)

The project used hardware already owned by team members and free cloud resources; no external funding was received. <span class="mark">\[CONFIRM: costs\]</span>

***Table :** Resources and budget*

| **Resource**                                | **Use**                              | **Cost**                                                                       |
|---------------------------------------------|--------------------------------------|--------------------------------------------------------------------------------|
| Laptop with RTX 4060                        | Final PC runtime and gates           | Existing hardware                                                              |
| Desktop with RTX 5060 Ti 16 GB              | Training and benchmarking            | Existing hardware                                                              |
| Samsung Galaxy A73 + Polaroid B305 dash-cam | Data collection and phone benchmarks | Existing hardware                                                              |
| Kaggle notebooks                            | Additional training                  | Free tier                                                                      |
| Data-collection trip (fuel, tolls)          | A73 drive, 201 km                    | <span class="mark">\<amount\></span> VND <span class="mark">\[CONFIRM\]</span> |

### 2.5 Change Management Process

- Changes to protected artifacts (data contracts, splits, class order, evaluators, protocol files) require a written proposal with a migration note and a regression test, approval by the contract owner, and a simultaneous update of all track bundles.

- Changes to an experiment after registration are recorded as timestamped amendments or deviations (for example lifting the app thermal caps for stream benchmarks, or reducing INT8 calibration to 300 images after OOM).

- Hyper-parameters in training protocols may not be changed by individual runs; the only allowed exception is lowering the batch size on CUDA out-of-memory, which is logged automatically.

- Branches follow \<area\>/\<type\>-\<topic\>; force-push is forbidden; retired branches are preserved as archive tags with a rename map.

### 2.6 Closure and Evaluation

Closure consists of freezing the release branch (release/fa26ai71-20261104), publishing the reproduction pack (30 training runs with configs and commands), generating the artifact index and key-number files, and writing the final reports. Each track records its lessons learned; the main ones are summarised in Chapter VI (Personal Reflection) and Chapter VII. Review findings from the supervisor are tracked to closure in the object report (section 15). <span class="mark">\[CONFIRM: final defence and hand-over steps\]</span>

# III. Existing Systems/State of the Art

## 1. Overview of the Field

Vision-based ADAS perception combines several computer-vision tasks: lane detection, object detection and multi-object tracking, monocular distance estimation, and the decision logic that turns these into warnings such as FCW and LDW. Research benchmarks evaluate each task separately (CULane F1 for lanes \[1\], mAP on BDD100K \[2\] or KITTI \[6\] for objects, AbsRel for depth), whereas a product is judged on end-to-end behaviour: warning recall, lead time, false alarms per hour and sustained frame rate on the target device. This project sits at the junction of the two views: it reuses state-of-the-art models but evaluates them as one system on low-cost hardware.

## 2. Historical Context

Early lane detectors used hand-crafted edges and line fitting, typically Canny edge detection \[7\] followed by the Hough transform \[8\]. Deep segmentation approaches such as SCNN \[1\] and LaneNet \[9\] improved robustness but were slow. From 2020, formulations designed for speed appeared: row-anchor classification in UFLD \[10\] and UFLDv2 \[11\], anchor-based detection with attention in LaneATT \[12\], feature-shift aggregation in RESA \[13\], transformer curve regression in LSTR \[14\], and cross-layer refinement in CLRNet \[15\] and CLRerNet \[16\], which define the current accuracy level on CULane (about 80-81 F1).

Object detection moved from two-stage detectors to single-stage YOLO detectors \[17\]. The Ultralytics YOLOv8 \[18\] and YOLO11 \[19\] families, YOLOv10 with NMS-free training \[20\] and the latest YOLO26 \[21\] trade accuracy and latency through n/s/m/l/x sizes. Tracking-by-detection methods such as ByteTrack \[22\] and BoT-SORT \[23\] associate boxes over time with Kalman filters \[24\]. For distance, classical monocular ACC estimated range and TTC from image scale \[25\] and ground-plane geometry \[26\]; recent foundation models (Depth Anything V2 \[27\], Metric3D \[28\], UniDepth \[29\]) predict metric depth directly.

## 3. Key Studies and Theories

***Table :** Key studies and their relevance*

| **Study**                                        | **Key idea**                                                                                    | **Relevance to this project**                                                   |
|--------------------------------------------------|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| UFLD / UFLDv2 \[10\], \[11\]                     | Lane detection as row-wise (and column-wise) classification over a coarse grid; very cheap head | Fast baseline; candidate for a GPU-friendly phone student                       |
| LaneATT \[12\]                                   | Line anchors with attention over pooled features                                                | Strong mid-accuracy baseline                                                    |
| CLRNet \[15\]                                    | Lane priors refined across feature levels with ROI gathering and Line IoU loss                  | Selected lane model (best F1); its ROI-gather head is the main phone bottleneck |
| YOLOv8 / YOLO11 / YOLOv10 \[18\], \[19\], \[20\] | Single-stage anchor-free detectors with decoupled heads                                         | Detector candidates; YOLOv8s chosen on PC, yolo11n on phone                     |
| ByteTrack / BoT-SORT \[22\], \[23\]              | Associate high- and low-score boxes; camera-motion compensation                                 | Tracking for TTC and lead-vehicle selection                                     |
| Scale-change TTC \[25\]                          | TTC from the rate of change of object image size                                                | Basis of the scale-based FCW (Kalman on ln box height)                          |
| Repeat-factor sampling \[30\]                    | Oversample images containing rare classes                                                       | Counter class imbalance of BDD100K (riders, bicycles)                           |
| Integer quantization \[31\], \[32\]              | INT8 inference with calibration or QAT                                                          | Phone acceleration; explains INT8 head failures                                 |

## 4. Technological Advancements

Three technology trends directly shape the project. First, inference runtimes: NVIDIA TensorRT \[33\] compiles FP16 engines that cut the YOLOv8s detector p95 latency from 17.2 ms (PyTorch) to 7.7 ms on the RTX 4060 laptop; ONNX Runtime \[34\] provides portable CPU/GPU execution; LiteRT \[35\] offers GPU delegates and new NPU paths on Android, while Android NNAPI has been deprecated since Android 15 \[36\].

Second, mobile neural accelerators: published Qualcomm AI Hub measurements \[37\] show YOLOv8 and YOLO11 detectors running in about 1-2 ms with INT8 on flagship Snapdragon NPUs, roughly three to four times faster than FP16, which suggests that the hardware limit on phones is moving from compute to heat and data movement. Third, multi-task perception networks such as YOLOP \[38\] and YOLOPv2 \[39\] share one backbone for detection, drivable area and lanes, reducing total computation compared with separate models.

## 5. Comparison of Existing Systems

***Table :** Comparison of existing approaches*

| **Approach / system**                        | **Strengths**                              | **Weaknesses**                                                                | **Position of this project**                            |
|----------------------------------------------|--------------------------------------------|-------------------------------------------------------------------------------|---------------------------------------------------------|
| Commercial ADAS (radar + camera, OEM)        | Validated, robust, integrated with braking | Only on new vehicles, expensive, closed                                       | Not a substitute; research prototype only               |
| Aftermarket dash-cam ADAS apps               | Cheap, use existing phone                  | Rarely published accuracy; little evidence on Vietnamese roads                | Provides measured accuracy and sustained FPS on a phone |
| Separate SOTA models (CLRNet + YOLO + depth) | Best per-task accuracy                     | Compute adds up; 17.9 FPS on RTX 4060 in our pipeline                         | Adopted on PC; quantified cost                          |
| Multi-task nets (YOLOP, YOLOPv2)             | One backbone; high FPS on GPU              | Lane output as segmentation, not CULane-style curves; trained on BDD100K only | Considered for future work                              |
| Fast lane nets (UFLD / UFLDv2)               | Very low latency, export-friendly          | Lower F1 (UFLD-R18 69.4 on CULane test in our runs)                           | Baseline; candidate phone student                       |

## 6. Gaps in the Literature/Technology

- **Local data.** Public lane and detection benchmarks contain little Vietnamese traffic; there is no public, privacy-processed Vietnamese dash-cam evaluation set with session-level splits.

- **System-level evaluation.** Papers report per-task accuracy and GPU latency; few report warning recall, lead time and false alarms of a complete camera-only pipeline.

- **Sustained phone performance.** Mobile benchmarks report short runs on flagship devices; thermal throttling over 10-20 minutes on mid-range phones, and how scheduling policies affect it, is rarely measured.

- **Statistical rigour.** Many comparisons rely on a single seed, although the differences between modern detectors are often smaller than seed noise.

## 7. Justification for the Project 

The project addresses these gaps by (i) reproducing state-of-the-art lane and object models under a common, pre-registered protocol with three seeds; (ii) collecting and blurring a Vietnamese evaluation set and measuring the effect of local fine-tuning with paired bootstrap confidence intervals; (iii) evaluating the integrated pipeline at warning level in KITTI, CARLA and real driving; and (iv) measuring sustained, thermally limited performance on a mid-range phone. Rather than proposing a new network, the contribution is a carefully measured system and a decision basis for deploying it, including the negative results.

# IV. Methodology

## 1. Research Questions and Objectives 

- **RQ1.** Which lane detector offers the best accuracy-latency trade-off on CULane, and do our reproductions match the published results across seeds?

- **RQ2.** Which YOLO detector should be used on BDD100K, and how much does fine-tuning on Vietnamese dash-cam data improve detection on held-out Vietnamese sessions?

- **RQ3.** How accurate are monocular range and TTC, and how well does the resulting FCW avoid collisions and limit false alarms?

- **RQ4.** Can the integrated pipeline meet real-time targets on an RTX 4060 laptop and on a Galaxy A73, and what limits sustained throughput on the phone?

## 2. Data Collection and Preprocessing

***Table :** Datasets used in the project*

| **Dataset**                      | **Use**                               | **Size / split**                                                                                                                 |
|----------------------------------|---------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| CULane \[1\]                     | Lane training and evaluation          | 133,235 images, 1640x590: train 88,880 / val 9,675 / test 34,680; 9 test scenarios                                               |
| BDD100K detection \[2\]          | Object training and validation        | YOLO pack v2: train 69,863 / val 10,000 (10 classes); test never used                                                            |
| BDD100K lanes                    | Lane-marking type classifier          | Images 1-1,500 calibration, 1,501-60,000 train, 60,001-69,863 locked test (3,637 test images with an ego lane, 7,209 boundaries) |
| KITTI tracking / object \[6\]    | Tracking, range, TTC                  | Selection on sequences 0000-0010, report on 0011-0020                                                                            |
| CARLA 0.9.16 \[40\]              | Lane crossing, TTC, closed-loop FCW   | 8 maps; one-shot test maps Town11/12/13/13x                                                                                      |
| CompCars \[41\] + MIO-TCD \[42\] | Vehicle-type classifier               | Public fine-grained vehicle images                                                                                               |
| A73 Vietnamese drive (own)       | Evaluation; fine-tuning (object only) | 15 sessions, 4.31 h, 461,014 frames at 1920x1080, 201 km; plus 161 min dash-cam                                                  |

**Own data collection.** On 4 October 2026 a Samsung Galaxy A73 was mounted behind the windscreen (camera height about 1.4-1.5 m) together with a Polaroid B305 dash-cam for a Saigon - Vung Tau round trip. From this drive a 597-frame evaluation pack was built (400 A73 + 197 dash-cam frames, 129 at night), grouped into 33 sessions and split by session into fold A (298 frames) and fold B (299 frames), so that a model fine-tuned on one fold is always tested on unseen sessions. A silver training pool of 6,064 teacher-labelled frames excludes any frame within 60 s of an evaluation frame, and an embargo set of 850 frames was never labelled or scored.

**Labelling.** Ground truth was built in stages: GT1 (initial), GT3c (human review), GT4 (+2,619 agent verdicts adding 1,687 objects) and GT4w2 (+409 agent verdicts). Results that depend on agent-labelled objects are reported as provisional, and every AP7 number names its truth set.

**Preprocessing.** Lane images are cropped below row 270 of the 1640x590 CULane frame and resized to 800x320 for CLRNet (288x800 for UFLD, 360x640 for LaneATT). BDD100K labels were converted to YOLO format; the first pack was rejected after validation showed that it lacked pedestrian, motorcycle and bicycle boxes. Near-duplicate checks with 256-bit dHash found 0 true duplicates between CULane train and test. Faces and number plates in all 597 + 6,064 Vietnamese frames were blurred with EgoBlur \[43\] (4,301 faces and 13,110 plates) before any data left the collection PC.

## 3. Feature Selection and Engineering

As the models are end-to-end deep networks, feature engineering concerns the input representation, class design and augmentation rather than hand-made features:

- **Class design.** The detector predicts 10 BDD100K classes; evaluation uses 7 safety classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle). For warning logic, rider and bike boxes are grouped into one two-wheeler unit and traffic lights / signs are ignored (contract class_mapping_v2).

- **Class balance.** Repeat-factor sampling \[30\] on BDD100K (78,904 sampled lines) increases the frequency of rare classes; for lane-marking types, oversampling was tested and gave no benefit.

- **Augmentation.** Object: HSV jitter (0.015/0.7/0.4), translate 0.1, scale 0.5, horizontal flip 0.5, mosaic 1.0, no mixup. Lane (CLRNet): horizontal flip, channel shuffle, brightness 0.85-1.15, hue/saturation +-10, motion/median blur and affine translation +-10 %.

- **Geometric features for range.** The range estimator uses the box height together with a per-vehicle-type height prior (Z = f\*H/h), the camera profile (height, pitch, focal length) and a per-frame horizon estimated from vehicle boxes \[26\].

## 4. Model Training and Validation

**Lane models.** Six lane methods were screened on CULane validation with seed 17 (CLRNet 0.806, RESA-R50 0.781, LaneATT 0.760, UFLD 0.740, LSTR 0.595, Canny-Hough 0.121 F1). The three best ResNet-18 \[44\] models were then trained with seeds 17/29/43 using the configurations below; the last epoch of the paper recipe is kept, frozen by SHA-256 on validation, and the test set is opened once per checkpoint.

***Table :** Lane training configurations (RTX 5060 Ti)*

| **Model**   | **Optimizer / LR** | **Schedule**        | **Epochs / batch** | **Input**        |
|-------------|--------------------|---------------------|--------------------|------------------|
| UFLD-R18    | SGD 0.1            | multi-step (25, 38) | 50 / 32            | 288x800          |
| LaneATT-R18 | Adam 3e-4          | cosine              | 15 / 8             | 360x640          |
| CLRNet-R18  | AdamW 6e-4         | cosine              | 15 / 16            | 320x800, cut 270 |

**Object models.** The Task 2 protocol trains YOLOv8s, YOLOv10s, YOLO11s and YOLOv10n from COCO weights at 640 px for 50 epochs (SGD, lr0 0.01, batch 16, seed 17) and selects by BDD100K val mAP50-95. YOLOv8s was then fine-tuned at 960 px with repeat-factor sampling (model D1, 12 epochs, lr0 0.002, seeds 17/29/43). Vietnamese fine-tunes add the A73 silver pool of one fold and are tested on the other fold: D4-7c (960 px) and R1 (the D4-7c recipe at 1280 px).

**Phone students (E5).** Nano models (yolo11n with 2.59 M parameters and yolo26n with 2.51 M) were trained on BDD100K at 960 px, optionally with A73 fold A data (run D-d), exported to TFLite FP16 at 544x960 and validated against gate G1 (TFLite mAP50 on 7 classes \>= 0.5673). For lanes on the phone, CLRNet-R18 was exported to ONNX (opset 18) at 800x320 and 640x256, with an INT8 variant quantised on the backbone and neck only.

**Range, TTC and warnings.** Range combines size priors with a small residual MLP and inverse-variance cue fusion, followed by a per-track Kalman filter; TTC uses the scale change of the tracked box. Tracker selection (ByteTrack vs BoT-SORT) is done on KITTI sequences 0000-0010 and reported on 0011-0020.

## 5. Evaluation Metrics

***Table :** Evaluation metrics*

| **Task**            | **Metric**                                                        | **Definition / notes**                                                                                   |
|---------------------|-------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Lane                | CULane F1                                                         | Official evaluator, IoU 0.5 with 30 px lane width; also precision, recall and per-scenario F1            |
| Object (BDD100K)    | mAP50, mAP50-95                                                   | COCO-style AP over 10 classes or 7 safety classes                                                        |
| Object (Vietnamese) | AP7                                                               | Pooled AP50 over 7 safety classes, conf \>= 0.25, IoU 0.5; paired session bootstrap CI (2,000 resamples) |
| Tracking            | IDF1, MOTA                                                        | KITTI report split                                                                                       |
| Range / TTC         | AbsRel, TTC MAE                                                   | KITTI; median absolute relative error and TTC mean absolute error                                        |
| Warnings            | Event recall / precision / F1, lead time, false onsets per 10 min | CARLA scenarios and A73 drives                                                                           |
| Closed loop         | Collision-avoidance rate                                          | CARLA: warning TTC \< 3.5 s for 2 frames, 1.2 s driver reaction                                          |
| Runtime             | p50 / p95 latency, FPS, dropped frames                            | Per stage and end-to-end; sustained FPS over 10 min on phone                                             |
| Deployment          | Parity                                                            | Fraction of boxes / lanes matching the PC reference (\>= 0.95)                                           |
| Thermal             | Time to SEVERE, seconds at SEVERE, skin temperature               | Android thermal status and headroom API \[45\]                                                           |

## 6. Implementation Plan

- **Languages and frameworks.** Python 3.10-3.12 with PyTorch (torch 2.11, CUDA 12.8), Ultralytics 8.4.171 for training and 8.4.82 for TFLite export, official CLRNet / UFLD / LaneATT / RESA code pinned by commit, OpenCV.

- **Inference.** TensorRT FP16 engines for the PC detector, ONNX Runtime (CUDA EP on PC; CPU with XNNPACK on Android) for lanes, LiteRT 1.4.2 GPU delegate for the phone detector.

- **Android.** Kotlin 2.0, CameraX 1.4.1 \[46\], minSdk 29, arm64-v8a; four product flavours, the proto flavour being the ADAS prototype.

- **Environments.** Conda environment files per track (envs/\*.yml), a digest-pinned Docker image for the fine-tuning machines, and a separate export virtual environment.

- **Process.** Experiments are pre-registered, run by scripts (push_bench.ps1, lane_fps_stats.py, gate scripts) and summarised in versioned reports under docs/reports/.

## 7. Ethical Considerations

**Privacy.** Dash-cam video contains faces and number plates of road users who did not consent. The team blurred all evaluation and training frames with EgoBlur before data left the collection PC, keeps raw video out of git, and follows Vietnam's Law 91/2025/QH15 on personal data protection \[47\] and Decree 356/2025 \[48\], which apply from 1 January 2026. The record also shows a lapse: about 1,700 unblurred A73 frames were sent to a large language model for labelling during Task 2; the practice was stopped and documented. Open items are a written retention and deletion policy and a licence check for BDD100K crops sent to external services.

**Safety and honesty of claims.** The prototype is an offline research system. Warnings are OFF by default, the system never actuates the vehicle, and reports state confidence intervals, provisional labels and failed gates explicitly so that results are not over-interpreted.

**Licences and fairness.** BDD100K and CULane are used for non-commercial research only; CARLA code is MIT licensed. Evaluation per class and per scenario (for example night, no-line, curve) is reported so that weak conditions are visible rather than hidden in an average.

# V. System Design and Implementation

## 1. AI Model Integration

**PC runtime.** On the PC each model runs in its own worker (lane, object, depth/range). Workers read the same frame stream and write results tagged with frame_id and a monotonic timestamp; a fusion stage joins them by frame_id. ONNX Runtime and CUDA calls release the Python GIL, so the workers overlap on the GPU. Results older than 300 ms are marked stale, and the system fails closed: an unknown lane is treated as not in the ego path, a missing model yields model_unavailable, and an exception in the fusion hook is logged as FUSION_HOOK_ERROR without stopping the run.

**Interfaces.** Data exchange is defined by versioned JSON schemas in contracts/: lane_frame_v1, track_frame_v1, depth_frame_v1, corridor_frame_v1 and track_range_risk_v1, with a camera profile and class mapping. Contract v2 fixes the conventions (vehicle frame x-forward / y-left, JSON null for unknown values, mandatory reason codes). The fusion hook has the signature hook(frame, track_row, lane_row, lane_ground, depth, ages_ms), which allowed the depth track to plug its risk logic into the shared runtime.

<img src="media/image3.png" style="width:6in;height:2.29091in" />

***Figure :** PC system architecture: parallel workers joined by frame_id*

**Android integration.** On the phone, AdasPipeline runs detection, range, tracking, lane, marking type, lane events, lead selection and safe-gap / TTC assessment for each frame, as shown in the figure below. In the lane-optimised build the lane model runs asynchronously on its own thread and always takes the latest frame, while a ThermalPolicy reads the Android thermal status and headroom to cap the frame rate and decide how often the lane model runs (laneEveryNth).

<img src="media/image4.png" style="width:6in;height:1.96364in" />

***Figure :** Per-frame processing in the Android prototype (AdasPipeline)*

## 2. Data Flow and Processing

- **Input.** Camera frames (CameraX, 1280x720 RGBA on the phone) or video files with presentation timestamps, forced to be strictly increasing; frames arriving while the pipeline is busy are dropped (admission control with at most two frames in flight on the PC).

- **Object path.** YOLOv8s at 960 px (TensorRT FP16) with BoT-SORT on the PC, yolo11n 544x960 (LiteRT GPU FP16) with an IoU tracker on the phone; vehicle types are voted per track (first frame, then at most every 5th appearance, stop after 3 agreeing results, box \>= 48 px).

- **Lane path.** A CULane-aspect crop is fed to CLRNet-R18 (fallback UFLD-R18); lanes are projected to the ground plane with the camera profile, an ego corridor is built and lane events are derived with constants from lane_events_protocol_v1.json.

- **Range and risk.** Size-prior range (with optional depth every 3rd frame on the PC), Kalman smoothing per track, lead-vehicle selection in the ego lane, TTC from scale change, safe-gap rule based on Circular 38/2024 \[3\] distances.

- **Output.** Overlay video or MJPEG stream, server-sent events for a browser dashboard, and log files (run.json, metrics.csv, events.csv, thermal.csv) used by the benchmark scripts.

## 3. Deployment Strategy

***Table :** Deployment targets*

| **Target**                   | **Models and runtime**                                                                                                                                      | **Packaging**                                                                                       |
|------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| RTX 4060 laptop (final PC)   | YOLOv8s@960 TensorRT FP16 engine (built per GPU, sidecar JSON with GPU / TRT version); CLRNet-R18 ONNX Runtime CUDA EP; Depth Anything V2-S every 3rd frame | Python package adas-baselines, live server + browser dashboard, Windows launcher ADAS_Prototype.exe |
| Galaxy A73 (Snapdragon 778G) | yolo11n 544x960 TFLite FP16 on LiteRT 1.4.2 GPU delegate; CLRNet-R18 800x320 ONNX Runtime 1.20 CPU with XNNPACK (4 threads)                                 | Android APK, flavour proto (com.fa26ai71.adasproto), models pinned by SHA-256 in manifests          |
| Phone + PC (prototype v1)    | Phone streams frames over TCP to the PC, which runs the full pipeline                                                                                       | Binary wire format ADAS magic + JSON header + payload                                               |

Model export is scripted: Ultralytics export to ONNX and TensorRT for the PC, Ultralytics 8.4.82 to TFLite FP16 via onnx2tf for the phone, and export_quan_lane_onnx.py (opset 18, fixture-based tolerance checks) for lane models. Every exported file is checked for parity with its PC reference and pinned by SHA-256 in a manifest; the app refuses unpinned models (MODEL_HASH_UNPINNED). Weights, datasets and videos are stored outside git and indexed in docs/ARTIFACTS.md.

## 4. Scalability and Maintenance

- **Versioned contracts.** New fields are added through new schema versions (v1 to v2) so that tracks can evolve independently; a regression test accompanies every contract change.

- **Pluggable models.** Lane and detector variants are registered in manifests (LaneVariants, e5_phone_variants.json) with input size, precision and hash, so a new model can be benchmarked through intent extras without code changes in the pipeline.

- **Branch strategy.** Work happens on \<area\>/\<type\>-\<topic\> branches (object, lane, pipeline, app, tooling); a release branch rolls up accepted work; 23 retired branches are preserved as archive tags.

- **Testing.** Python and Android unit tests, golden decoder tests and automated gates run before hand-off.

- **Scaling compute.** On the PC, process workers with an 8-slot shared-memory ring and per-model frame skipping (--every MODEL=N) allow more models without blocking; on the phone, the thermal policy trades lane frequency for sustained frame rate.

# VI. Results and Discussion

## 1. Results and Analysis

### 1.1 Lane detection

The table below reports CULane test F1 for the three confirmed lane models (three seeds each). Our results are within about one point of the published values; CLRNet-R18 is the most accurate model and leads LaneATT by 4.19 points (Welch t of about 16, p \< 0.001).

***Table :** Lane detection results on CULane (F1 %, IoU 0.5)*

| **Model**   | **Paper F1** | **Val F1 (mean +- sd)** | **Test F1 seeds 17/29/43** | **Test F1 (mean +- sd)** | **Test P / R** | **PC p50** |
|-------------|--------------|-------------------------|----------------------------|--------------------------|----------------|------------|
| UFLD-R18    | 68.40        | 74.28 +- 0.41           | 69.35 / 69.44 / 69.54      | 69.44 +- 0.10            | 70.70 / 68.23  | 8.0 ms     |
| LaneATT-R18 | 75.09        | 76.78 +- 0.77           | 74.91 / 75.36 / 74.58      | 74.95 +- 0.39            | 82.32 / 68.79  | 6.5 ms     |
| CLRNet-R18  | 79.58        | 79.89 +- 0.43           | 79.29 / 78.87 / 79.26      | 79.14 +- 0.23            | 86.68 / 72.81  | 8.5 ms     |

<img src="media/image5.png" style="width:5in;height:2.57143in" />

***Figure :** CULane test F1: published vs. reproduced (error bars: sd over 3 seeds)*

Single-seed test runs of the other methods gave RESA-R50 75.48, LSTR 49.74 and Canny-Hough 11.92 F1. Per scenario, CLRNet is strong in normal scenes (0.932) but weak without markings (0.515), on curves (0.682), under dazzle (0.728) and at night (0.746), as shown in the per-scenario heat map below. The INT8 CLRNet (backbone and neck quantised) keeps CULane test F1 at 0.7927 vs. 0.7934 for FP32 ONNX on the PC. On the PC, lane plus marking type runs at p95 53.35 ms on the RTX 5060 Ti. The lane-marking classifier reached 0.946 accuracy on the locked BDD100K test (0.004 below its gate) and 0.991 on A73 data.

<img src="media/image6.png" style="width:6in;height:1.95062in" />

***Figure :** CULane test F1 per scenario for the evaluated lane methods*

### 1.2 Object detection and tracking

<img src="media/image7.png" style="width:5in;height:2.46154in" />

***Figure :** Task 2 detector comparison on BDD100K val (640 px, seed 17)*

YOLOv8s achieved the highest BDD100K val mAP50-95 (0.2999; three seeds 0.2989 +- 0.0012), ahead of YOLOv10s (0.2967) and YOLO11s (0.2957). The lead over YOLOv10s (+0.0026, CI \[+0.0001, +0.0051\]) is close to seed noise, so the choice is also justified by tooling (segmentation and TensorRT support). At 960 px YOLOv8s reaches 0.3199 and the D1 fine-tune reaches mAP50 0.6303 / mAP50-95 0.3797 on the 7 safety classes. With TensorRT FP16 at 960 px the detector runs at p50 6.30 ms / p95 7.67 ms on the RTX 4060 laptop, meeting the 12 ms gate. For tracking, BoT-SORT at 960 px reached IDF1 0.7117 and MOTA 0.6419 on the KITTI report split, slightly above ByteTrack at 640 px (IDF1 0.7068).

***Table :** Effect of Vietnamese fine-tuning on held-out A73 folds (paired session bootstrap 95 % CI)*

| **Model (truth set GT4/GT4w2)** | **Fold A AP7**                        | **Fold B AP7**                        | **Verdict**                                  |
|---------------------------------|---------------------------------------|---------------------------------------|----------------------------------------------|
| D1 (YOLOv8s, BDD only)          | 0.4360                                | 0.4213                                | Reference                                    |
| D4-7c (+ A73 data, 960 px)      | +0.041 \[-0.002, +0.090\]             | +0.053 \[+0.028, +0.074\]             | Not accepted (fold A CI includes 0)          |
| R1 (+ A73 data, 1280 px)        | 0.4928 (+0.0568 \[+0.0227, +0.1036\]) | 0.4799 (+0.0586 \[+0.0410, +0.0935\]) | Accepted (provisional)                       |
| R1 vs D4-7c                     | +0.0167 \[+0.0075, +0.0375\]          | +0.0066 \[-0.0032, +0.0301\]          | Most gain comes from local data, not 1280 px |

Fine-tuning on Vietnamese data improves AP7 on unseen sessions by about +0.057 to +0.059 in both folds; the 1280 px input adds only a small part of this gain. A silver-only fine-tune (D3) collapsed (pedestrian predictions fell from 121 to 10), and human-only labels (R9) matched D4, so the silver labels did not add measurable value.

### 1.3 Phone detector (E5)

***Table :** Phone-sized students on BDD100K val (544x960 TFLite FP16)*

| **Run** | **Model / data**     | **TFLite FP16 mAP50 (7 cls)** | **mAP50-95** | **Params** | **G1 (\>= 0.5673)** |
|---------|----------------------|-------------------------------|--------------|------------|---------------------|
| D-a     | yolo26n, seed 17     | 0.5742                        | 0.3436       | 2.51 M     | PASS                |
| D-b     | yolo11n, seed 17     | 0.5748                        | 0.3461       | 2.59 M     | PASS                |
| D-c     | yolo11n, seed 29     | 0.5745                        | 0.3451       | 2.59 M     | PASS                |
| D-d     | yolo11n + A73 fold A | 0.5788                        | 0.3460       | 2.59 M     | PASS                |

On the held-out A73 fold B, D-d (yolo11n with local data) reaches AP7 0.4217 against 0.3479 for D-b, i.e. the nano model with Vietnamese data matches the PC D1 model (difference +0.0004, CI includes 0). The input-size sweep on the A73 (table below) shows that only 544x960 passes G1; INT8 on the GPU delegate is faster but fails phone parity (mAP50 0.523, box match 0.767).

***Table :** Detector input-size sweep on Galaxy A73*

| **Input** | **FP16 GPU total p50**      | **BDD mAP50** | **Note**                               |
|-----------|-----------------------------|---------------|----------------------------------------|
| 320x576   | 31.0 ms                     | 0.454         | Fails G1                               |
| 384x672   | 40.3 ms                     | 0.505         | Fails G1                               |
| 448x800   | 55.5 ms                     | 0.544         | Fails G1                               |
| 544x960   | 74.6 ms (62.5 ms inference) | 0.5747        | Selected; parity 99.45 % boxes matched |

<img src="media/image8.png" style="width:6in;height:3.52941in" />

***Figure :** E5 phone variants: accuracy vs. benchmark FPS on the Galaxy A73*

### 1.4 Range, TTC and warnings

Monocular range from size priors reaches a median AbsRel of 0.069 on KITTI, and TTC has an MAE of 0.937 s. Fusing depth-network cues did not help (AbsRel 0.140 vs. 0.105 for size-only), a negative result that led the team to keep the size-prior estimator as the main cue. In CARLA, the FCW event recall rises from 0.82 to 0.91 with the R1 detector, but the median lead time is -1.9 s, i.e. warnings are typically late. A 56 m range gate on warnings, motivated by Circular 38/2024, reduced false FCW onsets on A73 test clips from 7.33 to 4.00 per 10 minutes.

<img src="media/image9.png" style="width:5in;height:2.46154in" />

***Figure :** Closed-loop collision avoidance in CARLA*

In closed-loop CARLA tests the system avoided 23 of 34 collisions (0.68): 18/22 rear-end scenarios at or below 50 km/h (0.82, CI 0.61-0.93) but only 3/8 above 50 km/h. False alarms were 2.05 onsets per 10 minutes in CARLA (CI 0.75-4.46) and 19.3 per 10 minutes on real A73 driving with R1 (22.1 with D1), which is why FCW stays off by default. For lane events on the A73 drive (silver labels, post-hoc scoring), recall was 0.986 and precision 0.852, with about 4.1 false alarms per hour; the first protocol-correct scoring failed the direction gate (0.94). CARLA lane-crossing event F1 was 0.727 (Town13) and 0.881 (Town13x), both below the 0.90 gate.

### 1.5 Real-time performance

**PC.** The full parallel pipeline (detector, segmentation mask, lane, depth, tracking, fusion) ran at 17.6-18.1 FPS on the RTX 4060 laptop with TensorRT, with end-to-end p95 of 122.7-128 ms and 39-41 % of frames dropped, and at 29.2 FPS on the RTX 5060 Ti. Both fail the INT-01 gate of 29.5 FPS. Per-model p50 on the laptop was about 53 ms (object), 42 ms (mask), 35 ms (lane) and 28 ms (depth); the laptop is also CPU-bound (BoT-SORT 22.1 ms vs. ByteTrack 7.2 ms).

**Phone.** On the Galaxy A73, the detector alone (yolo11n 544x960 FP16 GPU) sustains 9.58 FPS over 10 minutes and only reaches the MODERATE thermal state. Adding the CLRNet lane model changes the picture: CLRNet-R18 800x320 FP32 needs 423 ms per inference with default threads and 282 ms with the XNNPACK execution provider and 4 threads (98 % of the lane call is inference; the ROI-gather head alone takes about 230 ms). Alternatives were measured and rejected: NNAPI 1,266 ms, INT8 272 ms but parity 0.827, 640x256 346 ms but below the F1 gate, and a GPU-backbone split that lost its gain to 65-98 ms of layout copies.

***Table :** Sustained performance on Galaxy A73 with lane on (async lane, XNNPACK 4 threads, one run each)*

| **Thermal policy**       | **FPS (10 min)** | **Lane results/s (min 4-10)** | **Max skin temp.**        | **Verdict**          |
|--------------------------|------------------|-------------------------------|---------------------------|----------------------|
| v1 synchronous (old app) | 1.263            | 0.117                         | 42.1 C (stopped at 279 s) | \-                   |
| v2 (reference)           | 2.990            | 0.476                         | 44.6 C                    | Reference            |
| v3                       | 2.925            | 1.040                         | 46.1 C                    | Fail (50 s CRITICAL) |
| v4 headroom              | 3.308            | 1.162                         | 44.7 C                    | Pass, new default    |
| v5                       | 3.233            | 0.800                         | 43.6 C                    | Pass                 |
| v6                       | 2.970            | 0.955                         | 43.3 C                    | Pass (coolest)       |

<img src="media/image10.png" style="width:5.2in;height:2.88889in" />

***Figure :** Lane results per second over a 10-minute replay for each configuration*

Every configuration with the lane model on reached the SEVERE thermal state after 110-190 s. The best policy (v4) raised sustained throughput from 1.26 to 3.31 FPS and lane results from 0.12 to 1.16 per second, but this is close to the cap the policy itself imposes at SEVERE (about 1.25 lane results/s). In the first two minutes, before heating, the same build reaches 9.51 FPS. These numbers come from one run per configuration with uncontrolled ambient temperature and should be confirmed with repeated, temperature-controlled runs.

## 2. Discussion

**RQ1 (lanes).** Reproductions match published CULane results within about one point and are stable across seeds (sd 0.10-0.39), which supports CLRNet-R18 as the accuracy choice. However, the per-scenario analysis shows that the conditions most relevant to Vietnamese roads (missing markings, night, dazzle) are exactly where all methods are weakest.

**RQ2 (objects).** Differences between YOLOv8s, YOLOv10s and YOLO11s on BDD100K are within about 0.004 mAP50-95, comparable to seed noise, while local fine-tuning gives a much larger and statistically supported gain (+0.06 AP7). The practical lesson is that data matters more than detector version for this domain; it is also why a 2.6 M-parameter nano model with local data can match the PC model on Vietnamese frames.

**RQ3 (range, TTC, warnings).** Range accuracy on KITTI is good, but warning timing is the weak point: late warnings above 50 km/h and false alarms on real roads mean that FCW is not ready to be switched on. This is consistent with literature noting that scale-based TTC becomes noisy at long range \[25\], and with the speed-dependent distances of Circular 38/2024 that require reliable detection beyond 56 m.

**RQ4 (real time).** On the PC the combined pipeline is limited by the sum of models and by CPU-side tracking, so the 29.5 FPS gate was missed on the laptop. On the phone, the limiting factor is not detector latency but heat: the CPU-bound lane model loads all big cores, the device throttles within minutes, and the thermal policy then caps throughput. Faster settings only heat the phone sooner. The relevant optimisation target is therefore energy per lane result at thermal equilibrium, not cool-device latency.

**Limitations.** Vietnamese data cover one day and one route; part of the labels are agent-generated; phone results come from one device, mostly in video-replay mode with a JPEG re-encode per frame, and from single runs; the Galaxy Tab S9 FE was not measured; no power measurements exist yet.

## 3. Recommendations

Based on the measured bottleneck, the following prioritised actions are recommended for the phone deployment (expected effects are estimates unless marked as measured):

***Table :** Recommendations for sustained real-time performance on the phone*

| **Priority** | **Action**                                                                                                                                                                        | **Expected effect**                                                                      |
|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| 1            | Merge the lane-optimised app branch (async lane, XNNPACK-4, thermal policy v4) into the release                                                                                   | Measured: 1.26 -\> 3.31 FPS sustained; lane 0.12 -\> 1.16 results/s                      |
| 2            | Make yolo11n 544x960 GPU the default detector instead of yolov8s INT8 320 on CPU                                                                                                  | Measured (lane off): 5.06 -\> 9.58 FPS; mAP50 0.29 -\> 0.575                             |
| 3            | Per-stage timing, energy logging, removal of the JPEG round-trip in replay, fewer bitmap copies; retune headroom thresholds (about 0.95/0.90)                                     | Representative measurements; modest CPU and heat reduction                               |
| 4            | Replace the CLRNet head with a GPU-friendly row-anchor lane student (UFLDv2-style \[11\]) distilled from CLRNet, run as TFLite FP16 on the GPU, F1 drop limited to about 5 points | Estimated: lane 70-110 ms on GPU, CPU mostly idle, 6-9 FPS sustained with lane at 2-3 Hz |
| 5            | Move the detector to the NPU with INT8 (yolo26n or yolo11n, higher-precision box head), after checking Hexagon support on Snapdragon 778G                                         | Estimated: detector below 30 ms; frees the GPU for lanes                                 |
| 6            | Temporal scheduling: fixed-rate lane with smoothing, detection every second frame with a Kalman tracker                                                                           | Estimated: 1.5-2x displayed FPS; needs its own accuracy protocol                         |

For the PC pipeline, the recommendations are to run depth and segmentation less often or drop them when they do not change warnings, to use ByteTrack instead of BoT-SORT on CPU-limited laptops, and to evaluate a multi-task model with a shared backbone \[39\]. For warnings, more Vietnamese data with human labels and speed-aware gating are needed before FCW can be enabled. All new experiments should follow the existing pre-registration practice with at least three runs per configuration and controlled ambient temperature on the phone.

## 4. Personal Reflection (Optional)

<span class="mark">\[CONFIRM: rewrite in the team's own words\]</span> The most valuable lesson of the project was that careful measurement changes conclusions. Several early claims (single-seed detector rankings, an INT8 model that seemed to work, a fast phone configuration measured over two minutes) did not survive repeated or longer experiments. Pre-registering protocols felt slow at first, but it prevented us from tuning on test data and made the supervisor reviews constructive. We would start the phone track earlier and collect more local data over several days and weather conditions if we started again.

# VII. Conclusion

## 1. Summary of Findings

- CLRNet-R18 is the most accurate lane model in our study (CULane test F1 79.14 +- 0.23 over three seeds), within half a point of the published value.

- YOLOv8s, YOLOv10s and YOLO11s perform within seed noise on BDD100K; fine-tuning on Vietnamese dash-cam data improves AP7 on held-out sessions by about +0.06, and a yolo11n student with local data matches the PC model.

- Monocular range is accurate on KITTI (AbsRel 0.069), but FCW warnings are often late and false alarms on real roads remain too frequent, so warnings stay disabled.

- The PC pipeline reaches 17.9 FPS on the RTX 4060 laptop and 29.2 FPS on the RTX 5060 Ti, missing the 29.5 FPS gate; the phone sustains 9.6 FPS for detection alone but only 3.3 FPS with lanes because of thermal throttling caused by the CPU-bound lane model.

## 2. Contributions and Reflections on the Project

The project contributes (i) a reproducible, multi-seed benchmark of six lane detectors and four YOLO detectors under one protocol; (ii) a privacy-processed Vietnamese dash-cam evaluation set with session-level folds and bootstrap confidence intervals; (iii) an integrated PC and Android ADAS prototype with versioned contracts and fail-closed behaviour; and (iv) a thermal-aware study of sustained ADAS inference on a mid-range phone, including a scheduling policy that improved sustained lane throughput about tenfold over the original app.

What worked well was the separation into tracks with explicit contracts and automated gates, which allowed parallel work and reliable integration. What could be improved is the early allocation of time for data collection and on-device work, which turned out to be the hardest parts. We hope that the evidence and tools produced here will help future teams build camera-only assistance that is honest about its limits and useful on the phones people already own.

## 3. Limitations and Future Work

**Limitations.** Local data come from a single drive; some ground truth relies on agent verdicts; the phone results are from one device, one clip and single runs; no energy measurements were taken; warning evaluation in CARLA uses simulated sensors and simplified driver reactions.

**Future work.** (1) Move the lane model off the CPU with a distilled row-anchor student on the phone GPU and the detector to the NPU; (2) adopt temperature-controlled, repeated 20-minute benchmarks with per-stage timing and energy per result; (3) collect multi-day, multi-weather Vietnamese data with human labels; (4) evaluate a shared-backbone multi-task network; (5) measure the Galaxy Tab S9 FE and other mid-range devices; and (6) improve FCW lead time with speed-aware TTC and better long-range detection before any on-road use.

# VIII. References

References are listed in IEEE style in the order in which they are first cited.

\[1\] X. Pan, J. Shi, P. Luo, X. Wang, and X. Tang, "Spatial as deep: Spatial CNN for traffic scene understanding," in Proc. AAAI Conf. Artif. Intell., 2018, arXiv:1712.06080.

\[2\] F. Yu, H. Chen, X. Wang, W. Xian, Y. Chen, F. Liu, V. Madhavan, and T. Darrell, "BDD100K: A diverse driving dataset for heterogeneous multitask learning," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, arXiv:1805.04687.

\[3\] Ministry of Transport of Vietnam, "Circular No. 38/2024/TT-BGTVT on speed and safe following distance of motor vehicles in road traffic," Hanoi, 2024.

\[4\] B. Efron, "Bootstrap methods: Another look at the jackknife," Ann. Statist., vol. 7, no. 1, pp. 1-26, 1979.

\[5\] B. L. Welch, "The generalization of 'Student's' problem when several different population variances are involved," Biometrika, vol. 34, no. 1-2, pp. 28-35, 1947.

\[6\] A. Geiger, P. Lenz, and R. Urtasun, "Are we ready for autonomous driving? The KITTI vision benchmark suite," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2012.

\[7\] J. Canny, "A computational approach to edge detection," IEEE Trans. Pattern Anal. Mach. Intell., vol. PAMI-8, no. 6, pp. 679-698, 1986, doi: 10.1109/TPAMI.1986.4767851.

\[8\] R. O. Duda and P. E. Hart, "Use of the Hough transformation to detect lines and curves in pictures," Commun. ACM, vol. 15, no. 1, pp. 11-15, 1972.

\[9\] D. Neven, B. De Brabandere, S. Georgoulis, M. Proesmans, and L. Van Gool, "Towards end-to-end lane detection: An instance segmentation approach," in Proc. IEEE Intell. Vehicles Symp. (IV), 2018.

\[10\] Z. Qin, H. Wang, and X. Li, "Ultra fast structure-aware deep lane detection," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2020, arXiv:2004.11757.

\[11\] Z. Qin, P. Zhang, and X. Li, "Ultra fast deep lane detection with hybrid anchor driven ordinal classification," IEEE Trans. Pattern Anal. Mach. Intell., 2022, arXiv:2206.07389.

\[12\] L. Tabelini, R. Berriel, T. M. Paixao, C. Badue, A. F. De Souza, and T. Oliveira-Santos, "Keep your eyes on the lane: Real-time attention-guided lane detection," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, arXiv:2010.12035.

\[13\] T. Zheng, H. Fang, Y. Zhang, W. Tang, Z. Yang, H. Liu, and D. Cai, "RESA: Recurrent feature-shift aggregator for lane detection," in Proc. AAAI Conf. Artif. Intell., 2021, arXiv:2008.13719.

\[14\] R. Liu, Z. Yuan, T. Liu, and Z. Xiong, "End-to-end lane shape prediction with transformers," in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2021.

\[15\] T. Zheng, Y. Huang, Y. Liu, W. Tang, Z. Yang, D. Cai, and X. He, "CLRNet: Cross layer refinement network for lane detection," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2022, arXiv:2203.10350.

\[16\] H. Honda and Y. Uchida, "CLRerNet: Improving confidence of lane detection with LaneIoU," in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2024.

\[17\] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016.

\[18\] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," software, 2023. \[Online\]. Available: https://github.com/ultralytics/ultralytics

\[19\] G. Jocher and J. Qiu, "Ultralytics YOLO11," software, 2024. \[Online\]. Available: https://github.com/ultralytics/ultralytics

\[20\] A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, and G. Ding, "YOLOv10: Real-time end-to-end object detection," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2024, arXiv:2405.14458.

\[21\] Ultralytics, "Ultralytics YOLO26," documentation and software, 2025. \[Online\]. Available: https://docs.ultralytics.com

\[22\] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-object tracking by associating every detection box," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2022, arXiv:2110.06864.

\[23\] N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, "BoT-SORT: Robust associations multi-pedestrian tracking," arXiv:2206.14651, 2022.

\[24\] R. E. Kalman, "A new approach to linear filtering and prediction problems," J. Basic Eng., vol. 82, no. 1, pp. 35-45, 1960.

\[25\] G. P. Stein, O. Mano, and A. Shashua, "Vision-based ACC with a single camera: Bounds on range and range rate accuracy," in Proc. IEEE Intell. Vehicles Symp. (IV), 2003.

\[26\] D. Hoiem, A. A. Efros, and M. Hebert, "Putting objects in perspective," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2006.

\[27\] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao, "Depth Anything V2," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2024.

\[28\] W. Yin, C. Zhang, H. Chen, Z. Cai, G. Yu, K. Wang, X. Chen, and C. Shen, "Metric3D: Towards zero-shot metric 3D prediction from a single image," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2023.

\[29\] L. Piccinelli, Y.-H. Yang, C. Sakaridis, M. Segu, S. Li, L. Van Gool, and F. Yu, "UniDepth: Universal monocular metric depth estimation," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.

\[30\] A. Gupta, P. Dollar, and R. Girshick, "LVIS: A dataset for large vocabulary instance segmentation," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019.

\[31\] B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018.

\[32\] R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper," arXiv:1806.08342, 2018.

\[33\] NVIDIA Corporation, "NVIDIA TensorRT," software and documentation. \[Online\]. Available: https://developer.nvidia.com/tensorrt

\[34\] ONNX Runtime developers, "ONNX Runtime," software, 2021-2026. \[Online\]. Available: https://onnxruntime.ai

\[35\] Google, "LiteRT (formerly TensorFlow Lite) documentation," 2024-2026. \[Online\]. Available: https://ai.google.dev/edge/litert

\[36\] Android Developers, "NNAPI migration guide," Google. \[Online\]. Available: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide

\[37\] Qualcomm Technologies, "Qualcomm AI Hub: YOLOv8-Detection and YOLOv11-Detection on-device performance," 2025-2026. \[Online\]. Available: https://aihub.qualcomm.com

\[38\] D. Wu, M.-W. Liao, W.-T. Zhang, X.-G. Wang, X. Bai, W.-Q. Cheng, and W.-Y. Liu, "YOLOP: You only look once for panoptic driving perception," Mach. Intell. Res., vol. 19, pp. 550-562, 2022.

\[39\] C. Han, Q. Zhao, S. Zhang, Y. Chen, Z. Zhang, and J. Yuan, "YOLOPv2: Better, faster, stronger for panoptic driving perception," arXiv:2208.11434, 2022.

\[40\] A. Dosovitskiy, G. Ros, F. Codevilla, A. Lopez, and V. Koltun, "CARLA: An open urban driving simulator," in Proc. Conf. Robot Learn. (CoRL), 2017.

\[41\] L. Yang, P. Luo, C. C. Loy, and X. Tang, "A large-scale car dataset for fine-grained categorization and verification," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2015.

\[42\] Z. Luo et al., "MIO-TCD: A new benchmark dataset for vehicle classification and localization," IEEE Trans. Image Process., vol. 27, no. 10, pp. 5129-5141, 2018.

\[43\] N. Raina et al., "EgoBlur: Responsible innovation in Aria," arXiv:2308.13093, 2023.

\[44\] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016.

\[45\] Android Developers, "Android Dynamic Performance Framework (ADPF) - thermal API," Google. \[Online\]. Available: https://developer.android.com/games/optimize/adpf

\[46\] Android Developers, "CameraX overview," Google. \[Online\]. Available: https://developer.android.com/media/camera/camerax

\[47\] National Assembly of Vietnam, "Law No. 91/2025/QH15 on Personal Data Protection," 2025.

\[48\] Government of Vietnam, "Decree No. 356/2025/ND-CP detailing the Law on Personal Data Protection," 2025.

# IX. Appendices

The appendices collect supplementary material. Full reports, protocols, scripts and raw summaries are in the project repository; weights and videos are listed in docs/ARTIFACTS.md.

## Appendix A. Key numbers and their sources

| **Item**                                | **Value / source**                                                       |
|-----------------------------------------|--------------------------------------------------------------------------|
| CULane test F1 CLRNet-R18 79.14 +- 0.23 | release: docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md    |
| BDD val mAP50-95 YOLOv8s 0.2999         | object/feat-object-report: docs/reports/object/FA26AI71_Object_Report.md |
| R1 AP7 +0.057 / +0.059                  | same, sections 7-8                                                       |
| TensorRT FP16 p95 7.67 ms (RTX 4060)    | same, section 4                                                          |
| PC pipeline 17.9 / 29.2 FPS             | same, section 4; ch5_assets/int01\_\*.json                               |
| E5 students, input sweep, phone FPS     | release: docs/reports/e5/E5_report.md, phone_fps_v1.json                 |
| Lane phone latency and thermal policies | app/exp-lane-phone-fps: docs/reports/lane/LANE_FULL_REPORT.md            |
| CARLA crash and false-alarm tests       | release: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/     |
| Range / TTC KITTI                       | release: docs/key_numbers.json                                           |

## Appendix B. Integration gate thresholds

| **Item**                                    | **Value / source**       |
|---------------------------------------------|--------------------------|
| Detector total p95 latency                  | \<= 12 ms                |
| Throughput (30 FPS camera)                  | \>= 29.5 FPS             |
| Dropped frames                              | \<= 1 %                  |
| End-to-end p95 latency                      | \<= 66 ms                |
| Peak VRAM                                   | \<= 8192 MB              |
| Depth cadence / stale limit                 | every 3rd frame / 300 ms |
| Track-id ratio / median track length        | \>= 0.95 / \>= 5 frames  |
| Phone detector G1 (TFLite mAP50, 7 classes) | \>= 0.5673               |
| Phone lane G2 (app-path VAL F1)             | \>= 0.795368             |
| Phone parity (boxes / lanes)                | \>= 0.95                 |

## Appendix C. Repository branches

| **Item**                                                                   | **Value / source**                                                |
|----------------------------------------------------------------------------|-------------------------------------------------------------------|
| release/fa26ai71-20261104                                                  | Roll-up of accepted work (reports, E5 phone bench, object report) |
| lane/exp-task2-repro                                                       | Lane Task 2 reproduction pack                                     |
| object/train-m1/m2/m3-\*                                                   | Task 2 detector training machines (YOLOv10s / YOLO11s / YOLOv8s)  |
| object/dev-d4-base, object/exp-small-box-gt5, object/exp-e5-phone-students | Fine-tuning, small-box study, phone students                      |
| pipeline/feat-khang-prototype-v1, pipeline/feat-khang-handoff              | Depth / TTC prototype pipeline                                    |
| app/exp-e5-phone-bench, app/exp-lane-phone-fps                             | Android benchmarks; lane FPS and thermal policy study             |
| tooling/feat-repo-tidy                                                     | Branch tidy, artifact index                                       |

## Appendix D. Reproduction commands (examples)

pip install -e . && scripts/verify.sh

python -m adas_baselines.app.live_server --backend khang ...

powershell scripts/phone/push_bench.ps1 -Stage stream -ThermalPolicy app -Lane on -LaneMode async

python scripts/phone/lane_fps_stats.py stats \<run_dir\>
