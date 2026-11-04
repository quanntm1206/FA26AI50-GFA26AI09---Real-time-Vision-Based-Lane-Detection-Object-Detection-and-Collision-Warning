"""Front matter, Chapter I and Chapter II."""
F = "fig/"
TITLE = "Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"

ACRONYMS = [
    ("ADAS", "Advanced Driver Assistance System"),
    ("AI", "Artificial Intelligence"),
    ("AP / AP7", "Average Precision; AP7 = pooled AP50 over the 7 safety classes used on the A73 data"),
    ("BDD100K", "Berkeley DeepDrive 100K driving dataset"),
    ("CI", "Confidence Interval (95 % unless stated otherwise)"),
    ("CLRNet", "Cross Layer Refinement Network (lane detector)"),
    ("CULane", "Large-scale lane detection benchmark (Pan et al., 2018)"),
    ("DL / ML", "Deep Learning / Machine Learning"),
    ("EP", "Execution Provider (ONNX Runtime backend, e.g. CUDA, XNNPACK, NNAPI)"),
    ("F1", "Harmonic mean of precision and recall"),
    ("FCW", "Forward Collision Warning"),
    ("FP16 / FP32 / INT8", "16-bit float / 32-bit float / 8-bit integer precision"),
    ("FPS", "Frames Per Second"),
    ("GPU / NPU", "Graphics Processing Unit / Neural Processing Unit"),
    ("IDF1 / MOTA", "Identity F1 score / Multi-Object Tracking Accuracy"),
    ("IoU", "Intersection over Union"),
    ("LDW", "Lane Departure Warning"),
    ("LiteRT / TFLite", "Google on-device inference runtime (formerly TensorFlow Lite)"),
    ("mAP50 / mAP50-95", "Mean AP at IoU 0.5 / averaged over IoU 0.5 to 0.95"),
    ("NMS", "Non-Maximum Suppression"),
    ("ONNX / ORT", "Open Neural Network Exchange / ONNX Runtime"),
    ("p50 / p95", "50th / 95th percentile of a latency distribution"),
    ("PM / PMP", "Project Manager / Project Management Plan"),
    ("PTQ / QDQ", "Post-Training Quantization / Quantize-Dequantize graph format"),
    ("RFS", "Repeat-Factor Sampling"),
    ("TRT", "NVIDIA TensorRT"),
    ("TTC", "Time To Collision"),
    ("UFLD", "Ultra-Fast Lane Detection"),
    ("WBS", "Work Breakdown Structure"),
    ("YOLO", "You Only Look Once (single-stage object detector family)"),
]


def acknowledgement(w):
    w.p("We would like to express our sincere gratitude to our supervisor, <Supervisor name>, for the guidance, critical "
        "reviews and encouragement given throughout this capstone project. The two review rounds in October 2026 pushed us "
        "to replace single-seed claims with multi-seed evidence and to pre-register every evaluation, which shaped the "
        "methodology described in this document.")
    w.p("We also thank FPT University for the learning environment and resources, the authors of the open-source models, "
        "datasets and tools on which this work is built (CULane, BDD100K, KITTI, CARLA, Ultralytics, CLRNet, ONNX Runtime, "
        "LiteRT), and our families and friends for their support during the project. [CONFIRM: add or remove names]")


def ch1(w, key):
    if key == "1.1 Project Information":
        w.table(["Item", "Details"], [
            ["Project name", TITLE],
            ["Project code", "FA26AI71"],
            ["Group name", "<Group Name>"],
            ["Members", "<Member name> <RollNo> <Student code> (see the team structure table in Chapter II)"],
            ["Supervisor", "<Supervisor name>"],
            ["External supervisor", "<Ext Supervisor name>"],
            ["Duration", "15 September 2026 - <final defence date>"],
            ["Code repository", "github.com/quanntm1206/FA26AI71-vision-adas (roll-up branch release/fa26ai71-20261104)"],
            ["Target hardware", "RTX 4060 laptop (PC runtime), Samsung Galaxy A73 / Snapdragon 778G (phone)"],
        ], caption="Project information", widths=[1.4, 4.6])
    elif key == "1.2 Project Overview":
        w.p("This project builds and evaluates a camera-only driver-assistance system that, from a single forward-facing "
            "camera, detects lane boundaries, detects and tracks road users, estimates their distance and time to collision "
            "(TTC), and derives forward-collision (FCW) and lane-departure (LDW) events. Two deployment targets are studied: "
            "a Windows laptop with an RTX 4060 GPU, and a mid-range Android phone (Samsung Galaxy A73) mounted behind the "
            "windscreen.")
        w.p("The work is organised in three technical tracks that are integrated through versioned data contracts: (i) lane "
            "detection, where six methods from Canny-Hough to CLRNet were benchmarked on CULane with three seeds; (ii) object "
            "detection and tracking, where YOLOv8s, YOLOv10s and YOLO11s were compared on BDD100K, fine-tuned on Vietnamese "
            "dash-cam data and distilled into phone-sized students; and (iii) range, TTC and warning logic, evaluated on "
            "KITTI and in closed-loop CARLA simulation. The phone track adds an Android application with a thermal-aware "
            "scheduler.")
        w.p("The remainder of the document follows the FPT capstone structure: Chapter II presents the management plan, "
            "Chapter III reviews the state of the art, Chapter IV describes data, models and evaluation protocol, Chapter V "
            "the system design and deployment, Chapter VI the measured results and their discussion, and Chapter VII the "
            "conclusions and future work. Appendices list the key numbers with their source files.")
    elif key == "2. Project Background":
        w.p("Road traffic in Vietnam is dense and heterogeneous: motorcycles, riders and small vehicles dominate, lane "
            "markings are frequently worn or missing, and night or rain conditions are common. Most commercial ADAS features "
            "rely on dedicated radar or stereo camera hardware fitted to recent car models, which leaves the large existing "
            "fleet without assistance. A smartphone or low-cost dash-cam with a vision model is an attractive alternative "
            "because the hardware is already in the car.")
        w.p("Public benchmarks such as CULane {ref:scnn} and BDD100K {ref:bdd} make it possible to train strong lane and "
            "object models, but they are recorded in China and the United States. Their class balance (few motorcycles and "
            "riders, many distant cars) and their scenes differ from Vietnamese roads, so accuracy on the benchmark does not "
            "guarantee useful warnings locally. In addition, Circular 38/2024 {ref:tt38} links the safe following distance "
            "to speed (for example about 44 m at 50 km/h, 56 m at 60 km/h and 86 m at 80 km/h), which defines how far ahead "
            "the perception must remain reliable.")
        w.p("The project was therefore chosen to answer a practical question: how much of a camera-only ADAS pipeline can "
            "run in real time on affordable hardware, and how well does it work on Vietnamese roads, when every claim is "
            "backed by reproducible, pre-registered measurements rather than single runs.")
    elif key == "3. Project Objective":
        w.p("The overall objective is to deliver a reproducible research prototype of a real-time, camera-only lane, object "
            "and collision-warning pipeline, together with an evidence base that explains which configuration should be used "
            "on which device. The measurable objectives, fixed in the integration requirements before the final "
            "experiments, are listed in the table below.")
        w.table(["ID", "Objective", "Target / gate"], [
            ["O1", "Lane detection accuracy on CULane", "Reproduce published F1 within about 1 point; select by validation only"],
            ["O2", "Object detection on BDD100K and on Vietnamese data", "Select detector by BDD val mAP50-95; improve AP7 on held-out A73 fold"],
            ["O3", "PC detector latency (RT-01)", "Detector total p95 <= 12 ms on RTX 4060"],
            ["O4", "PC end-to-end real time (INT-01)", ">= 29.5 FPS, end-to-end p95 <= 66 ms, dropped frames <= 1 %"],
            ["O5", "Range / TTC quality", "KITTI AbsRel and TTC MAE reported; FCW recall and false alarms in CARLA"],
            ["O6", "Phone deployment (E5)", "Phone detector mAP50 >= 0.5673 (G1); phone/PC parity >= 0.95; sustained FPS reported under thermal limits"],
            ["O7", "Reproducibility", "Seeds 17/29/43, pre-registered protocols, SHA-256-pinned artifacts, scripted gates"],
        ], caption="Measurable project objectives", widths=[0.5, 2.6, 3.1])
    elif key == "4. Problem Statement":
        w.p("The problem addressed is to obtain lane, object, distance and TTC information from a single monocular camera, "
            "quickly enough and reliably enough to produce useful driver warnings, on hardware that a typical Vietnamese "
            "driver can afford. Four specific challenges make this difficult:")
        w.bullets([
            "**Domain shift.** Models trained on CULane and BDD100K meet different traffic composition, lane-marking quality "
            "and camera mounting on Vietnamese roads; labelled local data is scarce and costly to produce.",
            "**Real-time budget.** A 30 FPS camera leaves 33 ms per frame. Running a detector, a tracker, a lane model, a "
            "depth model and the warning logic concurrently exceeds this budget on a laptop GPU, and much more so on a phone.",
            "**Sustained performance on phones.** A phone can run a model fast for one or two minutes, but heat then forces "
            "the operating system to throttle; sustained throughput, not peak latency, determines usefulness.",
            "**Trustworthy evaluation.** Small differences between models are easily within seed noise, and warning quality "
            "(missed collisions, false alarms) is not captured by mAP or F1 alone.",
        ])
    elif key == "5. Significance of the Project":
        w.p("**Practical significance.** The project shows, with measured numbers, which parts of an ADAS pipeline are "
            "already feasible on a mid-range phone (a YOLO11n detector at 9.6 FPS sustained for 10 minutes) and which are "
            "not yet (a CLRNet lane model on the phone CPU heats the device to its SEVERE thermal state within two to three "
            "minutes). This gives a concrete engineering roadmap for low-cost driver assistance in Vietnam.")
        w.p("**Scientific significance.** The work contributes a multi-seed, pre-registered comparison of lane and object "
            "detectors, a Vietnamese dash-cam evaluation set with privacy blurring and session-level folds, and an honest "
            "record of negative results (for example the PC pipeline missing the 29.5 FPS gate, INT8 failures on the phone "
            "GPU and detector-depth fusion not improving range). These results are useful to other student and research "
            "teams who would otherwise repeat the same experiments.")
        w.p("**Social significance.** Rear-end and lane-change collisions are among the most frequent crash types; a "
            "warning system that runs on existing phones could reach drivers of older vehicles who have no ADAS today, "
            "provided its limitations are clearly communicated.")
    elif key == "6. Project Scope & Limitations":
        w.p("**In scope:**")
        w.bullets([
            "Monocular lane detection (CULane-style, up to 4 lanes), lane-marking type and lane events (near, crossing, lane "
            "change, solid-line violation).",
            "Object detection of 10 BDD100K classes (7 safety classes evaluated), multi-object tracking, vehicle-type "
            "classification, monocular range and TTC estimation, FCW logic.",
            "Offline and replayed-video evaluation on CULane, BDD100K, KITTI, CARLA and a Vietnamese A73 drive; a PC live "
            "prototype and an Android prototype on the Galaxy A73.",
        ])
        w.p("**Out of scope and limitations:**")
        w.bullets([
            "The system never controls the vehicle and makes no field-safety claim; warnings stay OFF by default in the "
            "released prototype and must not be enabled on a real car.",
            "Vietnamese evaluation data come from a single day and a single route (Saigon - Vung Tau, 4 October 2026); part "
            "of the labels are agent-generated and marked provisional.",
            "The BDD100K test split and the sealed integration test set are never used for model selection.",
            "The Galaxy Tab S9 FE target named in the phone-model study was not measured; all phone numbers are from one "
            "Galaxy A73 and mostly from video replay rather than the live camera.",
        ])


def ch2(w, key):
    if key == "1.1 Team Structure and Roles":
        w.p("The team is organised by technical track, with one owner per track and one member acting as integration and "
            "contract owner. Roles below are reconstructed from the assignment documents (`docs/assignments/`) and commit "
            "history of the repository. [CONFIRM: member list, leader and roles]")
        w.table(["Member", "Role", "Main responsibilities"], [
            ["Nguyen Tran Minh Quan <RollNo>", "Team leader [CONFIRM], lane track owner, integration and contract owner",
             "Lane baselines (Canny-Hough, UFLD, LaneATT, RESA, LSTR, CLRNet), shared data contracts and gates, final "
             "integration, Android application, phone benchmarking, reports"],
            ["Triet <full name> <RollNo>", "Detection and tracking track",
             "YOLO family training and selection, ByteTrack / BoT-SORT tracking, vehicle-type classifier [CONFIRM]"],
            ["Khang <full name> <RollNo>", "Depth, range and TTC track",
             "Depth Anything V2 / Metric3D / UniDepth comparison, GeoDepth range estimator, TTC methods, CARLA scenarios, "
             "fusion hook and prototype pipeline v1-v2.2"],
            ["<Member 4, if any>", "<Role>", "<Responsibilities>"],
        ], caption="Team structure and roles", widths=[1.6, 1.6, 3.0])
        w.p("Ownership rules are written into the repository: each member works on their own branches "
            "(`<area>/<type>-<topic>`), protected files (contracts, splits, class order, evaluators) can only be changed "
            "through a proposal approved by the contract owner, and every hand-off is checked by the automated gate script "
            "`gates/gate_handoff.py`.")
    elif key == "1.2 Communication Plan":
        w.table(["Channel", "Participants", "Frequency", "Content"], [
            ["Team meeting [CONFIRM]", "All members", "Weekly [CONFIRM]", "Progress per track, blockers, next tasks"],
            ["Supervisor meeting [CONFIRM]", "Team + supervisor", "Weekly / bi-weekly [CONFIRM]", "Review of results, scope decisions"],
            ["Formal reviews", "Team + supervisor", "Task 2 review (16 Oct 2026), Review 2 (late Oct 2026)", "Report and demo; findings logged as C/M/N items and tracked to closure"],
            ["Chat group [CONFIRM: Zalo/Discord/Messenger]", "All members", "Daily", "Quick coordination"],
            ["GitHub repository", "All members", "Continuous", "Branches, commits, protocol JSONs, reports, hand-off packages"],
            ["Shared drive", "All members", "As needed", "Large artifacts (weights, videos) excluded from git, referenced by SHA-256"],
        ], caption="Communication plan", widths=[1.6, 1.2, 1.5, 2.0])
    elif key == "2.1 WBS":
        w.p("The work breakdown follows the original plan (lock data and contracts, environment, baseline screening, "
            "confirmation with seeds and bootstrap, full pipelines, report and demo) and was extended after the Task 2 "
            "review with Vietnamese fine-tuning and the phone track. The figure below shows the actual schedule reconstructed from "
            "commit dates, and the following table describes each work package.")
        w.figure(F + "en_gantt.png", "Actual project schedule reconstructed from repository history (grey = planned)")
        w.table(["WBS", "Work package", "Outputs", "Owner"], [
            ["1", "Planning and contracts (15-21 Sep)", "Assignment bundles, data contract v1/v2, class mapping, gate thresholds", "Quan"],
            ["2", "Environment and baselines (18-28 Sep)", "Conda/Docker environments, smoke tests, baseline screening", "All"],
            ["3", "Lane track (21 Sep - 25 Oct)", "6-model CULane screen, 3-seed confirmation, ONNX export, marking type, lane events", "Quan"],
            ["4", "Object track (2-17 Oct)", "YOLOv8s/v10s/11s on BDD100K, tracking protocol, TensorRT engines", "Triet [CONFIRM]"],
            ["5", "Depth / TTC / CARLA (2-11 Oct)", "GeoDepth range, TTC methods, CARLA scenarios, prototype v1-v2.2", "Khang"],
            ["6", "Vietnamese data (4-20 Oct)", "A73 drive (4.3 h), blurring, GT1-GT4w2 labels, folds A/B", "All [CONFIRM]"],
            ["7", "Task 2 report and review (7-16 Oct)", "Report, demo, review findings C1-C4 / M1-M13 / N1-N19", "All"],
            ["8", "Fine-tuning and Review 2 (18-28 Oct)", "D4/R1 fine-tunes with bootstrap CIs, repro pack", "Quan"],
            ["9", "Phone track E5 (30 Oct - 4 Nov)", "yolo11n / yolo26n students, A73 benchmark, lane thermal policy", "Quan"],
            ["10", "Release and final documents (1-4 Nov, then to defence)", "Branch tidy, release roll-up, final report, slides, Android MVP (15 Nov target)", "All"],
        ], caption="Work breakdown structure", widths=[0.5, 2.0, 2.8, 1.0])
    elif key == "2.2 Risk Management":
        w.p("Risks were tracked through the review findings and the deviation logs of each protocol. The table below lists the "
            "risks that actually occurred and the responses taken.")
        w.table(["Risk", "Impact", "Response / mitigation"], [
            ["Phone thermal throttling", "A73 reaches SEVERE in 110-190 s with lane on; FPS collapses", "Thermal policy v2-v6 studied; v4 adopted; lane moved to its own thread; roadmap to move lane off the CPU"],
            ["Real-time gate missed on PC", "INT-01 FAIL (17.9 FPS on RTX 4060)", "TensorRT FP16, depth every 3rd frame, process workers; documented as limitation"],
            ["INT8 accuracy loss", "YOLO head broke boxes (43 % matched); phone INT8 GPU parity fail", "Conv-only QDQ (94 % match); FP16 kept on phone GPU"],
            ["Evaluation / parity bugs", "Wrong schema gave mAP 0; seg checkpoint scored as box model", "Parity tests phone vs PC replica, schema checks in gates"],
            ["Out-of-memory", "WSL OOM in INT8 calibration; CUDA OOM in training", "Calibration set 500 -> 300 images; documented batch fallback ladder"],
            ["Data scarcity / label quality", "One-day Vietnamese data; agent labels unverified", "Session-level folds, 850-frame embargo set, provisional flags, human review GT3c"],
            ["Privacy", "Unblurred frames risk; about 1,700 frames sent to an LLM before blurring", "EgoBlur blurring before data leaves the PC; practice stopped and recorded"],
            ["Protocol violations", "Test set scored more than once in Task 2 (finding C1)", "Pre-registration, test-once rule, amendments append-only"],
            ["Environment drift", "CPU ORT silently replaced GPU build; invalid FCW run", "Pinned environments, run discarded and repeated"],
        ], caption="Risk register (risks encountered and responses)", widths=[1.4, 2.2, 2.6])
    elif key == "2.3 Quality Management":
        w.bullets([
            "**Pre-registration.** Every main experiment has a protocol JSON or Markdown file (gates, selection rule, seeds) "
            "committed before measurement; later changes are appended as amendments, never edited.",
            "**Statistics.** Three seeds (17/29/43) for key models, paired session bootstrap with 2,000 resamples "
            "{ref:efron} for AP7 differences, Welch t-test {ref:welch} for lane F1.",
            "**Test-once rule.** Model selection uses validation data only; CULane test and the A73 held-out fold are opened "
            "once per frozen (SHA-256) checkpoint.",
            "**Automated gates and tests.** About 279 pytest files (lane, depth, risk, validation, app) and 53 Android JVM "
            "tests; recorded runs include 260 passed / 1 skipped for the gate tests and 533 passed / 4 skipped for the lane "
            "tests.",
            "**Parity checks.** Every exported model is compared with its PC reference (box match >= 0.95, lane match >= "
            "0.95) before phone results are accepted.",
            "**Traceability.** Every number in the reports is linked to a source file (`docs/key_numbers.json`, "
            "`docs/ARTIFACTS.md`); the object report alone checks 250 numbers automatically.",
        ])
    elif key == "2.4 Budget and Funding (Optional)":
        w.p("The project used hardware already owned by team members and free cloud resources; no external funding was "
            "received. [CONFIRM: costs]")
        w.table(["Resource", "Use", "Cost"], [
            ["Laptop with RTX 4060", "Final PC runtime and gates", "Existing hardware"],
            ["Desktop with RTX 5060 Ti 16 GB", "Training and benchmarking", "Existing hardware"],
            ["Samsung Galaxy A73 + Polaroid B305 dash-cam", "Data collection and phone benchmarks", "Existing hardware"],
            ["Kaggle notebooks", "Additional training", "Free tier"],
            ["Data-collection trip (fuel, tolls)", "A73 drive, 201 km", "<amount> VND [CONFIRM]"],
        ], caption="Resources and budget", widths=[2.2, 2.4, 1.6])
    elif key == "2.5 Change Management Process":
        w.bullets([
            "Changes to protected artifacts (data contracts, splits, class order, evaluators, protocol files) require a "
            "written proposal with a migration note and a regression test, approval by the contract owner, and a "
            "simultaneous update of all track bundles.",
            "Changes to an experiment after registration are recorded as timestamped amendments or deviations (for example "
            "lifting the app thermal caps for stream benchmarks, or reducing INT8 calibration to 300 images after OOM).",
            "Hyper-parameters in training protocols may not be changed by individual runs; the only allowed exception is "
            "lowering the batch size on CUDA out-of-memory, which is logged automatically.",
            "Branches follow `<area>/<type>-<topic>`; force-push is forbidden; retired branches are preserved as archive "
            "tags with a rename map.",
        ])
    elif key == "2.6 Closure and Evaluation":
        w.p("Closure consists of freezing the release branch (`release/fa26ai71-20261104`), publishing the reproduction "
            "pack (30 training runs with configs and commands), generating the artifact index and key-number files, and "
            "writing the final reports. Each track records its lessons learned; the main ones are summarised in Chapter VI "
            "(Personal Reflection) and Chapter VII. Review findings from the supervisor are tracked to closure in the "
            "object report (section 15). [CONFIRM: final defence and hand-over steps]")
