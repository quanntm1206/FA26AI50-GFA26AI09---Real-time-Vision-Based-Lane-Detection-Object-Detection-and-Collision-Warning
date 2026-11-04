"""Chapter III State of the art and Chapter IV Methodology."""
F = "fig/"


def ch3(w, key):
    if key == "1. Overview of the Field":
        w.p("Vision-based ADAS perception combines several computer-vision tasks: lane detection, object detection and "
            "multi-object tracking, monocular distance estimation, and the decision logic that turns these into warnings "
            "such as FCW and LDW. Research benchmarks evaluate each task separately (CULane F1 for lanes {ref:scnn}, "
            "mAP on BDD100K {ref:bdd} or KITTI {ref:kitti} for objects, AbsRel for depth), whereas a product is judged on "
            "end-to-end behaviour: warning recall, lead time, false alarms per hour and sustained frame rate on the target "
            "device. This project sits at the junction of the two views: it reuses state-of-the-art models but evaluates "
            "them as one system on low-cost hardware.")
    elif key == "2. Historical Context":
        w.p("Early lane detectors used hand-crafted edges and line fitting, typically Canny edge detection {ref:canny} "
            "followed by the Hough transform {ref:hough}. Deep segmentation approaches such as SCNN {ref:scnn} and LaneNet "
            "{ref:lanenet} improved robustness but were slow. From 2020, formulations designed for speed appeared: row-anchor "
            "classification in UFLD {ref:ufld} and UFLDv2 {ref:ufldv2}, anchor-based detection with attention in LaneATT "
            "{ref:laneatt}, feature-shift aggregation in RESA {ref:resa}, transformer curve regression in LSTR {ref:lstr}, "
            "and cross-layer refinement in CLRNet {ref:clrnet} and CLRerNet {ref:clrernet}, which define the current "
            "accuracy level on CULane (about 80-81 F1).")
        w.p("Object detection moved from two-stage detectors to single-stage YOLO detectors {ref:yolo}. The Ultralytics "
            "YOLOv8 {ref:yolov8} and YOLO11 {ref:yolo11} families, YOLOv10 with NMS-free training {ref:yolov10} and the "
            "latest YOLO26 {ref:yolo26} trade accuracy and latency through n/s/m/l/x sizes. Tracking-by-detection "
            "methods such as ByteTrack {ref:bytetrack} and BoT-SORT {ref:botsort} associate boxes over time with Kalman "
            "filters {ref:kalman}. For distance, classical monocular ACC estimated range and TTC from image scale "
            "{ref:stein} and ground-plane geometry {ref:hoiem}; recent foundation models (Depth Anything V2 {ref:dav2}, "
            "Metric3D {ref:metric3d}, UniDepth {ref:unidepth}) predict metric depth directly.")
    elif key == "3. Key Studies and Theories":
        w.table(["Study", "Key idea", "Relevance to this project"], [
            ["UFLD / UFLDv2 {ref:ufld}, {ref:ufldv2}", "Lane detection as row-wise (and column-wise) classification over a coarse grid; very cheap head", "Fast baseline; candidate for a GPU-friendly phone student"],
            ["LaneATT {ref:laneatt}", "Line anchors with attention over pooled features", "Strong mid-accuracy baseline"],
            ["CLRNet {ref:clrnet}", "Lane priors refined across feature levels with ROI gathering and Line IoU loss", "Selected lane model (best F1); its ROI-gather head is the main phone bottleneck"],
            ["YOLOv8 / YOLO11 / YOLOv10 {ref:yolov8}, {ref:yolo11}, {ref:yolov10}", "Single-stage anchor-free detectors with decoupled heads", "Detector candidates; YOLOv8s chosen on PC, yolo11n on phone"],
            ["ByteTrack / BoT-SORT {ref:bytetrack}, {ref:botsort}", "Associate high- and low-score boxes; camera-motion compensation", "Tracking for TTC and lead-vehicle selection"],
            ["Scale-change TTC {ref:stein}", "TTC from the rate of change of object image size", "Basis of the scale-based FCW (Kalman on ln box height)"],
            ["Repeat-factor sampling {ref:lvis}", "Oversample images containing rare classes", "Counter class imbalance of BDD100K (riders, bicycles)"],
            ["Integer quantization {ref:jacob}, {ref:krish}", "INT8 inference with calibration or QAT", "Phone acceleration; explains INT8 head failures"],
        ], caption="Key studies and their relevance", widths=[1.6, 2.4, 2.2])
    elif key == "4. Technological Advancements":
        w.p("Three technology trends directly shape the project. First, inference runtimes: NVIDIA TensorRT {ref:tensorrt} "
            "compiles FP16 engines that cut the YOLOv8s detector p95 latency from 17.2 ms (PyTorch) to 7.7 ms on the RTX "
            "4060 laptop; ONNX Runtime {ref:ort} provides portable CPU/GPU execution; LiteRT {ref:litert} offers GPU "
            "delegates and new NPU paths on Android, while Android NNAPI has been deprecated since Android 15 {ref:nnapi}.")
        w.p("Second, mobile neural accelerators: published Qualcomm AI Hub measurements {ref:qaihub} show YOLOv8 and "
            "YOLO11 detectors running in about 1-2 ms with INT8 on flagship Snapdragon NPUs, roughly three to four times "
            "faster than FP16, which suggests that the hardware limit on phones is moving from compute to heat and data "
            "movement. Third, multi-task perception networks such as YOLOP {ref:yolop} and YOLOPv2 {ref:yolopv2} share one "
            "backbone for detection, drivable area and lanes, reducing total computation compared with separate models.")
    elif key == "5. Comparison of Existing Systems":
        w.table(["Approach / system", "Strengths", "Weaknesses", "Position of this project"], [
            ["Commercial ADAS (radar + camera, OEM)", "Validated, robust, integrated with braking", "Only on new vehicles, expensive, closed", "Not a substitute; research prototype only"],
            ["Aftermarket dash-cam ADAS apps", "Cheap, use existing phone", "Rarely published accuracy; little evidence on Vietnamese roads", "Provides measured accuracy and sustained FPS on a phone"],
            ["Separate SOTA models (CLRNet + YOLO + depth)", "Best per-task accuracy", "Compute adds up; 17.9 FPS on RTX 4060 in our pipeline", "Adopted on PC; quantified cost"],
            ["Multi-task nets (YOLOP, YOLOPv2)", "One backbone; high FPS on GPU", "Lane output as segmentation, not CULane-style curves; trained on BDD100K only", "Considered for future work"],
            ["Fast lane nets (UFLD / UFLDv2)", "Very low latency, export-friendly", "Lower F1 (UFLD-R18 69.4 on CULane test in our runs)", "Baseline; candidate phone student"],
        ], caption="Comparison of existing approaches", widths=[1.5, 1.5, 1.7, 1.5])
    elif key == "6. Gaps in the Literature/Technology":
        w.bullets([
            "**Local data.** Public lane and detection benchmarks contain little Vietnamese traffic; there is no public, "
            "privacy-processed Vietnamese dash-cam evaluation set with session-level splits.",
            "**System-level evaluation.** Papers report per-task accuracy and GPU latency; few report warning recall, lead "
            "time and false alarms of a complete camera-only pipeline.",
            "**Sustained phone performance.** Mobile benchmarks report short runs on flagship devices; thermal throttling "
            "over 10-20 minutes on mid-range phones, and how scheduling policies affect it, is rarely measured.",
            "**Statistical rigour.** Many comparisons rely on a single seed, although the differences between modern "
            "detectors are often smaller than seed noise.",
        ])
    elif key == "7. Justification for the Project":
        w.p("The project addresses these gaps by (i) reproducing state-of-the-art lane and object models under a common, "
            "pre-registered protocol with three seeds; (ii) collecting and blurring a Vietnamese evaluation set and "
            "measuring the effect of local fine-tuning with paired bootstrap confidence intervals; (iii) evaluating the "
            "integrated pipeline at warning level in KITTI, CARLA and real driving; and (iv) measuring sustained, "
            "thermally limited performance on a mid-range phone. Rather than proposing a new network, the contribution is a "
            "carefully measured system and a decision basis for deploying it, including the negative results.")


def ch4(w, key):
    if key == "1. Research Questions and Objectives":
        w.bullets([
            "**RQ1.** Which lane detector offers the best accuracy-latency trade-off on CULane, and do our reproductions "
            "match the published results across seeds?",
            "**RQ2.** Which YOLO detector should be used on BDD100K, and how much does fine-tuning on Vietnamese dash-cam "
            "data improve detection on held-out Vietnamese sessions?",
            "**RQ3.** How accurate are monocular range and TTC, and how well does the resulting FCW avoid collisions and "
            "limit false alarms?",
            "**RQ4.** Can the integrated pipeline meet real-time targets on an RTX 4060 laptop and on a Galaxy A73, and "
            "what limits sustained throughput on the phone?",
        ])
    elif key == "2. Data Collection and Preprocessing":
        w.table(["Dataset", "Use", "Size / split"], [
            ["CULane {ref:scnn}", "Lane training and evaluation", "133,235 images, 1640x590: train 88,880 / val 9,675 / test 34,680; 9 test scenarios"],
            ["BDD100K detection {ref:bdd}", "Object training and validation", "YOLO pack v2: train 69,863 / val 10,000 (10 classes); test never used"],
            ["BDD100K lanes", "Lane-marking type classifier", "Images 1-1,500 calibration, 1,501-60,000 train, 60,001-69,863 locked test (3,637 test images with an ego lane, 7,209 boundaries)"],
            ["KITTI tracking / object {ref:kitti}", "Tracking, range, TTC", "Selection on sequences 0000-0010, report on 0011-0020"],
            ["CARLA 0.9.16 {ref:carla}", "Lane crossing, TTC, closed-loop FCW", "8 maps; one-shot test maps Town11/12/13/13x"],
            ["CompCars {ref:compcars} + MIO-TCD {ref:miotcd}", "Vehicle-type classifier", "Public fine-grained vehicle images"],
            ["A73 Vietnamese drive (own)", "Evaluation; fine-tuning (object only)", "15 sessions, 4.31 h, 461,014 frames at 1920x1080, 201 km; plus 161 min dash-cam"],
        ], caption="Datasets used in the project", widths=[1.6, 1.6, 3.0])
        w.p("**Own data collection.** On 4 October 2026 a Samsung Galaxy A73 was mounted behind the windscreen (camera "
            "height about 1.4-1.5 m) together with a Polaroid B305 dash-cam for a Saigon - Vung Tau round trip. From this "
            "drive a 597-frame evaluation pack was built (400 A73 + 197 dash-cam frames, 129 at night), grouped into 33 "
            "sessions and split by session into fold A (298 frames) and fold B (299 frames), so that a model fine-tuned on "
            "one fold is always tested on unseen sessions. A silver training pool of 6,064 teacher-labelled frames excludes "
            "any frame within 60 s of an evaluation frame, and an embargo set of 850 frames was never labelled or scored.")
        w.p("**Labelling.** Ground truth was built in stages: GT1 (initial), GT3c (human review), GT4 (+2,619 agent "
            "verdicts adding 1,687 objects) and GT4w2 (+409 agent verdicts). Results that depend on agent-labelled objects "
            "are reported as provisional, and every AP7 number names its truth set.")
        w.p("**Preprocessing.** Lane images are cropped below row 270 of the 1640x590 CULane frame and resized to 800x320 "
            "for CLRNet (288x800 for UFLD, 360x640 for LaneATT). BDD100K labels were converted to YOLO format; the first "
            "pack was rejected after validation showed that it lacked pedestrian, motorcycle and bicycle boxes. Near-"
            "duplicate checks with 256-bit dHash found 0 true duplicates between CULane train and test. Faces and number "
            "plates in all 597 + 6,064 Vietnamese frames were blurred with EgoBlur {ref:egoblur} (4,301 faces and 13,110 "
            "plates) before any data left the collection PC.")
    elif key == "3. Feature Selection and Engineering":
        w.p("As the models are end-to-end deep networks, feature engineering concerns the input representation, class "
            "design and augmentation rather than hand-made features:")
        w.bullets([
            "**Class design.** The detector predicts 10 BDD100K classes; evaluation uses 7 safety classes (pedestrian, "
            "rider, car, truck, bus, motorcycle, bicycle). For warning logic, rider and bike boxes are grouped into one "
            "two-wheeler unit and traffic lights / signs are ignored (contract `class_mapping_v2`).",
            "**Class balance.** Repeat-factor sampling {ref:lvis} on BDD100K (78,904 sampled lines) increases the frequency "
            "of rare classes; for lane-marking types, oversampling was tested and gave no benefit.",
            "**Augmentation.** Object: HSV jitter (0.015/0.7/0.4), translate 0.1, scale 0.5, horizontal flip 0.5, mosaic "
            "1.0, no mixup. Lane (CLRNet): horizontal flip, channel shuffle, brightness 0.85-1.15, hue/saturation +-10, "
            "motion/median blur and affine translation +-10 %.",
            "**Geometric features for range.** The range estimator uses the box height together with a per-vehicle-type "
            "height prior (Z = f*H/h), the camera profile (height, pitch, focal length) and a per-frame horizon estimated "
            "from vehicle boxes {ref:hoiem}.",
        ])
    elif key == "4. Model Training and Validation":
        w.p("**Lane models.** Six lane methods were screened on CULane validation with seed 17 (CLRNet 0.806, RESA-R50 "
            "0.781, LaneATT 0.760, UFLD 0.740, LSTR 0.595, Canny-Hough 0.121 F1). The three best ResNet-18 {ref:resnet} "
            "models were then trained with seeds 17/29/43 using the configurations below; the last epoch of the paper "
            "recipe is kept, frozen by SHA-256 on validation, and the test set is opened once per checkpoint.")
        w.table(["Model", "Optimizer / LR", "Schedule", "Epochs / batch", "Input"], [
            ["UFLD-R18", "SGD 0.1", "multi-step (25, 38)", "50 / 32", "288x800"],
            ["LaneATT-R18", "Adam 3e-4", "cosine", "15 / 8", "360x640"],
            ["CLRNet-R18", "AdamW 6e-4", "cosine", "15 / 16", "320x800, cut 270"],
        ], caption="Lane training configurations (RTX 5060 Ti)", widths=[1.3, 1.2, 1.3, 1.1, 1.3])
        w.p("**Object models.** The Task 2 protocol trains YOLOv8s, YOLOv10s, YOLO11s and YOLOv10n from COCO weights at "
            "640 px for 50 epochs (SGD, lr0 0.01, batch 16, seed 17) and selects by BDD100K val mAP50-95. YOLOv8s was then "
            "fine-tuned at 960 px with repeat-factor sampling (model D1, 12 epochs, lr0 0.002, seeds 17/29/43). Vietnamese "
            "fine-tunes add the A73 silver pool of one fold and are tested on the other fold: D4-7c (960 px) and R1 (the "
            "D4-7c recipe at 1280 px).")
        w.p("**Phone students (E5).** Nano models (yolo11n with 2.59 M parameters and yolo26n with 2.51 M) were trained on "
            "BDD100K at 960 px, optionally with A73 fold A data (run D-d), exported to TFLite FP16 at 544x960 and validated "
            "against gate G1 (TFLite mAP50 on 7 classes >= 0.5673). For lanes on the phone, CLRNet-R18 was exported to ONNX "
            "(opset 18) at 800x320 and 640x256, with an INT8 variant quantised on the backbone and neck only.")
        w.p("**Range, TTC and warnings.** Range combines size priors with a small residual MLP and inverse-variance cue "
            "fusion, followed by a per-track Kalman filter; TTC uses the scale change of the tracked box. Tracker "
            "selection (ByteTrack vs BoT-SORT) is done on KITTI sequences 0000-0010 and reported on 0011-0020.")
    elif key == "5. Evaluation Metrics":
        w.table(["Task", "Metric", "Definition / notes"], [
            ["Lane", "CULane F1", "Official evaluator, IoU 0.5 with 30 px lane width; also precision, recall and per-scenario F1"],
            ["Object (BDD100K)", "mAP50, mAP50-95", "COCO-style AP over 10 classes or 7 safety classes"],
            ["Object (Vietnamese)", "AP7", "Pooled AP50 over 7 safety classes, conf >= 0.25, IoU 0.5; paired session bootstrap CI (2,000 resamples)"],
            ["Tracking", "IDF1, MOTA", "KITTI report split"],
            ["Range / TTC", "AbsRel, TTC MAE", "KITTI; median absolute relative error and TTC mean absolute error"],
            ["Warnings", "Event recall / precision / F1, lead time, false onsets per 10 min", "CARLA scenarios and A73 drives"],
            ["Closed loop", "Collision-avoidance rate", "CARLA: warning TTC < 3.5 s for 2 frames, 1.2 s driver reaction"],
            ["Runtime", "p50 / p95 latency, FPS, dropped frames", "Per stage and end-to-end; sustained FPS over 10 min on phone"],
            ["Deployment", "Parity", "Fraction of boxes / lanes matching the PC reference (>= 0.95)"],
            ["Thermal", "Time to SEVERE, seconds at SEVERE, skin temperature", "Android thermal status and headroom API {ref:adpf}"],
        ], caption="Evaluation metrics", widths=[1.2, 1.6, 3.4])
    elif key == "6. Implementation Plan":
        w.bullets([
            "**Languages and frameworks.** Python 3.10-3.12 with PyTorch (torch 2.11, CUDA 12.8), Ultralytics 8.4.171 for "
            "training and 8.4.82 for TFLite export, official CLRNet / UFLD / LaneATT / RESA code pinned by commit, OpenCV.",
            "**Inference.** TensorRT FP16 engines for the PC detector, ONNX Runtime (CUDA EP on PC; CPU with XNNPACK on "
            "Android) for lanes, LiteRT 1.4.2 GPU delegate for the phone detector.",
            "**Android.** Kotlin 2.0, CameraX 1.4.1 {ref:camerax}, minSdk 29, arm64-v8a; four product flavours, the "
            "`proto` flavour being the ADAS prototype.",
            "**Environments.** Conda environment files per track (`envs/*.yml`), a digest-pinned Docker image for the "
            "fine-tuning machines, and a separate export virtual environment.",
            "**Process.** Experiments are pre-registered, run by scripts (`push_bench.ps1`, `lane_fps_stats.py`, gate "
            "scripts) and summarised in versioned reports under `docs/reports/`.",
        ])
    elif key == "7. Ethical Considerations":
        w.p("**Privacy.** Dash-cam video contains faces and number plates of road users who did not consent. The team "
            "blurred all evaluation and training frames with EgoBlur before data left the collection PC, keeps raw video out "
            "of git, and follows Vietnam's Law 91/2025/QH15 on personal data protection {ref:law91} and Decree 356/2025 "
            "{ref:decree356}, which apply from 1 January 2026. The record also shows a lapse: about 1,700 unblurred A73 "
            "frames were sent to a large language model for labelling during Task 2; the practice was stopped and documented. "
            "Open items are a written retention and deletion policy and a licence check for BDD100K crops sent to external "
            "services.")
        w.p("**Safety and honesty of claims.** The prototype is an offline research system. Warnings are OFF by default, "
            "the system never actuates the vehicle, and reports state confidence intervals, provisional labels and failed "
            "gates explicitly so that results are not over-interpreted.")
        w.p("**Licences and fairness.** BDD100K and CULane are used for non-commercial research only; CARLA code is MIT "
            "licensed. Evaluation per class and per scenario (for example night, no-line, curve) is reported so that weak "
            "conditions are visible rather than hidden in an average.")
