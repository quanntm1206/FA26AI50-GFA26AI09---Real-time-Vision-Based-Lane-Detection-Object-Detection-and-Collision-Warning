"""Chapters V, VI, VII and IX."""
F = "fig/"


def ch5(w, key):
    if key == "1. AI Model Integration":
        w.p("**PC runtime.** On the PC each model runs in its own worker (lane, object, depth/range). Workers read the "
            "same frame stream and write results tagged with `frame_id` and a monotonic timestamp; a fusion stage joins "
            "them by `frame_id`. ONNX Runtime and CUDA calls release the Python GIL, so the workers overlap on the GPU. "
            "Results older than 300 ms are marked stale, and the system fails closed: an unknown lane is treated as not in "
            "the ego path, a missing model yields `model_unavailable`, and an exception in the fusion hook is logged as "
            "`FUSION_HOOK_ERROR` without stopping the run.")
        w.p("**Interfaces.** Data exchange is defined by versioned JSON schemas in `contracts/`: `lane_frame_v1`, "
            "`track_frame_v1`, `depth_frame_v1`, `corridor_frame_v1` and `track_range_risk_v1`, with a camera profile and "
            "class mapping. Contract v2 fixes the conventions (vehicle frame x-forward / y-left, JSON null for unknown "
            "values, mandatory reason codes). The fusion hook has the signature `hook(frame, track_row, lane_row, "
            "lane_ground, depth, ages_ms)`, which allowed the depth track to plug its risk logic into the shared runtime.")
        w.figure(F + "en_architecture.png", "PC system architecture: parallel workers joined by frame_id")
        w.p("**Android integration.** On the phone, `AdasPipeline` runs detection, range, tracking, lane, marking type, "
            "lane events, lead selection and safe-gap / TTC assessment for each frame, as shown in the figure below. In the "
            "lane-optimised build the lane model runs asynchronously on its own thread and always takes the latest frame, "
            "while a `ThermalPolicy` reads the Android thermal status and headroom to cap the frame rate and decide how "
            "often the lane model runs (`laneEveryNth`).")
        w.figure(F + "en_android_flow.png", "Per-frame processing in the Android prototype (AdasPipeline)")
    elif key == "2. Data Flow and Processing":
        w.bullets([
            "**Input.** Camera frames (CameraX, 1280x720 RGBA on the phone) or video files with presentation timestamps, "
            "forced to be strictly increasing; frames arriving while the pipeline is busy are dropped (admission control "
            "with at most two frames in flight on the PC).",
            "**Object path.** YOLOv8s at 960 px (TensorRT FP16) with BoT-SORT on the PC, yolo11n 544x960 (LiteRT GPU FP16) "
            "with an IoU tracker on the phone; vehicle types are voted per track (first frame, then at most every 5th "
            "appearance, stop after 3 agreeing results, box >= 48 px).",
            "**Lane path.** A CULane-aspect crop is fed to CLRNet-R18 (fallback UFLD-R18); lanes are projected to the "
            "ground plane with the camera profile, an ego corridor is built and lane events are derived with constants from "
            "`lane_events_protocol_v1.json`.",
            "**Range and risk.** Size-prior range (with optional depth every 3rd frame on the PC), Kalman smoothing per "
            "track, lead-vehicle selection in the ego lane, TTC from scale change, safe-gap rule based on Circular 38/2024 "
            "{ref:tt38} distances.",
            "**Output.** Overlay video or MJPEG stream, server-sent events for a browser dashboard, and log files "
            "(`run.json`, `metrics.csv`, `events.csv`, `thermal.csv`) used by the benchmark scripts.",
        ])
    elif key == "3. Deployment Strategy":
        w.table(["Target", "Models and runtime", "Packaging"], [
            ["RTX 4060 laptop (final PC)", "YOLOv8s@960 TensorRT FP16 engine (built per GPU, sidecar JSON with GPU / TRT version); CLRNet-R18 ONNX Runtime CUDA EP; Depth Anything V2-S every 3rd frame", "Python package `adas-baselines`, live server + browser dashboard, Windows launcher `ADAS_Prototype.exe`"],
            ["Galaxy A73 (Snapdragon 778G)", "yolo11n 544x960 TFLite FP16 on LiteRT 1.4.2 GPU delegate; CLRNet-R18 800x320 ONNX Runtime 1.20 CPU with XNNPACK (4 threads)", "Android APK, flavour `proto` (`com.fa26ai71.adasproto`), models pinned by SHA-256 in manifests"],
            ["Phone + PC (prototype v1)", "Phone streams frames over TCP to the PC, which runs the full pipeline", "Binary wire format `ADAS` magic + JSON header + payload"],
        ], caption="Deployment targets", widths=[1.4, 3.0, 1.8])
        w.p("Model export is scripted: Ultralytics export to ONNX and TensorRT for the PC, Ultralytics 8.4.82 to TFLite "
            "FP16 via onnx2tf for the phone, and `export_quan_lane_onnx.py` (opset 18, fixture-based tolerance checks) for "
            "lane models. Every exported file is checked for parity with its PC reference and pinned by SHA-256 in a "
            "manifest; the app refuses unpinned models (`MODEL_HASH_UNPINNED`). Weights, datasets and videos are stored "
            "outside git and indexed in `docs/ARTIFACTS.md`.")
    elif key == "4. Scalability and Maintenance":
        w.bullets([
            "**Versioned contracts.** New fields are added through new schema versions (v1 to v2) so that tracks can "
            "evolve independently; a regression test accompanies every contract change.",
            "**Pluggable models.** Lane and detector variants are registered in manifests (`LaneVariants`, "
            "`e5_phone_variants.json`) with input size, precision and hash, so a new model can be benchmarked through intent "
            "extras without code changes in the pipeline.",
            "**Branch strategy.** Work happens on `<area>/<type>-<topic>` branches (object, lane, pipeline, app, tooling); "
            "a release branch rolls up accepted work; 23 retired branches are preserved as archive tags.",
            "**Testing.** Python and Android unit tests, golden decoder tests and automated gates run before hand-off.",
            "**Scaling compute.** On the PC, process workers with an 8-slot shared-memory ring and per-model frame skipping "
            "(`--every MODEL=N`) allow more models without blocking; on the phone, the thermal policy trades lane frequency "
            "for sustained frame rate.",
        ])


def ch6(w, key):
    if key == "1. Results and Analysis":
        w.h("1.1 Lane detection", 3)
        w.p("The table below reports CULane test F1 for the three confirmed lane models (three seeds each). Our results "
            "are within about one point of the published values; CLRNet-R18 is the most accurate model and leads LaneATT "
            "by 4.19 points (Welch t of about 16, p < 0.001).")
        w.table(["Model", "Paper F1", "Val F1 (mean +- sd)", "Test F1 seeds 17/29/43", "Test F1 (mean +- sd)", "Test P / R", "PC p50"], [
            ["UFLD-R18", "68.40", "74.28 +- 0.41", "69.35 / 69.44 / 69.54", "69.44 +- 0.10", "70.70 / 68.23", "8.0 ms"],
            ["LaneATT-R18", "75.09", "76.78 +- 0.77", "74.91 / 75.36 / 74.58", "74.95 +- 0.39", "82.32 / 68.79", "6.5 ms"],
            ["CLRNet-R18", "79.58", "79.89 +- 0.43", "79.29 / 78.87 / 79.26", "79.14 +- 0.23", "86.68 / 72.81", "8.5 ms"],
        ], caption="Lane detection results on CULane (F1 %, IoU 0.5)", widths=[1.0, 0.7, 1.0, 1.3, 1.0, 0.9, 0.6], size=8.5)
        w.figure(F + "en_lane_f1.png", "CULane test F1: published vs. reproduced (error bars: sd over 3 seeds)", width=5.0)
        w.p("Single-seed test runs of the other methods gave RESA-R50 75.48, LSTR 49.74 and Canny-Hough 11.92 F1. Per "
            "scenario, CLRNet is strong in normal scenes (0.932) but weak without markings (0.515), on curves (0.682), under "
            "dazzle (0.728) and at night (0.746), as shown in the per-scenario heat map below. The INT8 CLRNet (backbone and "
            "neck quantised) keeps CULane test F1 at 0.7927 vs. 0.7934 for FP32 ONNX on the PC. On the PC, lane plus marking "
            "type runs at p95 53.35 ms on the RTX 5060 Ti. The lane-marking classifier reached 0.946 accuracy on the locked "
            "BDD100K test (0.004 below its gate) and 0.991 on A73 data.")
        w.figure(F + "j_lane_scen.png", "CULane test F1 per scenario for the evaluated lane methods")
        w.h("1.2 Object detection and tracking", 3)
        w.figure(F + "en_detectors.png", "Task 2 detector comparison on BDD100K val (640 px, seed 17)", width=5.0)
        w.p("YOLOv8s achieved the highest BDD100K val mAP50-95 (0.2999; three seeds 0.2989 +- 0.0012), ahead of YOLOv10s "
            "(0.2967) and YOLO11s (0.2957). The lead over YOLOv10s (+0.0026, CI [+0.0001, +0.0051]) is close to seed noise, "
            "so the choice is also justified by tooling (segmentation and TensorRT support). At 960 px YOLOv8s reaches "
            "0.3199 and the D1 fine-tune reaches mAP50 0.6303 / mAP50-95 0.3797 on the 7 safety classes. With TensorRT FP16 "
            "at 960 px the detector runs at p50 6.30 ms / p95 7.67 ms on the RTX 4060 laptop, meeting the 12 ms gate. For "
            "tracking, BoT-SORT at 960 px reached IDF1 0.7117 and MOTA 0.6419 on the KITTI report split, slightly above "
            "ByteTrack at 640 px (IDF1 0.7068).")
        w.table(["Model (truth set GT4/GT4w2)", "Fold A AP7", "Fold B AP7", "Verdict"], [
            ["D1 (YOLOv8s, BDD only)", "0.4360", "0.4213", "Reference"],
            ["D4-7c (+ A73 data, 960 px)", "+0.041 [-0.002, +0.090]", "+0.053 [+0.028, +0.074]", "Not accepted (fold A CI includes 0)"],
            ["R1 (+ A73 data, 1280 px)", "0.4928 (+0.0568 [+0.0227, +0.1036])", "0.4799 (+0.0586 [+0.0410, +0.0935])", "Accepted (provisional)"],
            ["R1 vs D4-7c", "+0.0167 [+0.0075, +0.0375]", "+0.0066 [-0.0032, +0.0301]", "Most gain comes from local data, not 1280 px"],
        ], caption="Effect of Vietnamese fine-tuning on held-out A73 folds (paired session bootstrap 95 % CI)", widths=[1.8, 1.5, 1.5, 1.4], size=8.5)
        w.p("Fine-tuning on Vietnamese data improves AP7 on unseen sessions by about +0.057 to +0.059 in both folds; the "
            "1280 px input adds only a small part of this gain. A silver-only fine-tune (D3) collapsed (pedestrian "
            "predictions fell from 121 to 10), and human-only labels (R9) matched D4, so the silver labels did not add "
            "measurable value.")
        w.h("1.3 Phone detector (E5)", 3)
        w.table(["Run", "Model / data", "TFLite FP16 mAP50 (7 cls)", "mAP50-95", "Params", "G1 (>= 0.5673)"], [
            ["D-a", "yolo26n, seed 17", "0.5742", "0.3436", "2.51 M", "PASS"],
            ["D-b", "yolo11n, seed 17", "0.5748", "0.3461", "2.59 M", "PASS"],
            ["D-c", "yolo11n, seed 29", "0.5745", "0.3451", "2.59 M", "PASS"],
            ["D-d", "yolo11n + A73 fold A", "0.5788", "0.3460", "2.59 M", "PASS"],
        ], caption="Phone-sized students on BDD100K val (544x960 TFLite FP16)", widths=[0.6, 1.6, 1.4, 0.9, 0.8, 0.9])
        w.p("On the held-out A73 fold B, D-d (yolo11n with local data) reaches AP7 0.4217 against 0.3479 for D-b, i.e. the "
            "nano model with Vietnamese data matches the PC D1 model (difference +0.0004, CI includes 0). The input-size "
            "sweep on the A73 (table below) shows that only 544x960 passes G1; INT8 on the GPU delegate is faster but fails "
            "phone parity (mAP50 0.523, box match 0.767).")
        w.table(["Input", "FP16 GPU total p50", "BDD mAP50", "Note"], [
            ["320x576", "31.0 ms", "0.454", "Fails G1"],
            ["384x672", "40.3 ms", "0.505", "Fails G1"],
            ["448x800", "55.5 ms", "0.544", "Fails G1"],
            ["544x960", "74.6 ms (62.5 ms inference)", "0.5747", "Selected; parity 99.45 % boxes matched"],
        ], caption="Detector input-size sweep on Galaxy A73", widths=[1.0, 1.8, 1.0, 2.4])
        w.figure(F + "e5_pareto.png", "E5 phone variants: accuracy vs. benchmark FPS on the Galaxy A73")
        w.h("1.4 Range, TTC and warnings", 3)
        w.p("Monocular range from size priors reaches a median AbsRel of 0.069 on KITTI, and TTC has an MAE of 0.937 s. "
            "Fusing depth-network cues did not help (AbsRel 0.140 vs. 0.105 for size-only), a negative result that led the "
            "team to keep the size-prior estimator as the main cue. In CARLA, the FCW event recall rises from 0.82 to 0.91 "
            "with the R1 detector, but the median lead time is -1.9 s, i.e. warnings are typically late. A 56 m range gate "
            "on warnings, motivated by Circular 38/2024, reduced false FCW onsets on A73 test clips from 7.33 to 4.00 per 10 "
            "minutes.")
        w.figure(F + "en_carla.png", "Closed-loop collision avoidance in CARLA", width=5.0)
        w.p("In closed-loop CARLA tests the system avoided 23 of 34 collisions (0.68): 18/22 rear-end scenarios at or below "
            "50 km/h (0.82, CI 0.61-0.93) but only 3/8 above 50 km/h. False alarms were 2.05 onsets per 10 minutes in CARLA "
            "(CI 0.75-4.46) and 19.3 per 10 minutes on real A73 driving with R1 (22.1 with D1), which is why FCW stays off "
            "by default. For lane events on the A73 drive (silver labels, post-hoc scoring), recall was 0.986 and precision "
            "0.852, with about 4.1 false alarms per hour; the first protocol-correct scoring failed the direction gate "
            "(0.94). CARLA lane-crossing event F1 was 0.727 (Town13) and 0.881 (Town13x), both below the 0.90 gate.")
        w.h("1.5 Real-time performance", 3)
        w.p("**PC.** The full parallel pipeline (detector, segmentation mask, lane, depth, tracking, fusion) ran at "
            "17.6-18.1 FPS on the RTX 4060 laptop with TensorRT, with end-to-end p95 of 122.7-128 ms and 39-41 % of frames "
            "dropped, and at 29.2 FPS on the RTX 5060 Ti. Both fail the INT-01 gate of 29.5 FPS. Per-model p50 on the "
            "laptop was about 53 ms (object), 42 ms (mask), 35 ms (lane) and 28 ms (depth); the laptop is also CPU-bound "
            "(BoT-SORT 22.1 ms vs. ByteTrack 7.2 ms).")
        w.p("**Phone.** On the Galaxy A73, the detector alone (yolo11n 544x960 FP16 GPU) sustains 9.58 FPS over 10 minutes "
            "and only reaches the MODERATE thermal state. Adding the CLRNet lane model changes the picture: CLRNet-R18 "
            "800x320 FP32 needs 423 ms per inference with default threads and 282 ms with the XNNPACK execution provider and "
            "4 threads (98 % of the lane call is inference; the ROI-gather head alone takes about 230 ms). Alternatives were "
            "measured and rejected: NNAPI 1,266 ms, INT8 272 ms but parity 0.827, 640x256 346 ms but below the F1 gate, and a "
            "GPU-backbone split that lost its gain to 65-98 ms of layout copies.")
        w.table(["Thermal policy", "FPS (10 min)", "Lane results/s (min 4-10)", "Max skin temp.", "Verdict"], [
            ["v1 synchronous (old app)", "1.263", "0.117", "42.1 C (stopped at 279 s)", "-"],
            ["v2 (reference)", "2.990", "0.476", "44.6 C", "Reference"],
            ["v3", "2.925", "1.040", "46.1 C", "Fail (50 s CRITICAL)"],
            ["v4 headroom", "3.308", "1.162", "44.7 C", "Pass, new default"],
            ["v5", "3.233", "0.800", "43.6 C", "Pass"],
            ["v6", "2.970", "0.955", "43.3 C", "Pass (coolest)"],
        ], caption="Sustained performance on Galaxy A73 with lane on (async lane, XNNPACK 4 threads, one run each)", widths=[1.6, 0.9, 1.3, 1.4, 1.0])
        w.figure(F + "lane_rps.png", "Lane results per second over a 10-minute replay for each configuration", width=5.2)
        w.p("Every configuration with the lane model on reached the SEVERE thermal state after 110-190 s. The best policy "
            "(v4) raised sustained throughput from 1.26 to 3.31 FPS and lane results from 0.12 to 1.16 per second, but this "
            "is close to the cap the policy itself imposes at SEVERE (about 1.25 lane results/s). In the first two minutes, "
            "before heating, the same build reaches 9.51 FPS. These numbers come from one run per configuration with "
            "uncontrolled ambient temperature and should be confirmed with repeated, temperature-controlled runs.")
    elif key == "2. Discussion":
        w.p("**RQ1 (lanes).** Reproductions match published CULane results within about one point and are stable across "
            "seeds (sd 0.10-0.39), which supports CLRNet-R18 as the accuracy choice. However, the per-scenario analysis shows "
            "that the conditions most relevant to Vietnamese roads (missing markings, night, dazzle) are exactly where all "
            "methods are weakest.")
        w.p("**RQ2 (objects).** Differences between YOLOv8s, YOLOv10s and YOLO11s on BDD100K are within about 0.004 "
            "mAP50-95, comparable to seed noise, while local fine-tuning gives a much larger and statistically supported "
            "gain (+0.06 AP7). The practical lesson is that data matters more than detector version for this domain; it is "
            "also why a 2.6 M-parameter nano model with local data can match the PC model on Vietnamese frames.")
        w.p("**RQ3 (range, TTC, warnings).** Range accuracy on KITTI is good, but warning timing is the weak point: late "
            "warnings above 50 km/h and false alarms on real roads mean that FCW is not ready to be switched on. This is "
            "consistent with literature noting that scale-based TTC becomes noisy at long range {ref:stein}, and with the "
            "speed-dependent distances of Circular 38/2024 that require reliable detection beyond 56 m.")
        w.p("**RQ4 (real time).** On the PC the combined pipeline is limited by the sum of models and by CPU-side tracking, "
            "so the 29.5 FPS gate was missed on the laptop. On the phone, the limiting factor is not detector latency but "
            "heat: the CPU-bound lane model loads all big cores, the device throttles within minutes, and the thermal policy "
            "then caps throughput. Faster settings only heat the phone sooner. The relevant optimisation target is therefore "
            "energy per lane result at thermal equilibrium, not cool-device latency.")
        w.p("**Limitations.** Vietnamese data cover one day and one route; part of the labels are agent-generated; phone "
            "results come from one device, mostly in video-replay mode with a JPEG re-encode per frame, and from single runs; "
            "the Galaxy Tab S9 FE was not measured; no power measurements exist yet.")
    elif key == "3. Recommendations":
        w.p("Based on the measured bottleneck, the following prioritised actions are recommended for the phone deployment "
            "(expected effects are estimates unless marked as measured):")
        w.table(["Priority", "Action", "Expected effect"], [
            ["1", "Merge the lane-optimised app branch (async lane, XNNPACK-4, thermal policy v4) into the release", "Measured: 1.26 -> 3.31 FPS sustained; lane 0.12 -> 1.16 results/s"],
            ["2", "Make yolo11n 544x960 GPU the default detector instead of yolov8s INT8 320 on CPU", "Measured (lane off): 5.06 -> 9.58 FPS; mAP50 0.29 -> 0.575"],
            ["3", "Per-stage timing, energy logging, removal of the JPEG round-trip in replay, fewer bitmap copies; retune headroom thresholds (about 0.95/0.90)", "Representative measurements; modest CPU and heat reduction"],
            ["4", "Replace the CLRNet head with a GPU-friendly row-anchor lane student (UFLDv2-style {ref:ufldv2}) distilled from CLRNet, run as TFLite FP16 on the GPU, F1 drop limited to about 5 points", "Estimated: lane 70-110 ms on GPU, CPU mostly idle, 6-9 FPS sustained with lane at 2-3 Hz"],
            ["5", "Move the detector to the NPU with INT8 (yolo26n or yolo11n, higher-precision box head), after checking Hexagon support on Snapdragon 778G", "Estimated: detector below 30 ms; frees the GPU for lanes"],
            ["6", "Temporal scheduling: fixed-rate lane with smoothing, detection every second frame with a Kalman tracker", "Estimated: 1.5-2x displayed FPS; needs its own accuracy protocol"],
        ], caption="Recommendations for sustained real-time performance on the phone", widths=[0.6, 3.4, 2.2])
        w.p("For the PC pipeline, the recommendations are to run depth and segmentation less often or drop them when they "
            "do not change warnings, to use ByteTrack instead of BoT-SORT on CPU-limited laptops, and to evaluate a "
            "multi-task model with a shared backbone {ref:yolopv2}. For warnings, more Vietnamese data with human labels and "
            "speed-aware gating are needed before FCW can be enabled. All new experiments should follow the existing "
            "pre-registration practice with at least three runs per configuration and controlled ambient temperature on the "
            "phone.")
    elif key == "4. Personal Reflection (Optional)":
        w.p("[CONFIRM: rewrite in the team's own words] The most valuable lesson of the project was that careful "
            "measurement changes conclusions. Several early claims (single-seed detector rankings, an INT8 model that "
            "seemed to work, a fast phone configuration measured over two minutes) did not survive repeated or longer "
            "experiments. Pre-registering protocols felt slow at first, but it prevented us from tuning on test data and "
            "made the supervisor reviews constructive. We would start the phone track earlier and collect more local data "
            "over several days and weather conditions if we started again.")


def ch7(w, key):
    if key == "1. Summary of Findings":
        w.bullets([
            "CLRNet-R18 is the most accurate lane model in our study (CULane test F1 79.14 +- 0.23 over three seeds), within "
            "half a point of the published value.",
            "YOLOv8s, YOLOv10s and YOLO11s perform within seed noise on BDD100K; fine-tuning on Vietnamese dash-cam data "
            "improves AP7 on held-out sessions by about +0.06, and a yolo11n student with local data matches the PC model.",
            "Monocular range is accurate on KITTI (AbsRel 0.069), but FCW warnings are often late and false alarms on real "
            "roads remain too frequent, so warnings stay disabled.",
            "The PC pipeline reaches 17.9 FPS on the RTX 4060 laptop and 29.2 FPS on the RTX 5060 Ti, missing the 29.5 FPS "
            "gate; the phone sustains 9.6 FPS for detection alone but only 3.3 FPS with lanes because of thermal "
            "throttling caused by the CPU-bound lane model.",
        ])
    elif key == "2. Contributions and Reflections on the Project":
        w.p("The project contributes (i) a reproducible, multi-seed benchmark of six lane detectors and four YOLO "
            "detectors under one protocol; (ii) a privacy-processed Vietnamese dash-cam evaluation set with session-level "
            "folds and bootstrap confidence intervals; (iii) an integrated PC and Android ADAS prototype with versioned "
            "contracts and fail-closed behaviour; and (iv) a thermal-aware study of sustained ADAS inference on a mid-range "
            "phone, including a scheduling policy that improved sustained lane throughput about tenfold over the original "
            "app.")
        w.p("What worked well was the separation into tracks with explicit contracts and automated gates, which allowed "
            "parallel work and reliable integration. What could be improved is the early allocation of time for data "
            "collection and on-device work, which turned out to be the hardest parts. We hope that the evidence and tools "
            "produced here will help future teams build camera-only assistance that is honest about its limits and useful "
            "on the phones people already own.")
    elif key == "3. Limitations and Future Work":
        w.p("**Limitations.** Local data come from a single drive; some ground truth relies on agent verdicts; the phone "
            "results are from one device, one clip and single runs; no energy measurements were taken; warning evaluation in "
            "CARLA uses simulated sensors and simplified driver reactions.")
        w.p("**Future work.** (1) Move the lane model off the CPU with a distilled row-anchor student on the phone GPU and "
            "the detector to the NPU; (2) adopt temperature-controlled, repeated 20-minute benchmarks with per-stage timing "
            "and energy per result; (3) collect multi-day, multi-weather Vietnamese data with human labels; (4) evaluate a "
            "shared-backbone multi-task network; (5) measure the Galaxy Tab S9 FE and other mid-range devices; and (6) "
            "improve FCW lead time with speed-aware TTC and better long-range detection before any on-road use.")


APPENDICES = [
    ("Appendix A. Key numbers and their sources", [
        ["CULane test F1 CLRNet-R18 79.14 +- 0.23", "release: docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md"],
        ["BDD val mAP50-95 YOLOv8s 0.2999", "object/feat-object-report: docs/reports/object/FA26AI71_Object_Report.md"],
        ["R1 AP7 +0.057 / +0.059", "same, sections 7-8"],
        ["TensorRT FP16 p95 7.67 ms (RTX 4060)", "same, section 4"],
        ["PC pipeline 17.9 / 29.2 FPS", "same, section 4; ch5_assets/int01_*.json"],
        ["E5 students, input sweep, phone FPS", "release: docs/reports/e5/E5_report.md, phone_fps_v1.json"],
        ["Lane phone latency and thermal policies", "app/exp-lane-phone-fps: docs/reports/lane/LANE_FULL_REPORT.md"],
        ["CARLA crash and false-alarm tests", "release: docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/"],
        ["Range / TTC KITTI", "release: docs/key_numbers.json"],
    ]),
    ("Appendix B. Integration gate thresholds", [
        ["Detector total p95 latency", "<= 12 ms"],
        ["Throughput (30 FPS camera)", ">= 29.5 FPS"],
        ["Dropped frames", "<= 1 %"],
        ["End-to-end p95 latency", "<= 66 ms"],
        ["Peak VRAM", "<= 8192 MB"],
        ["Depth cadence / stale limit", "every 3rd frame / 300 ms"],
        ["Track-id ratio / median track length", ">= 0.95 / >= 5 frames"],
        ["Phone detector G1 (TFLite mAP50, 7 classes)", ">= 0.5673"],
        ["Phone lane G2 (app-path VAL F1)", ">= 0.795368"],
        ["Phone parity (boxes / lanes)", ">= 0.95"],
    ]),
    ("Appendix C. Repository branches", [
        ["release/fa26ai71-20261104", "Roll-up of accepted work (reports, E5 phone bench, object report)"],
        ["lane/exp-task2-repro", "Lane Task 2 reproduction pack"],
        ["object/train-m1/m2/m3-*", "Task 2 detector training machines (YOLOv10s / YOLO11s / YOLOv8s)"],
        ["object/dev-d4-base, object/exp-small-box-gt5, object/exp-e5-phone-students", "Fine-tuning, small-box study, phone students"],
        ["pipeline/feat-khang-prototype-v1, pipeline/feat-khang-handoff", "Depth / TTC prototype pipeline"],
        ["app/exp-e5-phone-bench, app/exp-lane-phone-fps", "Android benchmarks; lane FPS and thermal policy study"],
        ["tooling/feat-repo-tidy", "Branch tidy, artifact index"],
    ]),
]


def ch9(w):
    w.p("The appendices collect supplementary material. Full reports, protocols, scripts and raw summaries are in the "
        "project repository; weights and videos are listed in `docs/ARTIFACTS.md`.")
    for title, rows in APPENDICES:
        w.h(title, 2)
        w.table(["Item", "Value / source"], rows, widths=[2.6, 3.6])
    w.h("Appendix D. Reproduction commands (examples)", 2)
    for cmd in [
        "pip install -e .  &&  scripts/verify.sh",
        "python -m adas_baselines.app.live_server --backend khang ...",
        "powershell scripts/phone/push_bench.ps1 -Stage stream -ThermalPolicy app -Lane on -LaneMode async",
        "python scripts/phone/lane_fps_stats.py stats <run_dir>",
    ]:
        w.p("`" + cmd + "`", align="left", space_after=2)
