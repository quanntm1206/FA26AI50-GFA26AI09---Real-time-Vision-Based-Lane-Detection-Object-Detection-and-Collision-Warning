# sys glossary (ch3 + ch5)

| Term | Definition | First file |
|---|---|---|
| A73 | Samsung Galaxy A73 (SM-A736B), the single target phone: Snapdragon 778G SM7325, Adreno 642L GPU, Hexagon 770 HTP v68 | ch3_method.md |
| Amendment N | A written change to `app_fps_protocol_v1.json`, registered with its gate before the run it governs | ch3_method.md |
| ABBA | On-device test with run order A, B, B, A (A = default, B = candidate) to spread drift and heat over both arms | ch3_method.md |
| LOSO | Leave-one-segment-out selection of a parameter over the 11 owner-labelled A73 segments | ch3_method.md |
| IVBSS | Integrated Vehicle-Based Safety Systems field test; its FCW definition is the owner-label standard for a valid threat; its alert pulse pattern is the model for the imminent sound | ch3_method.md |
| Owner labels | Single-rater labels (valid / invalid, threat developed, tier) by the project owner | ch3_method.md |
| Tier A / tier B | External comparison: A = each system's own models and rule; B = its detections and range fed into our rule | ch3_method.md |
| OURS | The shipped system = S12 stack (S0 plus the S12 onset gate), as arm of amendments 74 and 75 | ch3_method.md |
| NAIVE | Simple monocular FCW baseline in the same APK: app range, raw box-scale TTC, no EKF, no on40, no S12 | ch3_method.md |
| F0 ... F13 | Frame-rate campaign variants (F0 = CLRNet on CPU baseline; F11 = lane on HTP; F12 = thermal policy app_v9; F13 = smoother v2 + lane spacing by speed, the shipped base) | ch3_method.md |
| F11U | F11 with the thermal cap removed (ceiling, 1 run, report only) | ch5_deployment.md |
| T10 / T15 | Frame-rate targets: mean FPS over minutes 5-20 of at least 10 / over minutes 0-5 of at least 15 | ch5_deployment.md |
| warn_rate | Report column tested by T10 (protocol name `fps_5_20min`); a frame rate of the warning path, not a warning count | ch5_deployment.md |
| det_rate | Detections per second over minutes 5-20; gate of at least 5 | ch5_deployment.md |
| L3 / R1 / G5 | Campaign gates: no CRITICAL thermal sample (L3); lane results per second at least 1.16 (R1); lane backend is the HTP on every run (G5) | ch5_deployment.md |
| G1 (parity) | Lane parity gate, phone against PC replica, at least 0.95; "tolerant" version in amendment 1c | ch5_deployment.md |
| G3 | Lane-event agreement with the CLRNet reference (events), or per-frame agree rate (G3_frame) | ch5_deployment.md |
| S0 | Measured TTC stack: range v2m, TTC ekf_h, gate on40 (plus geo_hold lead), made the default by amendment 16 | ch3_method.md |
| S12 | Onset gate that blocks a new lead warning on a divided road when the lead closes faster than the ego can drive towards it (offline OSM table, GPS, m = 2 m/s) | ch3_method.md |
| on40 | TTC gate: drop the lead TTC when range is unknown or above 40 m, or implied closing speed above 25 m/s | ch3_method.md |
| geo_hold | Lead selection: lane polygon first, flat-road geometric corridor (|X| at most 1.75 m) as fallback, last lead held up to 2.0 s | ch3_method.md |
| ekf_h / EKF-h | Extended Kalman filter on state [ln scale, 1/TTC] with box height as measurement, plus hysteresis (on 2.7 / 1.5 s, off 3.2 / 1.8 s, hold 0.5 s) | ch3_method.md |
| v2m / V2-M | Range from box height with per-class near-face heights fitted against the nearest corner | ch3_method.md |
| TTC | Time to collision | ch3_method.md |
| FCW | Forward collision warning | ch3_method.md |
| SimpleTracker | Greedy IoU (at least 0.3) association with no motion model; the phone tracker | ch3_method.md |
| ByteTrack | Two-stage score-matching tracker with a Kalman model; PC tracker and phone candidate (not adopted) | ch3_method.md |
| D1 | PC detector: YOLOv8s fine-tuned at 960 with repeat-factor sampling; teacher of the phone models | ch3_method.md |
| D-b / D-d | YOLO11n phone detectors (E5): D-b on BDD100K; D-d also on A73 fold A frames repeated 10 times; D-d is shipped | ch3_method.md |
| E5 | Experiment that trained four nano phone detectors with the D1 recipe | ch3_method.md |
| RFS | Repeat-factor sampling for rare classes (threshold t = 0.2 here) | ch3_method.md |
| Student (lane) | UFLDv2-style row-anchor ResNet-18 distilled from CLRNet-R18; D2 (`a13d2`) = fine-tune with ignored uncertain pseudo-label slots (amendment 13) | ch3_method.md |
| Hexagon HTP | Qualcomm Hexagon Tensor Processor; runs the lane student through ONNX Runtime QNN | ch3_method.md |
| QNN | Qualcomm AI Engine Direct; ONNX Runtime execution provider used for the HTP | ch5_deployment.md |
| LiteRT / TFLite | On-device runtime and model format used for the detector (GPU delegate); names as used in the app and protocol | ch5_deployment.md |
| fp16 | 16-bit floating point export of the detector (TFLite fp16, GPU delegate with precision loss allowed) | ch5_deployment.md |
| QDQ | Quantize-Dequantize ONNX format; here u16 activations with u8 per-channel weights for the student | ch5_deployment.md |
| u8 / u16 | Unsigned 8-bit / 16-bit activation quantisation | ch5_deployment.md |
| PTQ | Post-training quantisation (no retraining), with calibration images | ch5_deployment.md |
| SQNR | Signal-to-quantisation-noise ratio between int8 and fp32 tensors (dB) | ch5_deployment.md |
| GridSample | Sampling op in CLRNet's refinement head; fed by coordinate arithmetic that int8 destroyed | ch5_deployment.md |
| Thermal policy app_v9 / v10 | Frame-rate caps by Android thermal status (20 / 17 / 12 / 5 FPS at NONE / LIGHT / MODERATE / SEVERE); v10 raises the MODERATE headroom step from 5 to 10 FPS | ch3_method.md |
| NONE / LIGHT / MODERATE / SEVERE | Android thermal status levels | ch5_deployment.md |
| adaptive (schedule) | Detector keyframes: every 3rd frame without a lead, every 2nd with a lead, every frame when TTC at most 4.0 s or range at most 15 m | ch3_method.md |
| lane_every = speed | Lane model runs once per about 3 m of travel (2-8 frames) | ch3_method.md |
| replay_pipeline | Decoder converts frame N+1 while frame N is processed (one latest-frame slot) | ch3_method.md |
| LaneCleaner / LaneSmoother | Post-processing of the live lanes (drop sideways excursions; EMA smoothing) | ch3_method.md |
| ADVISORY / IMMINENT / TAILGATE | Alert tiers: level 1 (yellow, chime) / level 2 (flashing red, pulse burst) / headway tier (visual only, off by default) | ch3_method.md |
| NHTSA | US National Highway Traffic Safety Administration; source of the auditory design guidance | ch5_deployment.md |
| mAP50 / AP7 | Mean average precision at IoU 0.5 (seven classes) / AP over seven classes on the A73 folds | ch5_deployment.md |
| Fold A / fold B | Two halves of the human-labelled A73 frames; D-d trains on A, is evaluated on B | ch5_deployment.md |
| CULane F1 | Official lane F1 (IoU 0.5, width 30) | ch3_method.md |
| KITTI ladder | Descriptive comparison on 16 KITTI clips that swaps one pipeline part at a time from PC to phone (amendments 27, 28) | ch5_deployment.md |
