# base: glossary (term | definition | first file)

| term | definition | first file |
|---|---|---|
| amendment N | key `amendment_N` of the registered protocol app_fps_protocol_v1.json; a dated, pre-registered extension | ch2_background.md |
| FCW | forward collision warning | ch2_background.md |
| TTC | time to collision; under constant relative velocity, 1/(d ln h / dt) from box height h | ch2_background.md |
| NMS | non-maximum suppression | ch2_background.md |
| RFS | Repeat-Factor Sampling (LVIS); here t = 0.2 | ch2_background.md |
| GMC | camera-motion compensation in BoT-SORT | ch2_background.md |
| IVBSS owner labels | warning onsets judged valid or invalid by one person on video using the IVBSS definition (vehicle on actual or intended path) | ch2_background.md |
| tier A / tier B | amendment 75 comparison: A = each system's own models and rule; B = its detections or range fed into our warning rule | ch2_background.md |
| OURS, OP, FP, VCA, LYNE, OADAS, SDI | OURS = shipped pipeline; OP = openpilot v0.11.2; FP = flowpilot; VCA = Vehicle-CV-ADAS; LYNE = Lyne-ADAS; OADAS = open-adas; SDI = self-driving-ish | ch2_background.md |
| on40 | TTC gate of the shipped stack (range history and 40 m limit) | ch2_background.md |
| ekf_h / EKF-h | extended Kalman filter on [ln scale, 1/TTC] per track | ch2_background.md |
| v2m / V2-M | height prior fitted per class against distance to the nearest face of the 3D box | ch4a_perception.md |
| FUc, L1, L2, T3, D5 | distance cue fusion; learned residual head; camera-invariant head; EKF-h plus KLT scale cue; v13 road-plane + size distance method | ch4a_perception.md |
| LS-5 | least-squares fit of ln h over 5 frames | ch4a_perception.md |
| D1, D4, D4-7c, R1, R5 | detector chain: D1 = YOLOv8s at 960 + RFS; D4 = A73 fine-tune (10 classes); D4-7c = seven classes; R1 = D4-7c recipe at 1280; R5 = drop pedestrian + bicycle | ch4a_perception.md |
| D-b, D-d | phone detector YOLO11n (BDD RFS); D-d adds A73 fold A labels | ch4a_perception.md |
| AP7 | pooled AP50 over 7 classes on A73, conf >= 0.25, IoU 0.5, remap on | ch4a_perception.md |
| GT1, GT3c, GT4, GT4w2, GT4s | A73 object truth versions (human review; + agent verdicts; + W2 verdicts; sure-only) | ch4a_perception.md |
| fold A / fold B | two session-group folds of the 597 A73 and dashcam eval frames | ch4a_perception.md |
| silver pool, embargo | auto-labelled training frames; 850 never-opened frames | ch4a_perception.md |
| C13 to C16 | line-type classifier versions; C16 = shipped | ch4a_perception.md |
| a13d2 | UFLDv2 student after amendment 13 (ignore-rule pseudo-labels) | ch4a_perception.md |
| G3 (phone) | share of frames where phone ego lanes agree with CLRNet | ch4a_perception.md |
| E1 | integrated-pipeline KITTI study of the ego corridor | ch4a_perception.md |
| INT-01, RT-01, TRK-01 | registered gates: parallel pipeline fps, detector latency, tracking | ch4a_perception.md |
| remap | post-prediction rule: rider called pedestrian or motorcycle called bicycle corrected (Vietnamese video only) | ch4a_perception.md |
