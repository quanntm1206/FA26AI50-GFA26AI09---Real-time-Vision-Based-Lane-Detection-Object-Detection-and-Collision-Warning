# Appendix C material moved from Chapter 2

## C.2.1 Published COCO accuracy of the detectors we started from

These numbers come from the model authors' benchmarks and are not comparable with our BDD100K numbers: the detectors scored 10 to 13 points lower on BDD100K than on COCO in our own runs.

| Model | COCO val mAP50-95 (published) |
|---|---|
| YOLOv10-N [9] | 38.5 |
| YOLOv8s [10] | 44.9 |
| YOLOv10s [9] | 46.3 |
| YOLO11s [10] | 47.0 |

Source: values as in the 17/11 report and the paper-value file of the Task 2 report.

## C.2.2 The YOLO family

YOLOv8 and YOLO11 are released by Ultralytics [10] (version 8.4.171 used); they share a loss of box regression, classification and distribution focal loss. YOLOv10 [9] removes non-maximum suppression at inference by training with two assignment heads. YOLO26 was announced on 14/01/2026 and also removes NMS; its speed figures are the vendor's and were not checked [24].

## C.2.3 Recipe history of the lane baselines

The training settings that earlier reports called "the paper recipe" for CLRNet (learning rate 6e-4, batch 24) and UFLD (SGD 0.1, multi-step schedule) are the settings of the official code repositories. The CLRNet paper uses AdamW with learning rate 1e-3 and gives no batch size; the UFLD paper uses Adam with a cosine schedule and learning rate 4e-4. The LaneATT value 75.13 of earlier tables is the CLRNet authors' re-measurement; the LaneATT paper reports 75.09. Source: [src: docs/reports/final/stale_numbers.md#L25-L27].

## C.2.4 Published-numbers detail

- DistFormer [34] reports a car AbsRel of 0.0997 on KITTI.
- Pedestrian studies define "far" as at most 30 px and "near" as at least 80 px box height [DOLLAR]; the KITTI Moderate level used in our range study requires a box height of at least 25 px [KITTIOBJ].
- Euro NCAP car-to-car protocols (CCRs, CCRm, CCRb) [NCAPC2C] were inspiration for the CARLA scenarios only and are not used as a compliant test.
- Open-source systems: commits used are Vehicle-CV-ADAS d292461, Lyne-ADAS 09da6dc and self-driving-ish b9f72be. Not usable: IVBSS production radar systems (no released model or data), Baidu Apollo (no FCW module), and a reference app named "Lilly" (not found).
- flowpilot port check: 6.8 % median relative lead-range error. open-adas weights could not be downloaded, so the rule was tested on synthetic boxes only.
- The 17/11 report cited an IVBSS-like figure of about 3 warnings per hour for a smartphone-app study and about 0.04 per hour for openpilot (comma blog, 2018); neither has a verified bibliographic entry in the repository, so both were removed from Chapter 2.
