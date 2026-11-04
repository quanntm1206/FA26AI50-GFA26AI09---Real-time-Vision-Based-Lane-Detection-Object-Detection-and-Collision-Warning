# Efficient Architectures for Real-Time Lane + Object Detection on Mobile Phones (ADAS), as of Nov 2026

Research note: In this session arxiv.org, docs.ultralytics.com and aihub.qualcomm.com could not be fetched directly (blocked by the network allowlist). Numbers from those sites come from search-result extracts or from mirrors (Hugging Face, GitHub). Where a number is from the researcher's prior knowledge and was NOT re-verified this session, it is labelled "[unverified]" and listed under Gaps. Hardware differs between papers, so FPS figures are not directly comparable unless the same device is named.

## Q1. Fast lane detectors: accuracy vs speed, and how mobile-friendly they are

### Takeaway
Row-anchor / classification-based detectors (UFLD/UFLDv2) are the most phone-friendly lane models: a plain CNN backbone, a small FC/conv head, argmax/softmax-expectation postprocessing, and standard ONNX/TensorRT export. The trade-off is lower CULane F1 (75-76) than anchor-refinement models like CLRNet/CLRerNet (~81 F1 with DLA34, ~18.5 GFLOPs). CLRNet-family models are more accurate but use ROIGather/line-pooling (grid_sample-style bilinear sampling) and NMS-like postprocessing, which makes them harder to port to phone NPUs.

### Cited Findings
- UFLDv2 official F1: CULane ResNet18 75.0 / ResNet34 76.0; TuSimple ResNet18 96.11 / ResNet34 96.24; CurveLanes ResNet18 80.42 / ResNet34 81.34. The README gives no FPS table (a `speed_simple.py` script exists) — [cfzd/Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2)
- UFLDv2 has an official deploy path: `deploy/pt2onnx.py` -> ONNX -> `trtexec` TensorRT engine -> `deploy/trt_infer.py`. A prebuilt ONNX (`ufldv2_culane_res34_320x1600.onnx`) is in PINTO_model_zoo, which means the ops convert cleanly (PINTO also targets TFLite/OpenVINO) — [cfzd/Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2)
- CLRNet DLA34: 94 FPS (PyTorch) / 151 FPS (TensorRT) at 18.5 GFLOPs on a GTX 1080Ti (2022 paper, older) — [CLRNet arXiv 2203.10350](https://arxiv.org/pdf/2203.10350)
- CLRerNet DLA34: CULane F1 81.12±0.04 (released checkpoints 81.11; EMA version 81.55; best boosted 81.43 in the paper). It uses the same GFLOPs (18.4) and FPS as CLRNet because LaneIoU only changes training and confidence; FPS measured on RTX 3090 — [CLRerNet arXiv 2305.08366](https://arxiv.org/pdf/2305.08366); [hirotomusiker/clrernet](https://github.com/hirotomusiker/clrernet)
- 2026 DLA34-class SOTA (GFSR): 81.46 F1, 18.8 GFLOPs, 102 FPS on RTX 4080 SUPER, so accuracy at this compute class has plateaued around 81 F1 — [GFSR arXiv 2605.23327](https://arxiv.org/pdf/2605.23327)
- Surveys describe row-anchor methods as "the preferred solution for addressing real-time constraints", with UFLD/UFLDv2 as the examples. A lightweight row-anchor paper reports up to 280 FPS on CULane (desktop GPU) — search extracts of [Electronics 13(13):2486, 2024](https://doi.org/10.3390/electronics13132486) and [Sensors 23(19):8285, 2023](https://doi.org/10.3390/s23198285)
- 2026 work targets low-power embedded lane detection (efficient feature alignment and covariance optimization). Phone numbers could not be read this session — [arXiv 2601.01696](https://arxiv.org/pdf/2601.01696)
- LaneATT (CVPR 2021, older): an anchor-based detector with attention, presented as real-time — [LaneATT CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Tabelini_Keep_Your_Eyes_on_the_Lane_Real-Time_Attention-Guided_Lane_Detection_CVPR_2021_paper.pdf)
- A MobileNetV3 joint vehicle+lane detector dropped from 49.3 to 28.7 FPS when ASPP+FPN were added, which shows that context modules dominate the cost on light backbones — [PLOS ONE 2022](https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0264551&type=printable)
- A MobileNetV4 + DeepLabV3+ lane segmentation model: about 62.6 FPS, 18.6 (likely M params or GFLOPs), 83.8 metric; device not specified — [CMC/ScienceDirect 2026](https://www.sciencedirect.com/org/science/article/pii/S1546221826001177)
- Curated lists of lane detectors (CondLaneNet, GANet, LaneAF, RESA, PolyLaneNet, etc.) with links — [awesome-lane-detection](https://github.com/charmve/awesome-lane-detection)

### Inferences
- Mobile-friendliness ranking by op set and postprocessing (researcher's judgment from architectures):
  1. **UFLD/UFLDv2 (row/column anchors):** plain conv backbone + FC/1x1 head; postprocessing is per-row argmax/expectation. Best for NNAPI/QNN/CoreML/TFLite. Swapping ResNet18 for MobileNetV3/V4 or a RepVGG-style backbone is straightforward.
  2. **PolyLaneNet:** direct polynomial regression, trivial export, but low accuracy (2020, older).
  3. **LaneATT:** anchor feature pooling (index gather) + NMS; exportable but awkward.
  4. **CondLaneNet / GANet / LaneAF:** dynamic convolution (CondLane), keypoint grouping/affinity-field clustering (LaneAF, GANet) on the CPU. Postprocessing is heavier and data-dependent.
  5. **CLRNet / CLRerNet:** ROIGather/bilinear line sampling (grid_sample) over several refinement stages, plus Line-NMS. They are the most accurate, but grid_sample is often unsupported or falls back to CPU on phone NPUs, and the DLA34 backbone uses deformable-like aggregation.
  6. **RESA:** iterative shifted feature aggregation (many slice/roll ops) and a segmentation output that needs curve fitting. Memory-heavy.
- For a phone ADAS app, the practical choice is a UFLDv2-style row-anchor head on a mobile backbone at a reduced input size (e.g., 288x800 or 320x800). The 5-6 F1 gap to CLRerNet on CULane is mostly in hard scenarios (night, crowd, no-line).

### Gaps
- No verified smartphone (Snapdragon/Dimensity/Apple) latency for any lane detector was found. Qualcomm AI Hub could not be reached to check whether it hosts a lane model.
- [unverified] UFLDv1 ResNet18 reports about 300+ FPS on a GTX 1080Ti at 68.4 CULane F1 (2020, older). The UFLDv2 paper also reports high FPS. Neither figure was re-checked this session.
- [unverified] CLRNet ResNet18 is about 79.6 F1 on CULane. CondLaneNet-S is about 78.1 F1 at about 220 FPS; GANet-S is about 78.8 F1 at about 153 FPS. RESA-R34 is about 74.5 F1. These recalled figures need checking against the original papers (arXiv was blocked).
- No 2025-2026 lane detector designed specifically for phones (NPU-friendly ops) with phone benchmarks was confirmed.

## Q2. Lightweight object detectors for mobile: mAP and latency on phones

### Takeaway
The current nano-class frontier on COCO is about 39-43 AP at 2-7 GFLOPs: YOLO11n 39.5, YOLO12n 40.6, YOLO26n 40.9 (NMS-free), and DEIM-D-FINE-N 43.0. On a phone NPU, INT8 YOLOv8n runs in about 1 ms on Snapdragon 8 Elite (Qualcomm AI Hub), so on flagship phones the detector backbone is rarely the bottleneck. Pre/post-processing, NMS on the CPU, camera I/O and FP32 CPU fallbacks usually are. NMS-free heads (YOLOv10, YOLO26) and DFL removal (YOLO26) matter most for CPU and NPU deployment.

### Cited Findings
- COCO val, 640 input, T4 TensorRT: YOLOv10n 38.5 AP, 1.84 ms, 2.3M params, 6.7 GFLOPs; YOLO11n 39.5 AP, 1.5 ms, 2.6M, 6.5 GFLOPs; YOLO12n 40.6 AP, 1.64 ms, 2.6M, 7.5 GFLOPs — [Ultralytics YOLO11 vs YOLOv10](https://docs.ultralytics.com/compare/yolo11-vs-yolov10); [Ultralytics YOLO12](https://docs.ultralytics.com/models/yolo12); [YOLOv12 paper arXiv 2502.12524](https://arxiv.org/pdf/2502.12524)
- YOLO26n: 40.9 mAP (40.1 end-to-end/NMS-free), about 38.9 ms CPU ONNX, about 1.7 ms T4 TensorRT10. Ultralytics claims "up to 43% faster CPU inference than YOLO11n" and credits DFL removal plus the NMS-free head. Sources disagree on the release date (Ultralytics: Jan 14 2026; one paper: Sep 2025) — [YOLO26 arXiv 2509.25164](https://arxiv.org/html/2509.25164v3); [YOLO26 NMS-free analysis arXiv 2601.12882](https://arxiv.org/pdf/2601.12882); [Ultralytics YOLOv5 vs YOLO26](https://docs.ultralytics.com/compare/yolov5-vs-yolo26)
- On Jetson Orin, YOLO26 is reported at +2.3% mAP and -18% latency on average vs YOLOv8-v13 — search extract of [arXiv 2509.25164](https://arxiv.org/html/2509.25164v3)
- Qualcomm AI Hub, Snapdragon 8 Elite QRD, YOLOv8n INT8 (NPU): TFLite 0.915 ms, QNN 0.881 ms, ONNX 3.857 ms. FP16 (older revision): TFLite 3.692 ms, QNN 2.995 ms, ONNX 3.965 ms. A Galaxy S26 (8 Elite Gen 5) profile estimates 626 µs — [qualcomm/YOLOv8-Detection-Quantized (HF)](https://huggingface.co/qualcomm/YOLOv8-Detection-Quantized); [qualcomm/YOLOv8-Detection README](https://huggingface.co/qualcomm/YOLOv8-Detection/blob/fc4943ef6eb65f53d7f64ba0a925027244c8a1ea/README.md); [AI Hub job](https://aihub.qualcomm.com/jobs/jgorvl6qg)
- Qualcomm also hosts YOLOv11-Detection and Yolo-v6 with per-device profiles (licensing blocks direct download of the Ultralytics models) — [qualcomm/YOLOv11-Detection (HF)](https://huggingface.co/qualcomm/YOLOv11-Detection/commit/53f023aeba79557f07270b766517c187dc3eccba); [AI Hub YOLOv8-Det](https://aihub.qualcomm.com/models/yolov8_det)
- PP-PicoDet-S: 0.99M params, 30.6 mAP at 320 input, 123 FPS (150 FPS with Paddle Lite) on a Snapdragon 865 ARM CPU (4 threads, FP16, 2021, older) — [PP-PicoDet arXiv 2111.00902](https://ar5iv.labs.arxiv.org/html/2111.00902); [PicoDet configs](https://github.com/KyrieHee/PaddleDetection/blob/release/2.3/configs/picodet)
- NanoDet-Plus-m 320: 27.0 mAP, 11.97 ms on a Kirin 980 ARM CPU (ncnn); the 416 version is 30.4 mAP (older, 2021-22) — [NanoDet (mirror)](https://github.com/cmdbug/nanodet)
- DETR-family nano: D-FINE-N 42.8 AP and DEIM-D-FINE-N 43.0 AP, about 4M params, 7 GFLOPs, 2.12 ms (T4 TensorRT FP16 assumed). RT-DETR-R18 is 46.5 AP, 20M, 61 GFLOPs, 4.63 ms. DEIMv2-Pico is 1.5M params at 38.5 AP — [DEIM repo](https://github.com/Intellindust-AI-Lab/DEIM); [DEIM CVPR 2025 supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Huang_DEIM_DETR_with_CVPR_2025_supplemental.pdf); [DEIMv2 arXiv 2509.20787](https://arxiv.org/pdf/2509.20787v3)
- Engine-only vs end-to-end gap on edge (Jetson Orin Nano): YOLOv8n TRT FP16 about 225 FPS / INT8 about 286 FPS GPU-only, but YOLO11s end-to-end (capture + NMS + decode) is only 28-35 FPS, and YOLO11n PyTorch→TRT FP16 goes from 20 to 37 FPS in a serial pipeline — [Hokwang Choi benchmarks](https://hokwangchoi.com/blog/vision-benchmarks/); [Yantrix guide](https://www.yantrixtechnologies.com/blogs/deploying-yolov11-to-jetson-orin-nano); [Turing Pi](https://turingpi.com/yolo-jetson-orin-nano-tensorrt-benchmarks/)
- Precision effect example (YOLOX-S, Orin Nano trtexec): FP32 49.0, FP16 97.8, INT8 126.3 FPS — [Idein aicast_jetson_benchmark](https://github.com/Idein/aicast_jetson_benchmark)

### Inferences
- For a phone: YOLO26n or YOLO11n/YOLOv8n at INT8 on the NPU (QNN/TFLite delegate, CoreML ANE on iPhone) is the best-supported path. YOLO12's area-attention adds attention ops that may be less NPU-friendly, for only +1 AP over YOLO11n.
- DETR-nano models (DEIM-N, D-FINE-N) give the highest AP per FLOP and are NMS-free, but deformable attention (grid_sample) is a mobile NPU export risk similar to CLRNet.
- The 4-40x gap between engine latency and end-to-end FPS means app-level optimization (zero-copy camera buffers, GPU/NPU preprocessing, NMS-free heads, async pipelining) likely yields more FPS than switching between nano models.
- For ADAS, BDD100K classes (car, person, rider, traffic light/sign) and small distant objects favor 640 input or tiled/cropped ROI inputs over 320.

### Gaps
- Could not find independent phone benchmarks for YOLO11n/YOLO26n on Dimensity, Exynos or Apple A/M chips. MobileNetV4-based detector numbers and EfficientDet-Lite numbers were not retrieved this session ([unverified] EfficientDet-Lite0 is about 25-27 COCO AP, 2020-21, older).
- No YOLOv13 numbers were verified. Whether "YOLOv13" is an official release is unclear.
- No BDD100K mAP for nano YOLOs was retrieved.

## Q3. Multi-task single-network panoptic driving perception (YOLOP family, HybridNets, A-YOLOM, TwinLiteNet+)

### Takeaway
Shared-backbone multi-task models (detection + drivable area + lane segmentation) are well established on BDD100K. YOLOPv2 (83.4 mAP50, 87.3% lane accuracy, 91 FPS on V100) and A-YOLOM (81.1 mAP50, 91.0 drivable mIoU, 28.8 lane IoU) give near-single-task accuracy. TwinLiteNet+ shows that segmentation-only heads can be tiny (34K-1.94M params). Sharing the backbone saves roughly the backbone cost of one model (often 50-70% of FLOPs). In practice this is a ~1.4-1.8x total speedup rather than 2x, because neck and heads are not shared. Lane output here is a segmentation mask (IoU metric), not CULane-style instance lanes, so a row-anchor lane head on a shared backbone is a distinct design.

### Cited Findings
- YOLOPv2 (BDD100K, V100, 640 input): 38.9M params, 91 FPS; YOLOP 7.9M, 49 FPS; HybridNets 12.8M, 28 FPS. Detection mAP50/recall: YOLOPv2 83.4/91.1; HybridNets 77.3/92.8; YOLOP 76.5/89.2; YOLOv5s 77.2/86.8. Drivable mIoU: YOLOPv2 93.2, YOLOP 91.5, HybridNets 90.5. Lane accuracy/IoU: YOLOPv2 87.3/27.2, HybridNets 85.4/31.6, YOLOP 70.5/26.2 — [CAIC-AD/YOLOPv2](https://github.com/CAIC-AD/YOLOPv2)
- A-YOLOM (YOLOv8-based, single shared model, adaptive concatenation of neck/backbone features, segmentation heads built only from conv layers to cut params and time): 81.1 mAP50 detection, 91.0 drivable mIoU (s; n = 90.5), 28.8 lane IoU. The authors state >30 FPS is required for driving. A README mirror lists batch-1 FPS: YOLOP 26.0, HybridNets 11.7, YOLOv8n (detection only) 102. No A-YOLOM FPS row was confirmed — [A-YOLOM arXiv 2310.01641](https://arxiv.org/pdf/2310.01641); [HF papers](https://huggingface.co/papers/2310.01641); [CSDN README mirror (unverified)](https://download.csdn.net/download/qq_27375383/88808515)
- TwinLiteNet+ (2024): four sizes from Nano (34K params) to Large (1.94M). Large reaches 92.9 drivable mIoU and 34.2 lane IoU with 11x fewer FLOPs than prior SOTA. Deployed on Jetson TX2 and Xavier (per-variant FPS not retrieved). Segmentation only, no detection head — [TwinLiteNet+ arXiv 2403.16958](https://arxiv.org/html/2403.16958v5)
- TwinLiteNet (2023): 0.43M params, about 60 FPS on Jetson Xavier NX, 91.3 drivable mIoU, 31.08 lane IoU — [TwinLiteNet arXiv 2307.10705](https://arxiv.org/abs/2307.10705v4)
- Simultaneous vehicle + lane detection with a MobileNetV3 shared backbone is feasible (28.7-49.3 FPS, device-dependent) — [PLOS ONE 2022](https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0264551&type=printable)

### Inferences
- Does a shared backbone halve compute? Not exactly. For a YOLO-n detector plus a UFLDv2-ResNet18 lane model, the backbones dominate. Replacing two backbones with one (and attaching a row-anchor lane head to the P3/P4/P5 features) should save about 40-50% of total FLOPs, and also remove one camera-frame preprocess and one NPU graph launch. Costs: (a) task interference / negative transfer, which A-YOLOM and YOLOPv2 mostly manage on BDD100K; (b) a common input resolution and aspect ratio (lanes prefer a wide crop like 320x800; detection prefers 640 square, letterboxed); (c) training data must cover both tasks (BDD100K has both; CULane has no boxes), so alternating-batch or pseudo-label training is needed.
- YOLOPv2's higher FPS despite 5x more params than YOLOP shows that param count is a poor speed proxy. Plain conv/E-ELAN blocks and fewer branches beat small-but-fragmented graphs on GPUs/NPUs.
- Lane IoU on BDD100K (26-34%) is a pixel-mask metric with thin labels and is not comparable to CULane F1. For ADAS lane departure / lane keeping, an instance/parametric lane output (row-anchor) is more directly usable than a mask, which needs clustering and fitting on the CPU.
- Q-YOLOP (quantized YOLOP) and YOLOPX exist in the literature but their numbers were not retrieved this session.

### Gaps
- No verified phone latency for YOLOP, YOLOPv2, HybridNets, A-YOLOM or TwinLiteNet+. No Orin Nano TensorRT numbers for these were found.
- YOLOPX and Q-YOLOP accuracy and FPS were not retrieved (arXiv blocked).
- Per-variant TwinLiteNet+ Jetson FPS not retrieved.

## Q4. Knowledge distillation, structured pruning and NAS for YOLO on edge

### Takeaway
Published YOLOv8 pruning + distillation results usually show about 1-2 mAP points lost (or none after distillation recovery) for 30-60% param/FLOP reductions. Almost all of them are on narrow domain datasets, not BDD100K, and few report measured phone latency. Distillation from a larger teacher (s/l -> n) is the lowest-risk accuracy gain because inference cost is unchanged. Structured (channel) pruning gives real speedups only if channel counts stay NPU-aligned (multiples of 8/16/32).

### Cited Findings
- BDD100K vulnerable-road-user detection: YOLOv8-L teacher (43.7M) distilled into YOLOv8-S (11.2M), about 3.9x compression; a distillation-only study (mAP numbers not in the extract) — [arXiv 2604.26857](https://arxiv.org/pdf/2604.26857)
- Vehicle and license-plate YOLOv8 with structured pruning + hybrid distillation on a Jetson Orin Nano: mAP50-95 drop about 0.022 — [ResearchGate 2026](https://www.researchgate.net/publication/414975997_YOLOv8_Model_Compression_Using_Pruning_Sparsity_and_Knowledge_Distillation_for_Real-Time_Vehicle_and_License_Plate_Detection_on_Edge_Devices)
- Industrial defect: 20% pruning -> 69.8 mAP50 vs 70.3 teacher — [KDSP-DEA-YOLO](https://www.researchgate.net/publication/414955467_KDSP-DEA-YOLO_Knowledge-Distillation-Guided_Structured_Pruning_for_Lightweight_Industrial_Surface_Defect_Detection)
- Common recipe: DepGraph-based structured pruning followed by channel-wise feature distillation (CWD) to recover accuracy — [Rice disease, PMC12787720](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12787720/); [PKD-YOLOv8, PMC12390486](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12390486/); [Piglet behavior on Jetson Orin NX, PMC12153615](https://pmc.ncbi.nlm.nih.gov/articles/PMC12153615/)
- NAS for mobile detection: PP-PicoDet used NAS-searched backbones (ESNet) for mobile ARM latency — [PP-PicoDet](https://ar5iv.labs.arxiv.org/html/2111.00902)
- Quantization effect (often bigger than pruning): INT8 vs FP16 on Snapdragon 8 Elite NPU for YOLOv8n is 0.88 vs 3.0 ms with QNN, about 3.4x — [qualcomm/YOLOv8-Detection-Quantized](https://huggingface.co/qualcomm/YOLOv8-Detection-Quantized); [README FP16](https://huggingface.co/qualcomm/YOLOv8-Detection/blob/fc4943ef6eb65f53d7f64ba0a925027244c8a1ea/README.md)

### Inferences
- Priority order for FPS per engineering effort on a phone: (1) INT8 PTQ/QAT on the NPU (about 3x); (2) remove the CPU-side NMS/DFL decode by using NMS-free heads (YOLO26/YOLOv10); (3) lower or crop the input resolution (latency scales roughly with pixels); (4) a shared backbone for lane + detection (~1.5x); (5) distillation s->n to recover accuracy lost by (1)-(4); (6) structured pruning (1.2-1.5x extra, retrain needed).
- Distillation for multi-task: use separate teachers (YOLO-s for detection, CLRerNet or UFLDv2-R34 for lanes) and distill into a shared n-backbone student. Feature-level (CWD) plus logit distillation is the usual YOLO recipe.

### Gaps
- No source combined BDD100K + YOLOv8/11 pruning + distillation + measured phone latency.
- No quantified NAS results (e.g., YOLO-NAS, MobileNetV4 detectors) on phones were retrieved this session.

## Q5. Temporal approaches: lower detection rate + tracking, lane propagation

### Takeaway
Video lane detectors (RVLD, LaneTCA) use the previous frame's state to improve stability. Their main purpose is accuracy and temporal consistency, not speed. FPS gains in the literature come from keyframe feature reuse (video segmentation, about 2.5x) and from running the heavy detector at low rate with a light tracker in between. No source gave measured FPS for a keyframe-scheduled lane detector.

### Cited Findings
- RVLD (ICCV 2023): recursive single-frame memory; estimates a motion field, warps the previous output to the current frame, and refines current features. It only keeps one past frame (cheaper than multi-frame aggregation) — [RVLD arXiv 2308.11106](https://arxiv.org/pdf/2308.11106)
- LaneTCA (2024): long-term and short-term temporal attention modules; the short-term module propagates lane information from the previous frame — [LaneTCA arXiv 2408.13852](https://arxiv.org/abs/2408.13852v1)
- Clockwork/feature-reuse video segmentation: 20.1 FPS vs 8.0 FPS for an optical-flow baseline on CamVid; over 2x the average speed at matched accuracy (2018, older) — [arXiv 1803.07742](https://arxiv.org/pdf/1803.07742v4)
- Keyframe video detection (LWDN) reuses features on non-keyframes, 20 FPS on Titan X (older) — [LWDN review](https://liner.com/review/video-object-detection-with-locallyweighted-deformable-neighbors)

### Inferences
- A practical phone schedule: run the full detector every N frames (N = 2-3) and a cheap tracker (ByteTrack/OC-SORT-style Kalman + IoU association, sub-millisecond on CPU) on the frames in between. Effective perceived FPS rises about Nx for the detector part. Run lanes every frame or every second frame with a Kalman/polynomial smoother on row-anchor outputs (lanes change slowly at highway speed). Reset to full-rate on ego-motion spikes, low tracker confidence or a near-range object (TTC-critical).
- A safety caveat: skipping detection frames raises worst-case latency for suddenly appearing objects (e.g., a pedestrian stepping out). ADAS FCW logic should bound N by speed.

### Gaps
- No measured end-to-end FPS for "detect-every-N + track" on phones for ADAS was found.
- No lane-specific keyframe/propagation speed results were found.
