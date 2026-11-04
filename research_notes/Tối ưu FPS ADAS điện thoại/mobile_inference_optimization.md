# Maximizing Real-Time FPS of CNN Vision Models (YOLO + Lane Detection) on Android/iOS Phones (2024–2026)

> Research method note: huggingface.co, docs.ultralytics.com and arxiv.org did not resolve from this session (outside the allowed network domains), so I could not fetch those pages in full. The figures attributed to them come from search-engine extracts of those pages (Qualcomm AI Hub model cards on Hugging Face, Ultralytics docs). Each one is cited, but the report writer should treat them as "per search extract". Numbers marked (vendor) are self-reported by the vendor.

## 1. Runtimes and delegates on phones: which gives the best YOLO latency on mid-range vs flagship SoCs?

### Takeaway
On Snapdragon flagships, vendor NPU paths are the fastest by a wide margin. These are QNN, or the LiteRT/TFLite QNN delegate, compiled through Qualcomm AI Hub. YOLOv8/YOLO11 detection runs in about 2–4 ms FP16 and about 0.7–1.9 ms INT8 (w8a8) on Snapdragon 8 Gen 1 through 8 Elite NPUs, with the ONNX-Runtime path usually slower. NNAPI is deprecated as of Android 15. Google's replacement is LiteRT, with its CompiledModel API and vendor NPU plugins for Qualcomm and MediaTek. Published mid-range numbers are scarce and inconsistent, at about 77–155 ms for YOLOv8n on a Dimensity 7020. That is one to two orders of magnitude slower than flagship NPU numbers, so the target device must be benchmarked.

### Cited Findings
**Qualcomm AI Hub (NPU, inference only, no pre/post-processing)**
- YOLOv8-Detection, float/FP16, Snapdragon 8 Elite QRD: ~3.0 ms with TFLite and QNN exports; ~3.4–4.0 ms with the ONNX export. The ONNX number changed between card revisions (3.352 → 4.015 ms). — [HF qualcomm/YOLOv8-Detection commit](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/5d8b1ec17852379ed13b0939a840d2b77587aade); [HF model card](https://huggingface.co/qualcomm/YOLOv8-Detection)
- YOLOv8-Detection on Galaxy S25 (Snapdragon 8 Elite for Galaxy), float: TFLite ~2.4 ms, QNN_DLC ~2.0 ms, ONNX ~3.6 ms. — [HF commit 0bd24c3](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/0bd24c3bdfeae5ba4888a7948c52d832db4985eb)
- YOLOv8-Detection on Galaxy S25: w8a8 runs at ~0.7 ms (QNN_DLC) and ~0.8 ms (TFLite). w8a16 runs at ~1.5 ms (QNN_DLC), but **~31 ms via ONNX**, so the export path and runtime matter a great deal. — [HF commit 0bd24c3](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/0bd24c3bdfeae5ba4888a7948c52d832db4985eb)
- YOLOv8-Detection-Quantized (INT8), Snapdragon 8 Elite QRD: ~1.2 ms TFLite, ~1.3 ms QNN. — [HF YOLOv8-Detection-Quantized](https://huggingface.co/qualcomm/YOLOv8-Detection-Quantized)
- An AI Hub profile job of yolov8_det on Galaxy S25 reports an estimated 662 µs on the NPU (precision and format not stated). — [AI Hub job](https://aihub.qualcomm.com/jobs/jgklxk1y5)
- YOLOv8 detection on Galaxy S23 Ultra (Snapdragon 8 Gen 2): 9.251 ms with TFLite and 7.043 ms with the QNN model library, both on the NPU. A different listing gives 7.429 ms TFLite on 8 Gen 2. — [HF README revision](https://huggingface.co/qualcomm/YOLOv8-Detection/blob/5c6231bb3f980c0f40e13f69c83905972d1c9453/README.md?code=true); [HF model card](https://huggingface.co/qualcomm/YOLOv8-Detection)
- YOLO11-Detection, TFLite FP16 on the NPU: Galaxy S23 (8 Gen 2) 5.465 ms; Galaxy S24 (8 Gen 3) 3.876–3.961 ms; Snapdragon 8 Elite QRD 3.848 ms. A w8a8 build runs at ~1.1 ms on 8 Gen 3. — [HF qualcomm/YOLOv11-Detection](https://huggingface.co/qualcomm/YOLOv11-Detection); [README](https://huggingface.co/qualcomm/YOLOv11-Detection/blob/main/README.md)
- YOLO11-Detection on Snapdragon 8 Gen 1, TFLite float on the NPU: ~7.3 ms (7.362 / 7.336 ms in two revisions); w8a8 1.91 ms. On Snapdragon 7 Gen 4, QNN_DLC w8a16 runs at 4.574 ms on the NPU. I found no 7 Gen 3 entry. — [HF YOLOv11-Detection README rev](https://huggingface.co/qualcomm/YOLOv11-Detection/blob/b82bb00b0df4cf60ab540dee8c1d68e190273b93/README.md)
- Automotive-class GPU numbers for comparison: w8a8 YOLOv8 det on SA7255P runs at 57.2 ms on the GPU, and another AI Hub GPU job reports 64.5 ms. GPU paths on Qualcomm are far slower than the HTP NPU. — [AI Hub job](https://aihub.qualcomm.com/jobs/jpevk3q75); [AI Hub job](https://aihub.qualcomm.com/jobs/jgdvdm6rg)

**LiteRT (formerly TFLite) and the NNAPI deprecation**
- NNAPI was introduced in Android 8.1 and **deprecated in Android 15**. Google's migration guide points to TFLite/LiteRT in Google Play Services, with the GPU delegate for acceleration. It cites the fast pace of on-device ML as the reason. — [Android NNAPI Migration Guide](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide)
- Qualcomm devices have a separate QNN TFLite delegate. A user reports that Pixel phones have no equivalent "TPU delegate" now that NNAPI is deprecated. — [LiteRT GitHub issue #969](https://github.com/google-ai-edge/LiteRT/issues/969)
- Google calls the LiteRT NPU integrations with MediaTek and Qualcomm "production-ready" (vendor). It claims up to 100x faster than CPU and 10x faster than GPU on devices including the Dimensity 9500 and Snapdragon 8 Elite Gen 5, for select workloads. — [Google Developers Blog: LiteRT universal framework](https://developers.googleblog.com/en/litert-the-universal-framework-for-on-device-ai/)
- The LiteRT GPU path averages **1.4x faster than the legacy TFLite GPU delegate** (vendor). GPU is supported on Android, iOS, macOS, Windows, Linux and Web. — [Google Developers Blog: LiteRT universal framework](https://developers.googleblog.com/en/litert-the-universal-framework-for-on-device-ai/); [LiteRT: Maximum performance, simplified](https://developers.googleblog.com/en/litert-maximum-performance-simplified/)
- With the CompiledModel API you pick an accelerator such as the NPU, and LiteRT falls back to GPU or CPU. MediaTek NeuroPilot supports both AOT and on-device compilation. Qualcomm runtime libraries are device-specific (Hexagon v69–v81 packages) and ship via Play Feature Delivery. — [LiteRT NPU docs](https://ai.google.dev/edge/litert/next/npu?hl=zh-CN)

**ONNX Runtime Mobile**
- The QNN EP targets Snapdragon on Android and Windows and was built and tested against QNN 2.22.x. It exposes HTP options such as performance mode and VTCM size. The shared-memory allocator needs `libcdsprpc` on the device. — [ORT QNN Execution Provider docs](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider)
- The ONNX export of YOLOv8 w8a16 on S25 took ~31 ms, versus ~1.5 ms for QNN_DLC. In AI Hub numbers the ORT path is consistently the slowest of the three. — [HF commit 0bd24c3](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/0bd24c3bdfeae5ba4888a7948c52d832db4985eb)
- NNAPI can silently run on CPU when no accelerator is available. You need to verify which backend actually ran. — [react-native-sherpa-onnx EP guide (community)](https://www.mintlify.com/xdcobra/react-native-sherpa-onnx/guides/execution-providers)

**NCNN, MNN and cross-framework benchmarks**
- The ncnn project ships an Android benchmark app (prebuilt APK) for measuring device-specific latency. — [nihui/ncnn-android-benchmark](https://github.com/nihui/ncnn-android-benchmark)
- A community YOLOv8 ncnn Android port notes that "most small models run slower on GPU than on CPU, this is common". Vulkan is not automatically a win for nano models. — [ncnn-android-yolov8 sample repos, e.g. eecn/ncnn-android-yolov8-pose](https://github.com/eecn/ncnn-android-yolov8-pose)
- The most comprehensive multi-framework study (TFLite, PyTorch Mobile, ncnn, MNN, Mace, SNPE; 10 devices; 15 models; CPU/GPU/DSP; FP32/INT8) dates from **2022, so older info**. — [arXiv 2202.06512](https://arxiv.org/pdf/2202.06512v1); [WWW'22 slides](https://xumengwei.github.io/files/WWW22-MobileDLLibs-slides.pdf)
- The MNN paper (MLSys 2020, **old, vendor**) claims MNN is consistently faster than TF-Lite on Pixel phones, single- and multi-threaded. — [MNN paper arXiv 2002.12418](https://arxiv.org/pdf/2002.12418)
- The EdgeSys 2024 mobile latency benchmark covers 102 CNNs, 69 ViTs and 1000 synthetic CNNs in 174 environments, but only TFLite and PyTorch Mobile. — [USC EdgeSys 2024](https://qed.usc.edu/paolieri/papers/2024_edgesys_mobile_inference_benchmark.html)

**Mid-range data points (weak)**
- On a Dimensity 7020 (Moto G Power 5G 2024), one source gives YOLOv8n at 155 ms via TFLite + NNAPI (`mtk-gpu_shim`), about 6.5 FPS, and 273 ms on XNNPACK CPU INT8. — [nx_tflite_mob delegates doc](https://hexdocs.pm/nx_tflite_mob/delegates.html); contradicted by the same project's [YOLO walkthrough](https://hexdocs.pm/nx_tflite_mob/yolo_walkthrough.html), which says XNNPACK matched the GPU delegate at 77 ms. Neither page explains the discrepancy.

**iOS (CoreML)**
- Ultralytics reports YOLO26n with official INT8 CoreML models on iPhone 17 Pro (A19, iOS 26.5.2) at **3.8 ms** end-to-end single-image inference. Live-camera per-frame figures differ between translated doc pages: 11.3 ms, ~16 ms and ~16.5 ms. I could not determine which is current. — [Ultralytics CoreML docs (it)](https://docs.ultralytics.com/it/integrations/coreml); [(ar)](https://docs.ultralytics.com/ar/integrations/coreml); [(ja)](https://docs.ultralytics.com/ja/integrations/coreml)
- CoreML `quantize` in the Ultralytics export is **weight-only**: 16 (FP16), 8 (INT8 weights), "w8a16", or FP32. YOLO11 and older can embed a CoreML NMS pipeline with `nms=True`. YOLO26 is end-to-end and has no NMS. — [Ultralytics CoreML docs (de)](https://docs.ultralytics.com/de/integrations/coreml)

### Inferences
- Flagship Snapdragon: the most promising route is to compile the model with Qualcomm AI Hub to a QNN context binary, or to a TFLite model run with the QNN delegate or LiteRT NPU, at w8a8. On the NPU the model costs about 1 ms, so the frame budget is dominated by camera, preprocessing and postprocessing.
- MediaTek: the analogous route is LiteRT NPU through NeuroPilot. Samsung Exynos ENN appears nowhere in the search results.
- Mid-range and unknown devices: use the LiteRT GPU path as the portable baseline, with an XNNPACK CPU fallback. NCNN Vulkan and MNN are still viable cross-vendor GPU options, but I found no fresh head-to-head numbers.
- On iOS, CoreML with ANE (FP16 or INT8 weights) is the default choice. The weight-only quantization means activations remain FP16, so INT8 helps model size and memory bandwidth more than compute.

### Gaps
- I found no 2024–2026 published head-to-head of NCNN Vulkan vs MNN vs LiteRT GPU vs QNN for YOLOv8n/YOLO11n on the same phone.
- I found no published numbers for Samsung ENN, nor any MediaTek NeuroPilot YOLO latencies.
- I found no Ultralytics official phone benchmark table. Ultralytics' YOLO11 docs report only CPU ONNX and T4 TensorRT figures, per the search extract.
- AI Hub numbers usually use a 640×640 input. I could not verify the exact input size or variant (n/s) for each row because huggingface.co was blocked.

## 2. INT8 PTQ vs FP16 vs QAT: speedups, accuracy drops and pitfalls

### Takeaway
On the Qualcomm NPU, w8a8 is about 3–4x faster than FP16 for YOLOv8/YOLO11 (for example ~2.4 → 0.7–0.8 ms on S25, and ~7.3 → 1.9 ms on 8 Gen 1). Naive full-INT8 PTQ of YOLOv8n costs about 3–4.5 mAP50-95 points. Most of the loss comes from the box-regression/DFL head, whose pixel-coordinate outputs share a tensor with [0,1] class scores. Keeping that head in higher precision (FP32, or w8a16 / int16x8 activations) or using per-channel quantization recovers most of it. YOLO26 removes DFL and NMS, reportedly specifically to make quantization and export cleaner.

### Cited Findings
- Speedup on S25: w8a8 ~0.7–0.8 ms vs FP16 ~2.0–2.4 ms. Speedup on 8 Gen 1 (YOLO11): w8a8 1.91 ms vs float 7.3 ms. — [HF YOLOv8 commit](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/0bd24c3bdfeae5ba4888a7948c52d832db4985eb); [HF YOLOv11 README rev](https://huggingface.co/qualcomm/YOLOv11-Detection/blob/b82bb00b0df4cf60ab540dee8c1d68e190273b93/README.md)
- w8a16 sits between the two (~1.5 ms QNN_DLC on S25) but can be catastrophically slow on ORT (~31 ms). — [HF YOLOv8 commit](https://huggingface.co/qualcomm/YOLOv8-Detection/commit/0bd24c3bdfeae5ba4888a7948c52d832db4985eb)
- Cloudflight measured YOLOv8n with TFLite INT8 (on Edge TPU / NXP):
  - FP32 PyTorch 37.3 vs naive INT8 32.9 mAP50-95. A bug in an earlier run had given 28.7.
  - Per-channel quantization: 33.9.
  - INT8 with the head kept in FP32 ("detached head #3"): 35.2; adding per-channel gives 36.3.
  - Cause: "pixel coordinates and the class score values are not in the same range, therefore quantization collapses". Detaching the head in TFLite takes "dirty hacks".
  — [Cloudflight: Quantized YOLO for Edge Solutions](https://engineering.cloudflight.io/quantized-yolo-for-edge-solutions)
- Replacing SiLU with ReLU6 reduced the PTQ loss but lowered FP32 accuracy (FP32 37.4 → 34.0; INT8 33.9 → 31.4). SiLU also crashed the Coral Edge TPU. — [Cloudflight](https://engineering.cloudflight.io/quantized-yolo-for-edge-solutions)
- EdgeFirst's YOLOv8n card: ONNX FP32 mAP50-95 35.8 vs TFLite INT8 32.5. It states that full-integer quantization typically degrades mAP by 6–12% relative. — [EdgeFirst yolov8-det README](https://huggingface.co/EdgeFirst/yolov8-det/blob/main/README.md)
- The SatQuant tool recommends int16x8 mode (INT16 activations, INT8 weights) for YOLO to fix "0 mAP" collapse cases (community). — [SatQuant GitHub](https://github.com/gulis-dev/SatQuant)
- A 2025 overview claims YOLO26 keeps near-FP32 mAP after INT8 "by eliminating DFL and adopting an NMS-free decoder". This is a secondary source and unverified. — [arXiv 2510.09653](https://arxiv.org/pdf/2510.09653)
- YOLO26's CoreML output is `[1,300,6]` and needs only confidence thresholding. The same source reports a coremltools 9.0 + numpy 2.x crash; use coremltools 8.1 with numpy<2 (community). — [DEV: YOLO26 on iPhone](https://dev.to/john-rocky/real-time-object-detection-on-iphone-with-yolo26-2dgk)
- Lane detection: a 2024 PTQ study of lane detectors introduces a "Lane Distortion Score" and identifies which head types are more quantization-sensitive. I could not fetch the details. — [arXiv 2405.06264](https://arxiv.org/pdf/2405.06264v1.pdf)
- The QNN EP generally needs quantized models for the HTP. Verify per-op delegation logs. — [ORT QNN EP docs](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider)

### Inferences
- Practical recipe:
  1. Use a w8a8 backbone and neck.
  2. Keep the box/DFL decode and the final concat in FP16 or 16-bit activations (w8a16, or a mixed-precision head). Alternatively, quantize the class branch and the box branch as separate outputs.
  3. Calibrate per channel with 200–1000 representative road frames.
  4. Use QAT only if PTQ with the higher-precision head still loses more than about 1–2 mAP.
- Pitfalls to check in delegate logs:
  - Ops that fall back to CPU and split the graph into several delegate partitions. Each partition boundary costs a copy and a sync.
  - Dynamic shapes. Export with a fixed shape (static `imgsz`).
  - In-graph NMS. It is often unsupported on NPU or GPU and forces a CPU partition, so prefer NMS-free YOLO26 or YOLOv10-style heads, or run NMS on the CPU outside the graph.
  - SiLU/Hardswish support. These activations are generally supported on modern NPUs, but Edge TPU crashed on SiLU.

### Gaps
- I found no QAT-vs-PTQ mAP comparison for YOLO11/YOLO26 on phone NPUs.
- I found no measured INT8 accuracy or latency for UFLD/CLRNet on phones.
- I have no verified per-op fallback lists for the LiteRT GPU delegate on YOLO11 ops (e.g. attention in C2PSA).

## 3. Input resolution tradeoffs and ROI cropping

### Takeaway
I found no phone-specific published sweeps of 640 vs 480/416/320 for YOLO in 2024–2026. The CameraX and VisionCamera docs recommend downscaling frames before inference, and the AI Hub numbers are for fixed square inputs.

### Cited Findings
- The VisionCamera guidance recommends scaling down the incoming frame before processing to keep frame processors fast. — [VisionCamera Frame Processors](https://visioncamera4.margelo.com/docs/guides/frame-processors)
- The CLRNet reference speed (206 FPS, 1080Ti + TensorRT) is a desktop number. Lighter lane models (ENet/ERFNet) have only 1–10% of the parameters of SOTA methods and suit mobile better. — [CLRNet arXiv 2203.10350](https://arxiv.org/pdf/2203.10350); [arXiv 2601.01696](https://arxiv.org/pdf/2601.01696)
- CLRKDNet distills CLRNet's FPN and cuts inference time by up to 60% at comparable accuracy. — per search extract of [arXiv 2405.12503](https://arxiv.org/abs/2405.12503v1)

### Inferences
- These are uncited first principles. Conv cost scales with pixel count, so 320² is about 4x cheaper than 640², and 480² is about 1.78x cheaper.
- For dashcam ADAS footage, a rectangular input such as 640×384 or 640×352 (letterbox-free, matching a 16:9 crop) avoids wasting compute on padding.
- Cropping out the sky and hood (an ROI of the lower ~60% of the frame) concentrates resolution where vehicles and lanes are.
- NPUs need static shapes, so fix the rectangle at export time.
- Validate small-object (far vehicle) recall at lower resolutions.

### Gaps
- I found no measured mAP/latency sweep across input sizes on a phone NPU.

## 4. App-level engineering: camera pipeline, zero-copy, pipelining, multi-model, tracking, thermals

### Takeaway
End-to-end FPS is usually bound by the pipeline, not the NPU. The main levers are:
- **Backpressure:** CameraX `STRATEGY_KEEP_ONLY_LATEST`.
- **Fewer conversions and copies:** avoid CPU YUV→RGB Bitmap copies. Feed GPU/NPU buffers through AHardwareBuffer/GL zero-copy in the LiteRT CompiledModel API.
- **Concurrency:** run capture, preprocessing, inference and postprocessing as concurrent stages.
- **Thermal management:** use ADPF thermal headroom to step model or resolution down before the OS throttles.

### Cited Findings
- `STRATEGY_KEEP_ONLY_LATEST` (the default) analyzes one frame at a time and drops newer frames that arrive meanwhile. It ignores `setImageQueueDepth`. Failing to `close()` images stalls the stream. — [CameraX Image analysis guide](https://developer.android.com/media/camera/camerax/analyze?hl=zh-TW); [ImageAnalysis reference](https://developer.android.com/reference/kotlin/androidx/camera/core/ImageAnalysis)
- With `OUTPUT_IMAGE_FORMAT_RGBA_8888`, CameraX converts YUV→RGBA internally and writes the pixels into plane 0. The docs give no timing. — [CameraX analyze guide (ko)](https://developer.android.com/training/camerax/analyze?hl=ko-kr)
- LiteRT CompiledModel C++ zero-copy interop:
  - `TensorBuffer::CreateFromAhwb(env, type, ahwb, offset)` wraps an AHardwareBuffer.
  - `GetGlBuffer()` gives zero-copy OpenGL access, and GL→CL is zero-copy on devices with interop.
  - A custom EGL display/context can be passed to the Environment so it shares the camera/render GL context.
  - `CreateFromHostMemory` is the zero-copy path for CPU memory.
  — [LiteRT CompiledModel C++ API](https://ai.google.dev/edge/litert/next/cpp)
- ADPF thermal headroom: Netmarble used ADPF to adapt resolution and frame rate, cutting average thermal headroom from 1.04 to 0.92 (−11%). Without it, FPS fluctuated between 40 and 56 under throttling. — [Android: Netmarble ADPF story](https://developer.android.com/stories/games/netmarble-got-adpf)
- The Unreal ADPF plugin prefers thermal headroom over thermal status as the control signal, because headroom is more precise. Quality drops as headroom approaches 1.0. — [Unreal ADPF docs](https://developer.android.com/games/engines/unreal/unreal-adpf)
- Blog claims (unverified, treat with caution):
  - A 5 s on / 2 s idle duty cycle delayed throttling onset from 80 s to over 6 min.
  - `ML_INFERENCE_*` power hints exist. I could not confirm them in the public API.
  — [omr.it.com thermal blog](https://omr.it.com/blog/thermal-throttling-on-device-ai-mitigation-strategies/); [xckevin blog](https://xckevin.github.io/en/blog/android-on-device-ai-power-thermal-management/)
- LiteRT's Qualcomm NPU libs ship per Hexagon version via Play Feature Delivery, which affects app packaging. — [LiteRT NPU docs](https://ai.google.dev/edge/litert/next/npu?hl=zh-CN)

### Inferences
These are engineering recommendations, not cited measurements.
- **Camera format and preprocessing:**
  - Request YUV_420_888 and do resize, crop, YUV→RGB and normalization in one GPU shader (GL/Vulkan compute) written straight into the model's input AHWB.
  - Alternatively, use libyuv NEON on the CPU. RenderScript is deprecated (since Android 12), so don't build on it.
  - Avoid creating a `Bitmap` per frame. Reuse preallocated buffers.
- **Pipelining:** run a 3-stage pipeline (preprocess N+1 ‖ infer N ‖ postprocess/draw N−1) with bounded queues of size 1–2. This raises throughput towards 1/max(stage) at the cost of about one frame of latency.
- **Running lane and object models together:**
  - Option A: put them on different accelerators (YOLO on the NPU, lane on the GPU, or the reverse), with separate threads and buffers.
  - Option B: alternate frames, with detection on even frames and lanes on odd.
  - Lanes change slowly. Run the lane model at 10–15 Hz with temporal smoothing (an EMA or Kalman filter on polynomial coefficients) and display at camera rate.
- **Tracking between detections:** run detection every k frames and propagate boxes with ByteTrack or a SORT Kalman filter between them. Displayed FPS then follows the tracker, not the detector.
- **Thermals:** poll `PowerManager.getThermalHeadroom()` every 1–2 s. When it nears 1.0, drop the input size (640→480), raise the detection stride, or switch to an INT8 model. Android's sustained performance mode (`Window.setSustainedPerformanceMode`) is device-dependent.

### Gaps
- I found no published measurements for YUV→RGB conversion cost (CameraX RGBA vs libyuv vs GPU shader) on phones.
- I found no published end-to-end FPS for concurrent NPU+GPU two-model pipelines, nor any accuracy studies of ByteTrack with frame skipping on phones.
- I found no sourced data on `setSustainedPerformanceMode` support across devices.

## 5. Flutter / React Native overhead

### Takeaway
Cross-platform frameworks add little overhead if frames never cross the JS or Dart boundary as serialized bytes. React Native VisionCamera's JSI frame processors claim about 1 ms over native. Flutter platform-channel streaming of full frames reportedly costs 15–30 ms per frame, so inference and camera handling should stay native or go through FFI.

### Cited Findings
- VisionCamera frame processors are bridged with JSI and expose GPU buffers directly, because "such amounts of data cannot be copied or serialized fast enough". The docs claim about 1 ms extra versus fully native (vendor). — [VisionCamera Frame Processors](https://visioncamera4.margelo.com/docs/guides/frame-processors); [GitHub mrousavy/react-native-vision-camera](https://github.com/mrousavy/react-native-vision-camera)
- Flutter platform-channel round-trip of a 1920×1080 RGBA frame (~8 MB): 15–30 ms of codec overhead, ~22 ms average in one implementation (blog, unverified). — [omr.it.com Flutter zero-copy blog](https://omr.it.com/blog/flutter-platform-channels-zero-copy-native-interop/)
- DeepAR found JSON/ByteData encoding of frames too costly. They switched to BinaryCodec, then moved the camera fully native and rendered via a Flutter Texture. — [DeepAR for Flutter blog](https://www.deepar.ai/blog/deepar-for-flutter-the-journey)
- Packages exist that give FFI pointer access to camera planes, avoiding channel serialization (low adoption). — [flutter_native_vision_camera](https://pub.dev/documentation/flutter_native_vision_camera/0.1.0/)

### Inferences
- In Flutter, run the camera, preprocessing, inference and tracking in native Kotlin or Swift (or C++ over FFI). Send only detection results (a few KB) to Dart, and render the preview via a `Texture` widget.

### Gaps
- I found no rigorous benchmark of Flutter or React Native end-to-end YOLO FPS versus native on the same device.
