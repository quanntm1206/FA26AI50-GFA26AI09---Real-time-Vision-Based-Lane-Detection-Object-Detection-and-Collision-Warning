# Nhiệm vụ: Gỡ nghẽn lane để tăng FPS bền vững trên Galaxy A73 — repo FA26AI71-vision-adas

## 0. Bối cảnh (đọc kỹ, đã được đo — đừng đo lại để "khám phá")
- Thiết bị: Samsung Galaxy A73 SM-A736B, Snapdragon 778G (1×A78 2.4 + 3×A78 2.2 + 4×A55, GPU Adreno 642L).
- Lane hiện tại: CLRNet-R18 800×320 fp32 ONNX, onnxruntime-android 1.20.0 CPU, XNNPACK EP 4 luồng
  (`LANE_THREADS_DEFAULT="xnnpack4"`). Static p50 282 ms; stream ~374–380 ms. Head (GridSample/ScatterND) ~230 ms CPU.
  Đã thử và THẤT BẠI (không làm lại): NNAPI (1266 ms), int8 ORT (parity 0,827), 640×256 (trượt G2),
  GridSample→Gather rewrite (317 ms), split backbone GPU + head CPU (copy layout 65–98 ms, không lợi).
- Detector: yolo11n 544×960 fp16 TFLite GPU delegate (LiteRT 1.4.2): 62,5 ms infer; detector-only stream 9,58 FPS/10 phút, chỉ MODERATE.
- Nhiệt là trần thật: có lane CPU → SEVERE sau 110–190 s → ThermalPolicy v4: 2,5 FPS, laneEveryNth 2/5
  → 3,31 FPS 10 phút, 1,16 lane/s (phút 4–10). Headroom log chỉ 0,783–1,09 < HEADROOM_HI=1,10 nên v4 không bao giờ nhả.
- Nhánh `origin/app/exp-lane-phone-fps` (HEAD c1c0393) chứa async lane + xnnpack4 + v4 nhưng CHƯA merge vào
  `origin/release/fa26ai71-20261104` (63a9a60). `git merge-tree --write-tree` đã kiểm tra: KHÔNG conflict
  (release chỉ đụng docs/reports/object, README, scripts/report).
- Báo cáo tham chiếu: `docs/reports/lane/LANE_FULL_REPORT.md` (nhánh app/exp-lane-phone-fps),
  `reports/Tối ưu FPS ADAS điện thoại.md` + `research_notes/Tối ưu FPS ADAS điện thoại/*.md` (nhánh claude/modest-einstein-069uqv).

## 1. Quy tắc bắt buộc (từ AGENTS.md / README / docs/BRANCHES.md)
- Tên nhánh `<area>/<type>-<topic>`. Dùng: `app/feat-lane-release-merge` (Giai đoạn A),
  `lane/exp-ufld-student-gpu` (Giai đoạn B train/export), `app/exp-lane-ufld-gpu` (Giai đoạn B app).
- Không force-push, chỉ push nhánh của mình. Không commit data, weights (*.pt/*.pth/*.onnx/*.tflite lớn), log có ảnh.
  Model asset phone được pin bằng sha256 trong `LaneVariants` / `models_manifest.json`.
- KHÔNG dùng CULane test để chọn model/siêu tham số. Chọn bằng VAL; test chỉ báo cáo 1 lần ở cuối.
- Không đổi baseline config, official split, evaluator, hệ toạ độ/đơn vị. Không sửa `Phân chia/Integration_Triet_Khang/protocol/*.json`, `contracts/*`.
- Quy ước báo cáo: commit protocol JSON "pre-register …" (schema, registered_utc, gates, selection_rule, amendments append-only)
  TRƯỚC khi đo; kết quả vào `docs/reports/lane/<tên>.md/.json` + hình ở `docs/reports/lane/<tên>/`, commit "… results".
- Hỏi tôi trước khi cài phần mềm hệ thống hoặc khi một gate fail mà cần đổi ngưỡng.
- Mọi số đo ghi rõ "đo" hay "ước". Không kết luận từ 1 lần chạy.

## 2. Môi trường
- Android: `apps/android` (flavor proto: `app/src/proto/java/com/fa26ai71/adas/proto/`, main: `app/src/main/java/com/fa26ai71/adas/`).
  Package `com.fa26ai71.adasproto`. adb: `E:/Android/Sdk/...`.
- Bench: `scripts/phone/push_bench.ps1` (stages smoke|main|grid|parity|stream|lane|cleanup; -ThermalPolicy, -Lane, -LaneMode,
  -LaneModel, -LaneThreads, -LaneSpin, -StreamS, -Clip D:/FA26AI71_d4/phone_e5/clips/a73_130656_10min.mp4, -Out D:/FA26AI71_d4/phone_e5/runs).
  Stats: `scripts/phone/lane_fps_stats.py stats|events|parity`. G2: `scripts/phone/lane_app_path_val.py predict|evaluate|quantize`.
- PC train: WSL, conda env `envs/lane.yml` (`adas-lane-baselines`, py3.11). CULane `/mnt/e/Đồ án/data/canonical/CULane`
  (list/train_gt.txt, list/val.txt 9.675 ảnh). Evaluator chính thức qua `/mnt/e/FA26AI71_Quan/lane_worktree/scripts/lane/phone_lane_culane_eval.py`.
  Teacher CLRNet ckpt: `/mnt/e/FA26AI71_Quan/artifacts/experiments/clrnet_confirm_seed17/output/20260925_071141_lr_6e-04_b_16/ckpt/14.pth`;
  ONNX deploy: `/mnt/e/FA26AI71_Quan/artifacts/lane/export/validation_review1/clrnet_bestval_20260928/clrnet-r18.onnx`.
  Code CLRNet/UFLD gốc: `external/lane/{clrnet,ufld}` (gitignored). Export venv: `object_rv2/e5/make_export_venv.sh` (~/e5_export_venv, onnx2tf).
- Logs phone cũ: `D:\FA26AI71_lane_phone\runs*`.

## 3. Giai đoạn A — Merge + tối ưu app + đo lường đúng (giữ CLRNet)
Nhánh `app/feat-lane-release-merge` tạo từ `origin/release/fa26ai71-20261104`.

A1. Merge `origin/app/exp-lane-phone-fps` (no-ff). Chạy unit test Android (`ThermalPolicyTest`, `ClrnetDecoderTest`, `UfldLaneRuntimeTest`)
    và `pytest` (pythonpath=src). Build proto APK.
A2. Detector mặc định → `yolo11n_tflite_544x960` (GPU fp16) thay `yolov8s_int8_320` (xem `BenchExtras.kt`, chỗ chọn det_model mặc định
    trong `ProtoActivity.kt`). Giữ intent extra `det_model` để quay lại.
A3. Instrumentation per-stage: bọc bằng `android.os.Trace.beginSection/endSection` + `System.nanoTime` cho:
    video decode/convert, upright/rotate, det pre, det infer, det decode/NMS, tracker, lane copy, lane pre, lane infer, lane decode,
    marking, lane events, overlay post, queue wait. Thêm cột vào `RunLogger.kt` (`metrics.csv`), cập nhật header + `lane_fps_stats.py`.
    Thêm log năng lượng 1 Hz vào `thermal.csv`: `BatteryManager.BATTERY_PROPERTY_CURRENT_NOW` × điện áp (ACTION_BATTERY_CHANGED EXTRA_VOLTAGE)
    → cột `power_mw`; `lane_fps_stats.py` tính mJ/khung, mJ/lane.
A4. Bỏ vòng JPEG trong `VideoReplay.kt::yuvToBitmap` (YUV→NV21→JPEG q90→decode mỗi khung): chuyển YUV_420_888 → ARGB trực tiếp,
    tái dùng IntArray/Bitmap (ưu tiên libyuv qua NDK nếu đã có NDK trong build; nếu không, vòng Kotlin/JNI tối ưu). Kiểm tra pixel
    khác biệt nhỏ so với đường cũ trên 50 khung và chạy lại G1 lane parity (≥0,95) vì input đổi.
A5. Giảm copy:
    - `ProtoActivity.processFrame`: thay `bitmap.copy(...)` toàn khung cho lane job bằng chỉ copy vùng crop lane
      (crop CULane-aspect, bỏ `CUT*ch/ORI_H` hàng trên) vào Bitmap/ByteBuffer tái dùng (pool 2 buffer, vì lane async).
    - `ClrnetLaneRuntime.run`: bỏ `createBitmap`+`createScaledBitmap` cấp phát mỗi lần → tái dùng Bitmap đích + IntArray + FloatArray
      (hoặc direct FloatBuffer cho ORT). Kết quả phải bit-exact hoặc qua G1.
    - Marking: `pixelsOf(bitmap)` toàn khung → chỉ ROI quanh 2 lane ego (nếu `MarkingRuntime.process` cho phép; nếu không, để nguyên và ghi chú).
A6. ThermalPolicy: thêm `v7` (GIỮ v1–v6 nguyên để so sánh): headroom HI=0,95 / LO=0,90 (tác giả đề xuất) và điều khiển liên tục
    `laneEveryNth` ∈ {2,3,4,5} + `targetFps` theo `getThermalHeadroom(10)` thay vì chỉ theo bậc status; giữ STOP an toàn (pin ≤15 %, ≥45 °C, CRITICAL).
    Viết test trong `ThermalPolicyTest.kt`. Chưa đổi `APP_DEFAULT_VERSION` cho tới khi v7 thắng v4 theo protocol.
A7. ORT: thử `lane_spin=false` (`allow_spinning=0`) và `xnnpack3` vs `xnnpack4`, chọn theo **mJ/lane** trong trạng thái cân bằng, không theo p50.
A8. Pre-register `docs/reports/lane/phone_lane_release_protocol_v1.json` rồi đo (mục 5). Cấu hình so sánh:
    baseline = release cũ; A = merge+A2; A+ = A + A3–A5 (+A7 tốt nhất); A+v7.
    Kết quả `docs/reports/lane/phone_lane_release_v1.{md,json}`. Đổi `APP_DEFAULT_VERSION`/threads mặc định chỉ khi thắng.

## 4. Giai đoạn B — Thay CLRNet bằng student row-anchor chạy GPU
B0 (nhánh `lane/exp-ufld-student-gpu`). Trước khi train, xác minh và ghi vào protocol:
    - Chuẩn hoá input: config train CLRNet trừ mean `[103.939,116.779,123.68]`, std 1, nhưng app đưa BGR/255 không trừ mean.
      Kiểm tra ONNX deploy (có node Sub/Div đầu vào không) để biết chuẩn thật; student phải dùng MỘT quy ước rõ ràng và app khớp đúng.
    - Batch thật của teacher (16 vs 24).
    - Spike khả thi GPU (1–2 ngày, làm TRƯỚC khi train dài): dựng UFLDv2-R18 khởi tạo ngẫu nhiên đúng kiến trúc dự kiến, export
      PyTorch→ONNX (opset 17/18)→onnx2tf→`*_float16.tflite` NHWC, chạy trên A73 bằng GPU delegate (pattern `TfliteYoloDetector.kt` /
      `SplitClrnetBackend.kt`: precisionLossAllowed, SUSTAINED_SPEED, serialization cache). Xác nhận 100 % node chạy trên GPU
      (không CPU fallback; dùng log delegate / benchmark_model `--use_gpu=true`) và đo p50. Mục tiêu ≤ 110 ms ở 800×320; nếu vượt,
      thử 640×256 hoặc backbone nhẹ hơn (MobileNetV3/ResNet18 width 0.75). DỪNG và báo tôi nếu không đạt ≤ 130 ms.
B1. Kiến trúc student (đề xuất, chỉnh nếu spike yêu cầu):
    - Backbone ResNet18 (ImageNet pretrained), input = đúng crop CLRNet (CULane 1640×590, cut 270 → resize 800×320) để tái dùng hình học.
    - Head UFLDv2 row-anchor: 72 hàng anchor TRÙNG 72 hàng prior của CLRNet (`y = prior_y*(590-270)+270`), grid ngang G=100–200 ô,
      4 lane slot (thứ tự trái→phải cố định như UFLD), + nhánh existence 2 lớp mỗi (row, lane). Bỏ column-anchor nếu nó gây op lạ.
    - Chỉ dùng op thân thiện GPU delegate: Conv, BN (fold), ReLU, Add, AvgPool, Reshape, FC/Conv1x1. Không GridSample, deformable,
      NMS, op động. Output là logits; argmax/softmax-expectation làm ở Kotlin (rẻ).
B2. Dữ liệu & distillation:
    - Stage 1: train trên CULane train_gt (GT lane → nhãn row-anchor). Loss: CE vị trí + CE existence + (tuỳ chọn) structural/relation loss UFLD.
    - Stage 2 (distill): chạy teacher CLRNet (ckpt seed17) trên CULane train + khung dashcam A73 không nhãn (lấy từ clip có sẵn,
      không commit ảnh) → pseudo-lane (conf ≥ 0,4, NMS 50 như `ClrnetDecoder`) → rasterize sang row-anchor; loss = GT (nếu có)
      + λ·KL giữa phân bố soft của student và phân bố Gaussian quanh x của teacher (σ ~1 ô), λ chọn trên VAL.
    - Augment: giống CLRNet config (flip có hoán đổi slot, affine nhẹ, color). Seed cố định 17/29/43.
    - Chọn checkpoint chỉ bằng CULane VAL qua evaluator chính thức. Báo cáo test 1 lần cuối, 3 seed mean±std.
B3. Gate chất lượng (pre-register trong `docs/reports/lane/phone_lane_ufld_student_protocol_v1.json`):
    - G2' (thay G2 cho họ model mới, theo quyết định chấp nhận −5 điểm): app-path VAL F1 ≥ 0,805368 − 0,05 = **0,755368**.
      Báo thêm ΔF1 test so với CLRNet 79,14 (mục tiêu ≥ 74,1).
    - G1: phone vs PC replica `all_lanes_match_rate ≥ 0,95` trên 300 ảnh CULane VAL (cần thêm decoder student vào `lane_app_path_val.py`
      và replica PC trong `src/adas_baselines/app/phone_lane.py`).
    - G3: events so với tham chiếu CLRNet: báo match_rate (±500 ms) và số VIOLATION mới; ngưỡng đề xuất match ≥ 0,90 và 0 VIOLATION
      bị mất — HỎI tôi xác nhận ngưỡng này trước khi đăng ký.
B4. Export: script mới `scripts/export_lane_student_tflite.py` (tái dùng khung kiểm tra fixture/atol của `scripts/export_quan_lane_onnx.py`):
    PyTorch→ONNX→onnx2tf fp16 NHWC; so khớp logits PyTorch vs TFLite (CPU) trên 5 fixture; in sha256. Không commit file model.
B5. Android (nhánh `app/exp-lane-ufld-gpu` từ nhánh Giai đoạn A):
    - Tạo interface chung `LaneRuntime { fun run(bitmap, crop): List<List<Pt>>; val lastInferMs; fun close() }`;
      `ClrnetLaneRuntime` và runtime mới `UfldV2GpuLaneRuntime` đều implement. Sửa `LaneVariants.open(...)` trả `LaneRuntime`,
      thêm variant `ufldv2s800_gpu` (asset + sha256 + inputW/H), thêm vào `LaneVariants.ALL` và `BenchExtras.LANE_EXTRA`.
    - Runtime mới: TFLite `Interpreter` + `GpuDelegate` tạo/dùng/đóng TRÊN laneExecutor thread (delegate gắn thread). Input NHWC
      direct ByteBuffer tái dùng, tiền xử lý từ crop đã copy ở A5 (không cấp phát mỗi lần). Fallback CPU XNNPACK 4 luồng nếu GPU init fail.
    - Decoder Kotlin `UfldV2Decoder`: existence → argmax ô → softmax-expectation cửa sổ ±1 ô → x pixel; ánh xạ về khung bằng đúng
      công thức của `ClrnetLaneRuntime` (`crop.left + u*cropW/1640`, `crop.top + v*ch/590`); xuất lane bottom→top, ≥2 điểm, ≤4 lane.
      Hợp đồng đầu ra PHẢI giống CLRNet để `AdasPipeline.runLaneModel`, `LaneEventEngine.update`, `LeadSelector.egoLaneFromUfld`,
      `ProtoOverlayView` không phải đổi. Golden test `UfldV2DecoderTest` với JSON fixture từ PC replica.
    - GPU dùng chung với detector yolo11n: đo tranh chấp. Nếu det p50 tăng > 10 % (G4), thử lane mỗi N khung lệch pha với detector,
      hoặc detector `gpu_opts` khác; ghi kết quả.
    - Nếu lane nhanh đi, chỉnh `laneEveryNth` mặc định (2–3) trong policy v7 theo headroom.
B6. Đo phone theo mục 5: static (`push_bench.ps1 -Stage lane -LaneModels clrnet800,ufldv2s800_gpu`) rồi stream 20 phút.

## 5. Protocol đo (áp dụng cho mọi so sánh A và B)
- A73 cùng build, chế độ máy bay, độ sáng cố định, pin 60–90 %, USB không sạc, không ốp, cùng giá đỡ; phòng 25 ± 1 °C (ghi nhiệt kế ngoài).
- Cool-down: thermal status 0, SKIN ≤ 33 °C, headroom ổn định 5 phút (siết từ 36 °C hiện tại trong `push_bench.ps1`).
- Stream 20 phút (`-StreamS 1200`), ≥ 3 lần/cấu hình, thứ tự xen kẽ ABAB. Clip `a73_130656_10min.mp4` lặp (sau A4).
- Chỉ số chính: fps_out và lane_results/s trung bình phút 5–20; phụ: lane age p50/p95, det/lane p50/p95 per stage, thời điểm vào
  MODERATE/SEVERE, giây ở SEVERE, SKIN max, mJ/khung, mJ/lane.
- Chấp nhận cải tiến khi CI 95 % (giữa các lần chạy) của chỉ số chính không chồng lấn baseline; báo mean ± CI.
- Commit `metrics.csv`, `thermal.csv`, `run.json`, `events.csv` (không ảnh) hoặc ít nhất tóm tắt JSON vào `docs/reports/lane/<tên>/`.

## 6. Tiêu chí hoàn thành
- Giai đoạn A: release mới có async lane + det yolo11n GPU; số đo 3×20 phút; không tệ hơn exp v4 (≥ 3,31 FPS, ≥ 1,16 lane/s phút 4–10),
  L3 an toàn (không CRITICAL, pin < 45 °C, đủ thời lượng). Chi phí ngoài pipeline (~25 ms/khung) được tách và báo cáo.
- Giai đoạn B (mục tiêu, là ước lượng cần kiểm chứng): lane static p50 ≤ 110 ms GPU; stream phút 5–20 **≥ 6 FPS và ≥ 2 lane/s**,
  giây SEVERE < baseline; G1, G2', G3 PASS; mJ/lane giảm ≥ 50 % so với CLRNet xnnpack4.
- Nếu B không đạt G2' sau distill: báo cáo trung thực, đề xuất R34 hoặc giữ CLRNet + v7 làm fallback; KHÔNG nới gate tự ý.

## 7. Cách làm việc
- Làm theo thứ tự A1→A8 rồi B0 spike → B1… Sau mỗi bước lớn: commit nhỏ, push nhánh riêng, tóm tắt "đã làm / số đo / còn lại".
- Dừng hỏi tôi tại: (1) sau spike B0, (2) trước khi đăng ký G3, (3) khi bất kỳ gate nào fail, (4) trước khi đổi default trong release,
  (5) trước khi mở PR.
- Cuối cùng viết `docs/reports/lane/LANE_GPU_STUDENT_REPORT.md` (tiếng Việt), tách rõ đo/ước, link branch:path.
