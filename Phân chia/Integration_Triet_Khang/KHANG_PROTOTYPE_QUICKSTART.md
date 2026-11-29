# KHANG_PROTOTYPE_QUICKSTART.md — prototype 1: Object + Lane → Depth/Fusion của Khang

Gói `06_KHANG_OBJECT_LANE_PROTOTYPE.zip` (Drive `ADAS/upload_packages/`) — chạy được ngay phần **Object** (yolov10s + tracker; production TRK defaults = tracking_protocol_v2 yolov8s/imgsz960/BoT-SORT; prototype still +
loại thân xe) và **Lane** (CLRNet-R18, fallback UFLD-R18) trên video dash-cam hoặc thư mục ảnh, xuất 2 luồng JSONL cùng
`frame_id` / `timestamp_ns` để fusion của Khang ghép vào. Depth/TTC/fusion là phần của Khang (`KHANG_DEPTH_INTEGRATION.md`).

## 1. Trong gói có gì
| Đường dẫn trong zip | Nội dung |
|---|---|
| `Integration_Triet_Khang/` | code + contract + gate (cùng commit ghi trong `.sha256.json`) |
| `models/yolov10s_best.pt` + `result_yolov10s_seed17.json` | detector BDD100K 10 class, mAP50-95 0.297 (val BDD) |
| `models/yolo11s-cls-{car,truck}_best.pt` + result JSON | classifier loại thân xe (car top1 0.910, truck 0.947 trên val pack) |
| `models/lane_onnx/clrnet-r18.onnx`, `ufld-r18.onnx` | lane ONNX của Quân (CULane F1 0.806 / fallback), sha256 khớp `quan_provides/lane_roles.json` |
| `samples/kitti_0000_perception/` | output mẫu thật (KITTI Tracking seq 0000, 154 frame): `track_frames.jsonl`, `lane_frames.jsonl`, `run_manifest.json` |
| `reports/` | gate máy yếu (`OVERALL READY`), silver eval loại xe |

## 2. Cài môi trường (một lần)
Windows: `Integration_Triet_Khang\machine\run_machine.ps1 -SetupOnly -Author Khang` · Linux/WSL: `bash .../machine/run_machine.sh --setup-only --author Khang`
→ venv Python 3.11 + package đúng version + phải in `ENV PASS` (kiểm cả ONNX Runtime chạy CUDA thật).

## 3. Chạy
```
<venv python> Integration_Triet_Khang/runtime/perception_runtime.py --video <dashcam.mp4> --out-dir <out> \
  --det-result models/result_yolov10s_seed17.json \
  --vt-car-result models/result_yolo11s-cls-car_seed17.json --vt-truck-result models/result_yolo11s-cls-truck_seed17.json \
  --lane-roles Integration_Triet_Khang/quan_provides/lane_roles.json --onnx-dir models/lane_onnx --overlay
```
- Thư mục ảnh: thay `--video` bằng `--images <dir>` (sắp theo tên, `--fps` mặc định 10 để sinh timestamp).
- Chỉ object hoặc chỉ lane: bỏ nhóm tham số kia. `--max-frames N` để thử nhanh. Không ghi đè `--out-dir` đã có.
- Weights tìm theo đường dẫn ghi trong result JSON, không có thì `<model>_best.pt` cạnh JSON (sha256 luôn được kiểm).

## 4. Output (`<out>/`)
| File | Contract | Ghi chú |
|---|---|---|
| `track_frames.jsonl` | `contracts/track_frame_v1.schema.json` | mỗi frame: detections (bbox ảnh gốc, `contact_point_px`, `track_id`, `vehicle_type` hoặc null) |
| `lane_frames.jsonl` | `contracts/lane_frame_v1.schema.json` | mỗi frame: lanes (`points_px`, `ego_side` ego_left/ego_right/other), `status` ok/no_lanes/model_unavailable, provider thật |
| `run_manifest.json` | `perception-run-v1` | sha256 model + output, timing p50/p95, provider |
| `overlay.mp4` | — | chỉ để xem bằng mắt (`--overlay`) |
Ghép 2 luồng theo `frame_id`. Cả 2 file đã qua validator (`gates/checks.py::_validate_track_file`, `gates/lane_frames_check.py`) trước khi thư mục được tạo.

## 5. Giới hạn đã đo (đọc trước khi dùng cho cảnh báo)
- **Lane chỉ được kiểm trên CULane.** So với decoder chính thức trên 1000 ảnh CULane val: số lane khớp 100 %, lệch TB 0.017 px.
  Trên KITTI 0000 CLRNet báo lane ở 67/154 frame, **có lane "ego" giả trên đường không kẻ vạch** → chưa dùng quan hệ
  track–lane để phát cảnh báo khi chưa tự kiểm trên video của nhóm; fallback/không lane phải fail-closed.
- `vehicle_type = null` nghĩa là không chắc (box < 48 px hoặc confidence dưới ngưỡng) → dùng prior theo class. KITTI 0000: 264/651 box car có loại.
  Số liệu silver BDD: car 0.853 đúng ở 89 % box giữ lại; truck yếu hơn (xem `KHANG_DEPTH_INTEGRATION.md` mục 6).
- Detector chỉ là yolov10s (máy yếu); yolo11s / yolov8s (+ seg có mask) đang train — cùng contract, thay `--det-result` là chạy.
- FPS trong `samples/` đo khi GPU đang train job khác → không phải số latency. Latency chính thức đo theo RT-01 trên RTX 4060.

## 6. Việc tiếp theo của Khang
Depth (`DEP-01`) → size prior có nguồn (`FUS-01`) → `track_range_risk.jsonl` (`FUS-02`) dùng `track_frames.jsonl` ở trên,
rồi chạy gate role `khang` và dán dòng `OVERALL`. Lỗi/thiếu trường trong output Object/Lane: báo Quân kèm `run_manifest.json`.
