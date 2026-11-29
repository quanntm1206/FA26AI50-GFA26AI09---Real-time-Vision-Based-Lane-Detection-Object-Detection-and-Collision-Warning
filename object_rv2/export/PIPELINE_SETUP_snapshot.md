# Dựng pipeline FA26AI71 (Lane + Object) trên máy khác

Mục tiêu: chạy pipeline đã train trên một máy có quyền vào GitHub repo và Google Drive folder `ADAS`, **không cần train lại**:
- **Lane** (mục 1–7): phát hiện làn CLRNet-R18 → loại vạch C16 → đổi làn / cán vạch.
- **Object** (mục 8): bộ phát hiện vật **D1** (YOLOv8s fine-tune ở ảnh 960, model được chọn trong báo cáo Task 2), có bản
  `.pt` và `.onnx`, cắm vào runtime perception (object + tracking + mask + loại xe + depth + hành lang ego).

Đây là prototype nghiên cứu, không phải hệ thống an toàn.

## 1. Cần lấy những gì

| Thành phần | Lấy ở đâu | Kiểm tra |
|---|---|---|
| Code | GitHub `quanntm1206/FA26AI71-vision-adas`, nhánh `feature/adas-prototype-v1` (commit `f4332e7`) | `git log -1` |
| Model phát hiện làn `clrnet-r18.onnx` (45.2 MB, fp32) | Drive `ADAS/results/runtime_weights_4060_20261017/lane/clrnet-r18.onnx` | SHA-256 bắt đầu `a6f17c53` (xem `clrnet-r18.onnx.sha256.json` cùng thư mục) |
| Model loại vạch `marking_c16_ensemble.onnx` (1.4 MB) | Drive `ADAS/Pipeline-material/models/` (folder này) | `eecaadc6…` (SHA256SUMS.txt) |
| CLRNet int8 cho điện thoại `clrnet-r18.int8.backbone_neck.onnx` (13.6 MB) — **tuỳ chọn**, chỉ dùng cho app Android | `ADAS/Pipeline-material/models/` | `260e5e9b…` |
| 7 file JSON tham số mà code loại vạch đọc lúc import | `ADAS/Pipeline-material/lane_artifacts/` (giữ nguyên cấu trúc thư mục con) | SHA256SUMS.txt |
| Camera profile A73 (15 phiên ngày 04/10/2026, intrinsics + pitch/yaw/roll) | `ADAS/Pipeline-material/camera_profiles/a73/` | SHA256SUMS.txt |
| (Chỉ cho chế độ live) gói runtime object + depth của Khang | Drive `ADAS/upload_packages/10_KHANG_PIPELINE_V22.zip` (+ `.sha256.json`) | sha trong file `.sha256.json` |
| **Object D1**: `models/object/yolov8s_best.pt` (22.5 MB) + `result_d1_rfs_seed17.json` | `ADAS/Pipeline-material/models/object/` | `.pt` SHA-256 `f5d7772f…` (SHA256SUMS.txt) |
| **Object D1 ONNX**: `models/object/d1_rfs_960.onnx` (45 MB, fp32, 1×3×960×960) + `.onnx.json` (mô tả, kết quả so với `.pt`) | `ADAS/Pipeline-material/models/object/` | SHA256SUMS.txt |
| Code runtime perception (object + depth + fusion) | thư mục `repo/` trong gói 10 ở trên (bản đã chạy thử với D1). Nhánh GitHub `khang/pipeline-handoff-20261007` có code cũ hơn, chưa kiểm với D1 | mục 8 |

Kiểm SHA sau khi tải (PowerShell, đứng trong thư mục Pipeline-material):

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '  ',2; if ((Get-FileHash $f).Hash.ToLower() -ne $h) { "SAI: $f" } }
```

(Không in gì = khớp hết.) Trên Linux: `sha256sum -c SHA256SUMS.txt`.

**Không có trên Drive/GitHub** (theo luật dự án hoặc vì không cần để chạy): ảnh/video dataset (CULane, BDD100K, video A73
gốc), checkpoint PyTorch `.pth/.pt` (chỉ cần nếu muốn train hoặc chấm lại; định danh bằng SHA trong
`docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.json` trên nhánh `lane/task2-repro-20261025`).

## 2. Môi trường

- Python 3.11 (đã kiểm với 3.11 trong WSL và 3.12 trên Windows).
- Gói: theo `Phân chia/Integration_Triet_Khang/env/requirements-integration.txt` trong repo (torch, onnxruntime-gpu,
  opencv-python, numpy, scipy…). Chạy ONNX trên CPU thì `onnxruntime` thường là đủ.
- GPU NVIDIA tuỳ chọn cho chế độ live; pipeline lane offline chạy được trên CPU (chậm hơn).

```bash
git clone https://github.com/quanntm1206/FA26AI71-vision-adas.git
cd FA26AI71-vision-adas && git checkout feature/adas-prototype-v1
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r "Phân chia/Integration_Triet_Khang/env/requirements-integration.txt"
```

## 3. Biến môi trường bắt buộc

Code loại vạch đọc 7 file JSON tham số từ thư mục artifacts lúc import. Trỏ biến này vào thư mục `lane_artifacts` đã tải:

```bash
export QUAN_LANE_ARTIFACTS=/path/to/Pipeline-material/lane_artifacts
export PYTHONPATH=src
```

Thiếu biến này (hoặc thiếu file) thì import `adas_baselines.app.marking_ref` sẽ lỗi không tìm thấy file.

**Windows: đặt `Pipeline-material` ở đường dẫn ngắn** (ví dụ `D:\adas\Pipeline-material`). Đường dẫn dài hơn 260 ký tự
(giới hạn MAX_PATH) làm Python báo `FileNotFoundError` dù file có thật; lỗi này đã gặp khi kiểm.

## 4. Chạy offline trên video A73 (đường đã kiểm)

Trình chạy `scripts/validation/lane_events_a73.py run` đọc phiên ghi theo định dạng của app LaneTeach: mỗi phiên là một
thư mục `<session_id>/` chứa MP4 + `frames.csv` (thời gian, pitch/roll) + `camera.json`. Video A73 gốc (33.5 GB) chưa
có trên Drive; muốn chạy lại trên chuyến 04/10 thì xin bản sao từ Quân.

```bash
python scripts/validation/lane_events_a73.py run \
  --sessions 20261004_094055 \
  --drive-root /path/to/A73_raw/drive_20261004/raw \
  --profiles /path/to/Pipeline-material/camera_profiles/a73 \
  --clrnet /path/to/clrnet-r18.onnx \
  --marking /path/to/Pipeline-material/models/marking_c16_ensemble.onnx \
  --out runs/le_smoke --minutes 0.1
```

Kết quả mong đợi khi kiểm nhanh (`--minutes 0.1`, phiên `20261004_094055`): in `60 frames`, thoát mã 0. Chạy đủ phiên
thì bỏ `--minutes`. Chấm gate G1–G4: `lane_events_a73.py score --run <out> ...` (xem `--help`).

## 5. Chạy live (phone làm camera, hoặc giả lập bằng file video)

Làn đường ở chế độ live lấy từ runtime của Khang (gói 10, đã chứa `clrnet-r18.onnx`); loại vạch C16 chạy trong
`live_server`. Trên Windows + WSL như máy nhóm:

1. Giải nén gói 10 vào một thư mục, đặt `HANDOFF_ROOT` trỏ vào đó (mặc định script dùng `/mnt/e/wt_khang_proto`).
2. Venv cho runtime: biến `PY` (mặc định `~/adas_object_work/.venv/bin/python`).
3. Chạy (trong WSL):

```bash
export QUAN_LANE_ARTIFACTS=/path/to/Pipeline-material/lane_artifacts
export MARKING_ONNX=/path/to/Pipeline-material/models/marking_c16_ensemble.onnx
bash scripts/app/run_live_khang.sh /path/to/Pipeline-material/camera_profiles/a73/20261004_084053.json
```

4. Mở dashboard `http://127.0.0.1:8765/`. Không có điện thoại thì giả lập bằng video:
   `python tools/phone_sim.py --video <file.mp4> --port 5600 --fps 15`.
   Trên Windows có launcher một-click: `python apps/pc_launcher/launcher.py` (xem `apps/pc_launcher/README.md`).

## 6. Camera khác A73 / gắn ở vị trí khác

Camera profile quyết định việc chiếu biên làn xuống mặt đường (độ lệch ngang, cán vạch). Profile trong
`camera_profiles/a73/` chỉ đúng cho A73 gắn sau kính lái ngày 04/10 (cao ~1.5 m, ước lượng; `calibration_valid=false`).
Camera hoặc vị trí khác phải tạo profile mới theo schema `camera-profile-v1` (fx, fy, cx, cy, chiều cao, pitch/yaw/roll);
nếu không có, `live_server` dùng pinhole giả định và khoảng cách ngang sẽ sai. Phát hiện làn và loại vạch không phụ thuộc
profile.

## 7. Giới hạn đã biết (chi tiết trong báo cáo Task 2 phần Lane)

- Tốc độ: RTX 4060 laptop cả pipeline 14–18 fps (chưa real-time 30 fps); điện thoại A73 ~2.4 fps (fp32) / ~3.7 fps (int8).
- Loại vạch C16: BDD test 0.946 (NO-GO, gate 0.95); A73 0.989–0.991 trên frame có làn ego.
- Đổi làn: kết quả trên A73 là post-hoc, nhãn silver; báo thừa ~4/giờ (cận dưới).

## 8. Object: bộ phát hiện D1 trong runtime perception

D1 = YOLOv8s (COCO → BDD100K seed 17) fine-tune thêm 12 epoch ở ảnh 960 với Repeat-Factor Sampling. Đây là model được
chọn trong báo cáo Task 2 (D4 / D4-7c chưa đạt luật). BDD100K val: mAP50-95 0.3332 (10 lớp), 0.3797 (7 lớp va chạm).
File `models/object/result_d1_rfs_seed17.json` ghi đủ sha, số đo và tham số suy luận.

### 8.1 File trong `models/object/`

| File | Dùng khi | Ghi chú |
|---|---|---|
| `yolov8s_best.pt` | runtime (`--det-result`) | trọng số D1, SHA-256 `f5d7772f…`. Đặt tên theo kiến trúc vì contract output của runtime chỉ nhận `model_id` kiến trúc (`yolov8s`, …); D1 được phân biệt với baseline YOLOv8s (`b8df7a7b…`) bằng sha, và runtime ghi sha này vào mỗi frame (`model.weights_sha256`) |
| `result_d1_rfs_seed17.json` | truyền cho `--det-result` | runtime đọc `model` + `best_pt.sha256`, tìm `yolov8s_best.pt` **cùng thư mục** và kiểm sha |
| `d1_rfs_960.onnx` | suy luận ngoài PyTorch (onnxruntime, TensorRT, OpenCV DNN) | fp32, input `images` 1×3×960×960 (RGB, 0–1, letterbox), output `output0` 1×14×18900 (4 toạ độ cx,cy,w,h + 10 điểm lớp), **chưa có NMS** |
| `d1_rfs_960.onnx.json` | kiểm tra | sha, opset, tên lớp, 7 lớp va chạm, ngưỡng 0.25; so với `.pt` trên 20 ảnh BDD val: 365/380 box khớp (IoU ≥ 0.5, cùng lớp 365/365, IoU trung bình 0.978); phần lệch là box sát ngưỡng 0.25 |

Cần thêm từ gói 10 (`ADAS/upload_packages/10_KHANG_PIPELINE_V22.zip`): thư mục `repo/` (code runtime) và trong `models/` các
file của model mask (`result_yolov8s-seg_ft960_seed17.json`, `yolov8s-seg_best.pt`) và 2 model loại xe
(`result_yolo11s-cls-{car,truck}_seed17.json`, `yolo11s-cls-{car,truck}_best.pt`).

### 8.2 Chạy offline trên thư mục ảnh hoặc video (đường đã kiểm)

```bash
unzip 10_KHANG_PIPELINE_V22.zip -d pkg10          # được pkg10/repo và pkg10/models
R=$PWD/pkg10/repo; M=$PWD/pkg10/models; O=/path/to/Pipeline-material/models/object
PKG="$R/Phân chia/Integration_Triet_Khang"; G="$R/Phân chia/Khang/adas-geodepth"
export PYTHONUTF8=1 PYTHONPATH="$PKG:$PKG/machine:$G/src:$R/src:$R/object_rv2/parallel_pipeline"
cd "$PKG/runtime"
python parallel_perception.py --images /path/to/frames  --out-dir runs/d1_test \
  --det-result $O/result_d1_rfs_seed17.json \
  --mask-result $M/result_yolov8s-seg_ft960_seed17.json \
  --vt-car-result $M/result_yolo11s-cls-car_seed17.json --vt-truck-result $M/result_yolo11s-cls-truck_seed17.json \
  --no-depth --max-frames 30
```

- Dùng `--video file.mp4` thay `--images` để chạy video. Bỏ `--no-depth` để bật depth Depth-Anything-V2 (lần đầu tự tải từ
  HuggingFace, cần mạng); thêm `--lane-roles "$PKG/quan_provides/lane_roles.json" --onnx-dir <thư mục chứa clrnet-r18.onnx>`
  để chạy cả làn, `--camera <camera_profile.json>` để có khoảng cách / hành lang ego.
- `--out-dir` phải là thư mục **chưa tồn tại**; runtime từ chối ghi đè (kể cả thư mục `.partial` còn sót khi lần trước lỗi).
- Kết quả mong đợi: in `wrote 30 frames -> runs/d1_test`, thoát mã 0, file `runs/d1_test/parallel/track_frames.jsonl`; mỗi dòng
  có `model.weights_sha256 = f5d7772f…`; với 30 ảnh BDD val đầu tiên: 428 box (car 244, pedestrian 31, truck 6, bus 1,
  traffic sign 84, traffic light 62), 85 box có mask (`mask_source: seg_model`).

### 8.3 Chạy live (mục 5) với D1

Profile live `v22_pkg10` đọc detector ở `$HANDOFF_MODELS/result_yolov8s_seed17.json` (+ `yolov8s_best.pt` cùng thư mục). Để
dùng D1 mà không sửa code: tạo một thư mục model riêng = bản sao `pkg10/models`, rồi thay đúng 2 file detector bằng D1.

```bash
cp -r pkg10/models ~/models_d1
cp $O/yolov8s_best.pt ~/models_d1/yolov8s_best.pt
cp $O/result_d1_rfs_seed17.json ~/models_d1/result_yolov8s_seed17.json
export HANDOFF_MODELS=~/models_d1 HANDOFF_ROOT=$PWD/pkg10/repo
bash scripts/app/run_live_khang.sh /path/to/Pipeline-material/camera_profiles/a73/20261004_084053.json
```

Kiểm: dashboard / `track_frames.jsonl` phải ghi `weights_sha256` bắt đầu `f5d7772f` (nếu là `b8df7a7b` thì vẫn đang chạy
baseline YOLOv8s của gói 10). **Chế độ live với D1 chưa được chạy thử trên máy sạch.**

### 8.4 ONNX / TensorRT

- Dùng nhanh bằng Ultralytics (tự letterbox + giải mã + NMS):
  `YOLO("d1_rfs_960.onnx", task="detect").predict(img, imgsz=960, conf=0.25)`.
- Dùng onnxruntime thuần: tự letterbox về 960×960, chia 255, HWC→CHW; output (1, 14, 18900) cần tự giải mã cxcywh, lấy
  max 10 điểm lớp, lọc ≥ 0.25 và chạy NMS IoU 0.7 (mặc định Ultralytics).
- TensorRT (nhanh nhất, phải build **trên chính máy chạy**, engine không chép sang GPU khác được):
  `yolo export model=yolov8s_best.pt format=engine imgsz=960 half=True` → được `yolov8s_best.engine`; tạo file
  `yolov8s_best.engine.json` cạnh engine với ít nhất `{"imgsz": 960, "gpu_name": "<tên GPU>", "tensorrt_version": "<phiên bản>"}`
  rồi thêm `--det-engine yolov8s_best.engine` vào lệnh 8.2 (runtime từ chối engine có `imgsz` khác 960).
  Số đo tham khảo: 6.30 / 7.67 ms (p50 / p95) trên RTX 4060 laptop, TensorRT FP16. **Bước TensorRT chưa chạy thử trên máy sạch.**

### 8.5 7 lớp và luật đổi nhãn VN

- Cảnh báo va chạm chỉ dùng 7 lớp: pedestrian, rider, car, truck, bus, motorcycle, bicycle. Model vẫn xuất 10 lớp; runtime
  (`ego_corridor.py`) không đưa traffic light / traffic sign vào tính TTC.
- Luật đổi nhãn VN của báo cáo (`--vn-remap on`: xe đạp → xe máy, người đi bộ ngồi trên xe hai bánh → rider) hiện nằm trong
  `object_rv2/parallel_pipeline` (`parallel_runner.py`, hàm `apply_vn_remap`), **chưa được gọi trong runtime 8.2/8.3**.
  Muốn đúng cấu hình của báo cáo thì cần gọi `apply_vn_remap` sau detector; chưa làm.

### 8.6 Nguồn kiểm phần Object (28/10/2026)

File trong `models/object/` tạo bằng `object_rv2/export/make_pipeline_object.py` (repo, nhánh `object/d4-20261020-base`).
Lệnh 8.2 đã chạy với code giải nén từ gói 10 trên Drive (không dùng code cục bộ) + chỉ các file trong `models/object/`:
thoát mã 0, 30 frame, sha detector `f5d7772f…`, 428 box, 85 box có mask; cấu hình chỉ có detector cũng ra đúng 428 box.
Chưa kiểm: live với D1 (8.3), depth bật, TensorRT (8.4).

Nguồn kiểm phần Lane (28/10/2026): checkout sạch commit `f4332e7` từ GitHub, chỉ dùng các file trong folder này + `clrnet-r18.onnx`
tải từ Drive, chạy bước 4 với `--minutes 0.1` → thoát mã 0, 60 frame. Theo dõi file được mở: không đọc file nào ngoài
folder này và Drive. `events.json` giống từng byte và `frames.jsonl.gz` (sau giải nén) giống hệt lần chạy bằng thư mục
artifacts gốc trên máy của Quân. Chế độ live (mục 5) chưa được kiểm trên máy sạch.
