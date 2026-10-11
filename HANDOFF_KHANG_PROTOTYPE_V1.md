# Bàn giao: Prototype pipeline ADAS v1 — Object + Lane + Depth/Khoảng cách/TTC (chạy được end-to-end)

Ngày: 2026-10-11 · Người gửi: Khang · Nhánh: `khang/prototype-pipeline-v1` (tách từ `khang/pipeline-handoff-20261007` @ `5b16dc9`)
· Gói file lớn: `KHANG_PROTOTYPE_PIPELINE_V1.zip` + `KHANG_PROTOTYPE_PIPELINE_V1.zip.sha256.json`

File này dành cho **người nhận** và **agent của người nhận** (Claude/Cursor/Codex). Agent: đọc hết mục 0–7, làm đúng thứ tự,
dán output của mỗi bước "Kiểm" vào báo cáo. Mục 8 là luật bắt buộc.

## 0. Tóm tắt 30 giây
- 1 lệnh chạy cả 3 module trên ảnh/video: **Object** (YOLOv10s + ByteTrack + loại thân xe yolo11s-cls), **Lane** (CLRNet-R18 ONNX),
  **Depth/Khoảng cách** (tam giác đồng dạng `Z = f·H/h` theo loại xe + residual MLP "B-shape", fuse với tia chạm mặt đường, Kalman
  theo track, TTC, quan hệ làn, mức cảnh báo). Kết quả: JSONL theo contract + video overlay 3 module.
- Độ chính xác khoảng cách (KITTI, test chia theo ngày, 2,776 xe, metric AbsRel): **0.0709–0.0730** (hàm runtime 0.0769) so với
  DisNet 0.0920 và tam giác đồng dạng thuần 0.1017. Gate `--role khang`: **OVERALL READY 6/6**. Chi tiết: `REPORT_PIPELINE_V1.md`.
- Số liệu đo với **model gói 07** (yolov10s @640 + ByteTrack). Runtime trên nhánh đã là v2.2 (yolov8s @960, BoT-SORT, corridor) →
  runner có **profile** `v1_pkg07` (mặc định, tái lập đúng điều kiện đã đo) và `v22_pkg10` (gói 10 của Quân, chưa đánh giá).

## 1. Gửi những gì, lấy ở đâu
| Thứ | Ở đâu | Dùng để |
|---|---|---|
| Code + tài liệu + kết quả nhỏ | GitHub https://github.com/quanntm1206/FA26AI71-vision-adas/tree/khang/prototype-pipeline-v1 | `git clone -b khang/prototype-pipeline-v1 ...` |
| Weights + video demo + bài nộp gate | `KHANG_PROTOTYPE_PIPELINE_V1.zip` (Khang gửi qua Drive `ADAS/upload_packages/` hoặc GitHub Release) | giải nén, đặt `HANDOFF_MODELS` = `<zip>/models` |
| Dataset KITTI Tracking / Object | Drive `ADAS` (`00_SHARED_INTEGRATION.zip` → `canonical/KITTI/Tracking`; Object cho phần nghiên cứu) | chạy demo KITTI / tái lập nghiên cứu |

Trong repo (nhánh này) — phần mới của Khang:
| Đường dẫn | Nội dung |
|---|---|
| `HANDOFF_KHANG_PROTOTYPE_V1.md` | file này |
| `REPORT_PIPELINE_V1.md` | báo cáo toàn pipeline 3 module |
| `Phân chia/Khang/adas-geodepth/` | package `geodepth` (code, config, test, script) — có đủ lịch sử commit nghiên cứu |
| `Phân chia/Khang/adas-geodepth/reports/geodepth_report.md` | báo cáo chi tiết module khoảng cách (phương pháp, ablation, vì sao tốt hơn) |
| `Phân chia/Khang/adas-geodepth/results/` | số liệu gốc của report (results.json, model B, size prior, gate report, ...) — xem `results/README.md` |
| `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/` | camera profile 21 seq KITTI Tracking |
| `Phân chia/Integration_Triet_Khang/khang/fusion_hook.py` | adapter `--fusion-hook khang.fusion_hook:hook` → `geodepth` |

Trong zip `KHANG_PROTOTYPE_PIPELINE_V1.zip`:
| Đường dẫn | Nội dung |
|---|---|
| `README.md` | bản sao file này |
| `models/` | `yolov10s_best.pt`, `yolo11s-cls-{car,truck}_best.pt` + 3 `result_*.json`, `lane_onnx/{clrnet-r18,ufld-r18}.onnx` (= gói 07 của Quân, sha256 trong `.sha256.json`) |
| `demo/geodepth_demo.mp4` | video 3 module trên KITTI Tracking 0000–0003 (1,038 frame) |
| `submission_khang/` + `submission_khang.gate_report.json` | bài nộp role `khang` (depth maps + fusion JSONL + size prior + distance_eval + manifest) và kết quả gate (OVERALL READY) |

Không có ảnh/video dataset trong repo hay zip (license KITTI/BDD).

## 2. Yêu cầu máy
- GPU NVIDIA ≥ 8 GB, driver ≥ 570 (đã chạy trên RTX 5060 Ti 16 GB, Windows 11). Python **3.11**. Dung lượng trống ≥ 30 GB
  (venv ~6 GB, HF cache, outputs). Nên đặt venv/outputs ở ổ còn trống.
- **Agent: dừng và hỏi người nhận trước khi cài phần mềm hệ thống** (driver, Python, Git) hoặc tải file > 50 MB.

## 3. Cài đặt (một lần)
Windows PowerShell (ở gốc repo):
```powershell
& ".\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1" -SetupOnly -Author <Tên> -WorkDir D:\adas_work
# phải thấy:  ENV PASS | gpu: ...   rồi   SETUP DONE. Python: D:\adas_work\.venv\Scripts\python.exe
D:\adas_work\.venv\Scripts\python.exe -m pip install -e . --no-deps
D:\adas_work\.venv\Scripts\python.exe -m pip install -e ".\Phân chia\Khang\adas-geodepth" --no-deps
```
Linux/WSL: `bash "Phân chia/Integration_Triet_Khang/machine/run_machine.sh" --setup-only --author <Tên>` rồi 2 lệnh `pip install -e`
tương tự. Không cài package tay / không đổi version (gate ENV kiểm).

Biến môi trường (mẫu đầy đủ: `Phân chia/Khang/adas-geodepth/.env.example`; không có đường dẫn cứng trong code):
```bash
export HANDOFF_MODELS=<zip>/models                 # bắt buộc để chạy pipeline
export KITTI_TRACKING_ROOT=<...>/KITTI/Tracking    # chỉ cần cho --seq (demo KITTI)
export HF_HOME=<ổ lớn>/hf                           # cache Depth Anything V2 (~100 MB, tự tải lần đầu từ HuggingFace)
export GEODEPTH_OUTPUTS=<ổ lớn>/geodepth_outputs    # nơi ghi kết quả (mặc định adas-geodepth/outputs, git-ignored)
export PYTHONUTF8=1                                 # Windows: đường dẫn có chữ "Phân chia"
# Chỉ cho tái lập nghiên cứu: KITTI_OBJECT_ROOT, CARLA_ROOT
```
`HANDOFF_ROOT` không cần set khi chạy trong repo này (mặc định = gốc repo).

## 4. Kiểm khởi động (bắt buộc, dán output)
```bash
cd "Phân chia/Khang/adas-geodepth"
HANDOFF_ROOT=../../.. python -m pytest -q          # kỳ vọng: 82 passed
cd "../../Integration_Triet_Khang"
python -m pytest -q -p no:cacheprovider gates/tests khang/tests   # kỳ vọng: 221 passed, 6 skipped (skip do thiếu scipy là bình thường)
```
Khác kỳ vọng → dừng, gửi Khang output + `pip freeze`.

## 5. Chạy pipeline 3 module
Tất cả lệnh chạy trong `Phân chia/Khang/adas-geodepth/`.

**a) Demo KITTI Tracking (tái lập điều kiện đã đo)**
```bash
python scripts/run_parallel.py --seq 0000 --tag demo                     # profile mặc định v1_pkg07, 10 FPS như camera thật
python scripts/render_run.py --run <run dir in ở dòng trên> --images "$KITTI_TRACKING_ROOT/training/image_02/0000"
```
Kết quả trong `<GEODEPTH_OUTPUTS>/<UTC>_par_0000_demo/`:
| File | Nội dung |
|---|---|
| `runtime/parallel/track_frames.jsonl` | object: box, track_id, class, vehicle_type |
| `runtime/parallel/lane_frames.jsonl`, `lane_ground.jsonl` | lane pixel + lane trên mặt đường (m) |
| `runtime/parallel/track_range_risk.jsonl` | **depth/fusion**: cue size/ground/depth, khoảng cách ± σ, Kalman, TTC, quan hệ làn, mức cảnh báo (contract `track_range_risk_v1`) |
| `runtime/parallel/report.json` | latency, `fusion_hook_errors` (phải = 0) |
| `hook/depth_frames.jsonl`, `hook/maps/*.npy` | depth map Depth Anything V2 (DEP-01) |
| `overlay.mp4` | video 3 module: box màu theo mức cảnh báo, nhãn `#id lớp/loại_xe Z±σ m TTC s`, lane ego, panel trạng thái |

**b) Video/ảnh của bạn** — cần camera profile (`contracts/camera_profile_v1.schema.json`). Video điện thoại Galaxy A73 của nhóm:
dùng profile đã hiệu chỉnh trong `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73/<session>.json`.
```bash
python scripts/run_parallel.py --video clip.mp4 --camera <profile.json> --source-fps 30 --tag mycam
python scripts/render_run.py --run <run dir> --video clip.mp4 --fps 30
```
Không có camera profile đúng → khoảng cách theo kích thước vẫn chạy nhưng lane-trên-mặt-đường/ground cue sai; không dùng kết quả để cảnh báo.

**c) Tuỳ chọn**
| Cờ | Ý nghĩa |
|---|---|
| `--profile v22_pkg10` | dùng model gói 10 của Quân (yolov8s @960 + mask + BoT-SORT + corridor); đặt `HANDOFF_MODELS` vào `models/` của gói 10. **Chưa đánh giá** với geodepth |
| `--residual ""` | chỉ dùng prior hình học A (không model B) |
| `--source-fps 0` | xử lý mọi frame (không bỏ frame), nhưng timestamp = thời gian xử lý → **TTC sai**, chỉ dùng để xem |
| cờ khác | chuyển nguyên cho `parallel_perception.py` (vd `--max-frames 50`) |

**Kiểm sau khi chạy:** `report.json` có `fusion_hook_errors: 0`; validate row:
```bash
cd "../../Integration_Triet_Khang/gates" && python -c "import json,sys; from checks import _check_range_risk_rows; rows=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]; print(len(rows), _check_range_risk_rows(rows))" <run>/runtime/parallel/track_range_risk.jsonl
# kỳ vọng: <số row> []
```

## 6. Kết quả mong đợi để đối chiếu (máy Khang, RTX 5060 Ti, PROVISIONAL)
| Kiểm | Kết quả của Khang |
|---|---|
| KITTI 0000, profile v1, 10 FPS, runtime trên nhánh này | `fusion_hook_errors` 0; ~120/154 frame có output (frame 2–40 bị bỏ khi khởi động, xem mục 7); FUS-02 0 lỗi |
| Gate `--role khang` trên bài nộp trong zip | `OVERALL READY {'PASS': 6, 'FAIL': 0, 'PENDING': 0, 'PROVISIONAL': 0}` |
| Khoảng cách end-to-end (box YOLO) KITTI 0018–0020 (ngày test) | AbsRel fused 0.141, size cue 0.108 — `results/tracking/` |
| Khoảng cách trên box GT, test KITTI Object | AbsRel 0.0709 (offline) / 0.0769 (hàm runtime) — `results/eval/`, `results/runtime_parity/` |

Chạy lại gate trên bài nộp trong zip:
```bash
python "Phân chia/Integration_Triet_Khang/gates/gate_handoff.py" --role khang --submission <zip>/submission_khang --out <tmp>/gate.json
```

## 7. Giới hạn đã đo (đọc trước khi tin vào cảnh báo)
- **Bỏ frame lúc khởi động** trên runtime v2.2 của nhánh: KITTI 0000 @10 FPS bỏ ~29 frame khi không có hook (runtime gói 07 cũ: 2),
  hook geodepth thêm ~7. Toàn bộ nằm ở ~4 s đầu → video demo có chữ "frame dropped". Đã báo Quân.
- **TTC/cảnh báo còn yếu**: TTC MAE ~3 s, P/R cảnh báo 0.18/0.19 (proxy GT) — mọi `risk.presentation` = `OFF`, không dùng để cảnh báo thật.
- **Ground cue** sai khi pitch/độ dốc khác calib (0018–0020: AbsRel 0.76) và làm fused kém hơn size cue; đề xuất tắt khi chưa có
  ước lượng chân trời online.
- Prior `bus`/`motorcycle` từ nuScenes, σ giả định; `bicycle` từ KITTI Cyclist (gồm người lái). Lane chỉ kiểm trên CULane.
- Chưa dùng `two_wheelers`, `corridor`, mask của handoff v2.1/v2.2 (việc của v2).
- Latency/FPS đo trên RTX 5060 Ti → PROVISIONAL (yêu cầu chính thức đo trên RTX 4060).

## 8. Luật (bắt buộc với agent)
- Không sửa: `src/adas_baselines/contracts*.py`, `pipeline.py`, `Phân chia/Integration_Triet_Khang/{protocol,contracts,quan_provides}/*`,
  `runtime/lane_runtime.py`, weights/ONNX. Cần đổi → báo Quân/Khang.
- Không commit weights (`*.pt`, `*.onnx`), depth map (`*.npy`), video, dataset, `outputs/`, `.venv`. Không đưa ảnh dataset ra ngoài.
- Không mở lại split test của nghiên cứu để chọn model (`results/TEST_OPENED.json`); thử nghiệm mới chấm trên val.
- Không ghi đè run cũ (runner tạo thư mục mới mỗi lần), không force-push, chỉ commit lên nhánh này hoặc nhánh con `khang/<việc>`.
- Không báo "xong" khi chưa chạy mục 4 và kiểm của mục 5.

## 9. Tái lập nghiên cứu (tuỳ chọn, cần KITTI Object)
Theo thứ tự lệnh trong `Phân chia/Khang/adas-geodepth/reports/geodepth_report.md` §11 (prepare → classify → priors → evaluate val →
test → export → runtime → gate → video). Ghi chú quy trình và mọi quyết định: `reports/logs/research_log.md`, `reports/logs/execution_ledger.md`.
