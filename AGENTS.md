# AGENTS.md — máy YẾU (weakest GPU, >= 8 GB VRAM) · `machine_1_light` · nhánh `object/machine-1-light-yolov10s`

**Nhiệm vụ của nhánh này:** train và nộp đúng các model **yolov10s, yolo11s-cls-car, yolo11s-cls-truck** của phần Object (dự án ADAS FA26AI71). Không train model khác.
Model được runner tự chọn từ `Phân chia/Integration_Triet_Khang/machine/THIS_MACHINE.json` (= `machine_1_light`) → `Phân chia/Integration_Triet_Khang/protocol/machine_assignment_v1.json`.

## 0. Điều kiện máy — kiểm bằng preflight trước khi làm gì khác
Chạy: `python "Phân chia/Integration_Triet_Khang/machine/preflight.py" --work-dir ~/adas_object_work --det-zip <bdd100k_det_yolo_v2.zip> [--seg-zip <...>] [--kitti <...>]`
(runner cũng tự chạy bước này). Mỗi dòng FAIL có hướng dẫn sửa. **Hỏi người dùng trước khi cài phần mềm hệ thống** (driver, Python, Git).

| Thành phần | Yêu cầu | Cài thế nào |
|---|---|---|
| GPU | NVIDIA, VRAM ≥ 8 GB | — |
| Driver NVIDIA | ≥ 570.65 (Windows) / ≥ 570.26 (Linux) — tối thiểu cho CUDA 12.8 theo NVIDIA CUDA release notes | nvidia.com/drivers, khởi động lại máy |
| Python | **3.11** (đúng 3.11; venv do runner tạo) | Windows: `winget install -e --id Python.Python.3.11` · Ubuntu: `sudo apt install python3.11 python3.11-venv` (không có thì deadsnakes PPA / pyenv) |
| Git | bất kỳ | Windows: `winget install -e --id Git.Git` · Ubuntu: `sudo apt install git` |
| Ổ đĩa trống tại work dir | yếu ≥ 30 GB · vừa ≥ 36 GB · mạnh ≥ 40 GB | work dir mặc định `~/adas_object_work` (ngoài repo, tránh lỗi đường dẫn dài Windows) |
| Mạng | pypi.org, download.pytorch.org, github.com (Ultralytics tải weight COCO chính thức lần đầu) | — |
| PowerShell (Windows) | cho phép chạy script | `Set-ExecutionPolicy -Scope Process Bypass` (chỉ phiên hiện tại) |

**Package Python** (runner tự cài vào venv, KHÔNG cài tay, KHÔNG đổi version) — nguồn: `Phân chia/Integration_Triet_Khang/env/requirements-integration.txt`:
`torch==2.11.0` + `torchvision==0.26.0` (index `https://download.pytorch.org/whl/cu128`), `ultralytics==8.4.171`, `onnx>=1.16`,
`onnxruntime-gpu[cuda,cudnn]>=1.30`, `transformers>=4.56`, `numpy>=1.26`, `opencv-python>=4.8`, `pillow>=10`, `pandas>=2.0`,
`matplotlib>=3.8`, `pyyaml>=6`, `pytest>=8`, `scipy>=1.11`. Môi trường đạt khi `gates/gate_env.py` in `ENV PASS`.
Lỗi `import torch` báo thiếu DLL trên Windows → cài "Microsoft Visual C++ Redistributable" (x64) rồi chạy lại.

**Data ở đâu (máy Quân hay Google Drive folder `ADAS`)**: đọc `DATA_LOCATIONS.md` — local `E:\Đồ án\data\DATA_LOCATIONS.md`, bản sao trên Drive `ADAS/DATA_LOCATIONS.md` (https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB). Sau mỗi lần upload / tải data về / xoá bản local trên máy Quân: chạy `python "E:\Đồ án\data\tools\update_data_locations.py"`.
**Dữ liệu (không có trong git, copy tay, luôn kèm file `.sha256.json`):**
- `bdd100k_det_yolo_v2.zip` (~4.7 GB) + `bdd100k_det_yolo_v2.zip.sha256.json` — mọi máy. **KHÔNG dùng `bdd100k_det_yolo_v1.zip`**: v1 không có box pedestrian/motorcycle/bicycle (registry ghi INVALID, `setup_pack.py` từ chối, gate DET-01 FAIL mọi kết quả train trên v1). Đã train trên v1 → đổi tên thư mục work cũ (không xoá) rồi chạy lại.
- `bdd100k_insseg_yolo_v1.zip` + `.sha256.json` — máy vừa/mạnh, 1.06 GB, đã build 2026-10-03 (sha `a9e75056…62bf`, mask dẫn xuất từ semantic map chính thức) (`Phân chia/Integration_Triet_Khang/dataset/BDD100K_INSSEG.md`).
- `car_type_cls_v2.zip` + `truck_type_cls_v2.zip` (+ `.sha256.json`) — máy yếu (2 classifier loại xe, VTC-01; `Phân chia/Integration_Triet_Khang/dataset/VEHICLE_TYPE.md`). `vehicle_type_cls_v1.zip` đã bị thay (học theo miền ảnh). Chưa có pack → runner bỏ qua classifier, VTC-01 = PENDING.
- KITTI Tracking (`00_SHARED_INTEGRATION.zip` → `canonical/KITTI/Tracking`, chỉ cần `training/`) — máy mạnh; TRK-01 theo tracking_protocol_v2 (yolov8s detect, imgsz 960, BoT-SORT, report_split -> tracking_v2_<machine>).

## Agent làm theo thứ tự
1. Xác nhận nhánh: `git branch --show-current` phải là `object/machine-1-light-yolov10s`. Sai → dừng, báo người dùng.
2. Hỏi người dùng đường dẫn `bdd100k_det_yolo_v2.zip` (+ `.zip.sha256.json` cạnh nó) và `car_type_cls_v2.zip` + `truck_type_cls_v2.zip`. Không tự tải dataset.
3. Chạy **một lệnh** (tạo venv Python 3.11, cài torch 2.11.0 cu128 + `ultralytics==8.4.171`, kiểm môi trường, kiểm sha dataset, smoke, train, đóng gói, chạy gate):
   - Windows PowerShell:
     ```powershell
     & ".\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1" -DetZip "D:\data\bdd100k_det_yolo_v2.zip" -VtCarZip "D:\data\car_type_cls_v2.zip" -VtTruckZip "D:\data\truck_type_cls_v2.zip" -Author "<tên>"
     ```
   - Linux/WSL:
     ```bash
     bash "Phân chia/Integration_Triet_Khang/machine/run_machine.sh" --det-zip /data/bdd100k_det_yolo_v2.zip --vt-car-zip /data/car_type_cls_v2.zip --vt-truck-zip /data/truck_type_cls_v2.zip --author "<tên>"
     ```
   Thêm `-Batch 8` / `--batch 8` **chỉ khi** báo OOM. Bị ngắt → chạy lại y nguyên lệnh.
4. Máy này không train segmentation (YOLOv10 không có bản `-seg` chính thức).
4c. Máy yếu: `-VtCarZip`/`-VtTruckZip` (`--vt-car-zip`/`--vt-truck-zip`) train thêm 2 classifier loại thân xe `yolo11s-cls-car` + `yolo11s-cls-truck` (VTC-01, protocol/vehicle_type_protocol_v1.json, dataset/VEHICLE_TYPE.md) sau yolov10s; thiếu pack → bỏ qua, VTC-01 PENDING. Chạy lại cùng lệnh khi có pack: yolov10s đã xong sẽ được bỏ qua.
5. Kết thúc: runner in đường dẫn `~/adas_object_work/handoff_machine_1_light_<thời gian>` và `...gate_report.json`. Báo người dùng: dòng `OVERALL`, trạng thái từng REQ, mAP50-95 từng model, đường dẫn các `best.pt` (trong `manifest.json → external_files`).
6. Gửi thư mục `handoff_machine_1_light_*` + các `best.pt` cho Triết. Triết gộp 3 máy bằng `Phân chia/Integration_Triet_Khang/machine/submission_tools.py merge`.

## Gate phải đạt trên máy này
`python "Phân chia/Integration_Triet_Khang/gates/gate_handoff.py" --role machine_1_light --submission <handoff folder>` → mong đợi `READY`: ART-01, ENV-01, DET-01, DET-02, VTC-01.
- `ENV-01` FAIL → đọc `Phân chia/Integration_Triet_Khang/env/README.md` (thường do ONNX Runtime rơi về CPU, hoặc torch không phải cu128).
- Runtime cuối (RT-01, INT-*) **không** đo ở máy này — chỉ đo trên RTX 4060 laptop.

## Ghi chú máy này
detection only (YOLOv10 has no official -seg); the object_rv2 runner also trains yolov10n first as a quick check - n results are not gated; also trains the vehicle-type classifiers yolo11s-cls-car / -truck (VTC-01, protocol/vehicle_type_protocol_v1.json)

## Luật bắt buộc (không được vi phạm)
- Không sửa `src/adas_baselines/contracts.py`, `pipeline.py`, class order, evaluator, `Phân chia/Integration_Triet_Khang/protocol/*.json`, `Phân chia/Integration_Triet_Khang/contracts/*`. Cần đổi thì báo Quân.
- Không đổi hyperparameter. Chỉ được override `batch` khi OOM (runner tự ghi lại) và `workers`.
- Không dùng BDD100K test hoặc sealed integration test. Không ghi đè `result_*.json` đã xong. Không xoá run cũ.
- Chạy lại đúng lệnh cũ nếu bị ngắt: runner tự resume từ `last.pt`.
- Không bao giờ báo "xong" khi gate chưa chạy. Phải dán dòng `OVERALL ...` của gate report vào báo cáo.
- Dataset zip (vài GB) **không có trong git**: phải copy `*.zip` **kèm** `*.zip.sha256.json` vào máy.
- Không commit dataset, `.venv`, `best.pt`, thư mục `adas_object_work` vào git.

Tài liệu đầy đủ: `Phân chia/Integration_Triet_Khang/README.md`, `Phân chia/Integration_Triet_Khang/REQUIREMENTS.md`, `Phân chia/Integration_Triet_Khang/interfaces/INTERFACES.md`.
