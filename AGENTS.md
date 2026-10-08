# AGENTS.md — nhánh gốc phần Object (object/machines-light-medium-heavy-20261003)

Nhánh này chứa code + gate dùng chung, **không** train model nào (`Phân chia/Integration_Triet_Khang/machine/THIS_MACHINE.json` có `machine: null`).
Mỗi máy phải checkout **đúng nhánh của máy đó**:

| Nhánh | Máy | Train |
|---|---|---|
| `object/machine-1-light-yolov10s` | YẾU (weakest GPU, >= 8 GB VRAM) | yolov10s, yolo11s-cls-car, yolo11s-cls-truck |
| `object/machine-2-medium-yolo11s` | VỪA (mid GPU, >= 8 GB VRAM) | yolo11s, yolo11s-seg |
| `object/machine-3-heavy-yolov8s` | MẠNH (strongest GPU) | yolov8s, yolov8s-seg |

Việc của agent trên nhánh này: chỉ sửa code/tài liệu dùng chung nếu người dùng yêu cầu, chạy `python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"`, không chạy train.
Sửa code dùng chung: commit ở nhánh này rồi **merge** sang 3 nhánh máy (không force-push), chạy lại `machine/make_branch_files.py` trên từng nhánh máy.
Đọc trước: `Phân chia/Integration_Triet_Khang/README.md`, `Phân chia/Integration_Triet_Khang/REQUIREMENTS.md`.

## Máy đo chung (RTX 4060 laptop) — chạy từ nhánh này
1. `run_machine.ps1 -SetupOnly -DetZip <bdd100k_det_yolo_v2.zip> -Author <tên>` (Linux: `run_machine.sh --setup-only --det-zip ... --author ...`) → venv + `ENV PASS` + giải nén dataset.
2. Gom 5 checkpoint: mỗi model một `result_<model>_seed17.json` và `best.pt` đặt tại `<dir>/runs/<model>_seed17/weights/best.pt`.
3. Latency (RT-01): `<venv python> object_rv2/common/benchmark_latency.py --results <dir> --data ~/adas_object_work/datasets/bdd100k_det_yolo/data.yaml --out latency.json` → đặt vào bài nộp Triết `latency/latency.json`.
4. Chạy song song (INT-01/02): `object_rv2/parallel_pipeline/parallel_runner.py` cấu hình D (`--every depth_da2_small=3`), cần object backend xuất `track_frame_v1` và fusion của Khang.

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

## Luật bắt buộc (không được vi phạm)
- Không sửa `src/adas_baselines/contracts.py`, `pipeline.py`, class order, evaluator, `Phân chia/Integration_Triet_Khang/protocol/*.json`, `Phân chia/Integration_Triet_Khang/contracts/*`. Cần đổi thì báo Quân.
- Không đổi hyperparameter. Chỉ được override `batch` khi OOM (runner tự ghi lại) và `workers`.
- Không dùng BDD100K test hoặc sealed integration test. Không ghi đè `result_*.json` đã xong. Không xoá run cũ.
- Chạy lại đúng lệnh cũ nếu bị ngắt: runner tự resume từ `last.pt`.
- Không bao giờ báo "xong" khi gate chưa chạy. Phải dán dòng `OVERALL ...` của gate report vào báo cáo.
- Dataset zip (vài GB) **không có trong git**: phải copy `*.zip` **kèm** `*.zip.sha256.json` vào máy.
- Không commit dataset, `.venv`, `best.pt`, thư mục `adas_object_work` vào git.
