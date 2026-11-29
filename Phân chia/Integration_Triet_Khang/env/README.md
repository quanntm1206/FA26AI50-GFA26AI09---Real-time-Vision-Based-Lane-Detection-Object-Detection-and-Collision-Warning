# Môi trường dùng chung (Triết + Khang)

Thống nhất một môi trường để model của Triết chạy chung tiến trình với depth của Khang và lane của Quân. Các pin lấy từ run đã đo thật (`object_rv2`, `Phân chia/Khang/envs/depth.yml`), không đặt mới.

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Python | 3.11 | `Phân chia/Khang/envs/depth.yml` |
| PyTorch | `torch==2.11.0`, `torchvision==0.26.0` bản **cu128** | Khang env, lane runs, `D:\Object RV2\verification` |
| Ultralytics | `==8.4.171` (v10/v11/v8, det + seg) | `object_rv2/common/requirements.txt` |
| ONNX Runtime | `onnxruntime-gpu[cuda,cudnn]>=1.30` | như trên; gọi `onnxruntime.preload_dlls()` trước khi tạo session |
| transformers | `>=4.56` (Depth Anything V2 qua HF) | như trên |

**Thay thế** các file cũ pin `pytorch-cuda=12.1` (`Phân chia/Triết/envs/detection.yml`, `depth.yml`) — không dùng cho gói này.

## Cài (Windows PowerShell hoặc WSL/Linux)
```bash
python3.11 -m venv .venv            # Windows: py -3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r env/requirements-integration.txt
python gates/gate_env.py --out <run_id>/env/gate_env.json
```
`gate_env.py` phải ra `ENV PASS`. Lỗi hay gặp:
- `onnxruntime_cuda_ep_real FAIL` với providers `['CPUExecutionProvider']`: thiếu CUDA/cuDNN DLL → cài đúng extra `[cuda,cudnn]`, gọi `preload_dlls()`; ORT **im lặng** rơi về CPU nếu không kiểm.
- `torch_cu128_cuda FAIL`: đang dùng bản CPU hoặc cu121 → cài lại từ index cu128.

## Điều kiện máy (kiểm tự động bằng `machine/preflight.py`, runner chạy bước này đầu tiên)
| Thành phần | Yêu cầu | Cài |
|---|---|---|
| GPU / VRAM | NVIDIA, ≥ 8 GB | — |
| Driver | ≥ 570.65 (Windows) / ≥ 570.26 (Linux), tối thiểu cho CUDA 12.8 ([NVIDIA CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)) | nvidia.com/drivers |
| Python | 3.11 | `winget install -e --id Python.Python.3.11` · `sudo apt install python3.11 python3.11-venv` |
| Git | bất kỳ | `winget install -e --id Git.Git` · `sudo apt install git` |
| Ổ đĩa | ≥ 30 / 36 / 40 GB (máy yếu / vừa / mạnh) tại work dir | — |
| Mạng | pypi.org, download.pytorch.org, github.com | — |

Đã kiểm 2026-10-03: wheel `torch-2.11.0+cu128` có bản `cp311` cho `win_amd64` và `manylinux_2_28_x86_64` trên index cu128; winget có `Python.Python.3.11` (3.11.9) và `Git.Git`.
Windows: `import torch` báo thiếu DLL → cài Microsoft Visual C++ Redistributable (x64). PowerShell chặn script → `Set-ExecutionPolicy -Scope Process Bypass`.

## Máy đo
- Train/dev: GPU NVIDIA ≥ 8 GB bất kỳ (kết quả runtime = PROVISIONAL).
- Runtime cuối (RT-01, INT-01): **RTX 4060 laptop**, một lần đo chung cho mọi model (theo `object_rv2` latency_rule).
