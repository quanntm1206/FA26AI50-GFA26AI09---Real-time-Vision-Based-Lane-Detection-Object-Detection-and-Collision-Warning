# Setup môi trường cho Khang — Metric Depth, TTC và CARLA

Tài liệu này đi từ máy Windows mới đến khi chạy được notebook Depth/TTC. Làm theo đúng thứ tự và dừng ngay tại bước đầu tiên bị lỗi; không bỏ qua GPU/data/checkpoint validation.

## 0. Kiến trúc môi trường

Không cài tất cả model vào một environment.

| Environment | Chạy ở đâu | Dùng cho | Trạng thái để bắt đầu |
|---|---|---|---|
| `adas-depth` | WSL2 | Shared package, KITTI evaluator, TTC và Depth Anything V2 Metric | `READY TEMPLATE` |
| `adas-metric3d` | WSL2 | Metric3D | `COMPATIBILITY PENDING` |
| `adas-unidepth` | WSL2 | UniDepth | `COMPATIBILITY PENDING` |
| `adas-carla` | Windows | CARLA client/recorder | `DEFERRED` đến sau Depth/TTC smoke |

RTX 5060 Ti dùng PyTorch CUDA 12.8 trong các WSL environments. Không cài Linux NVIDIA driver bên trong WSL và không cho official requirements tự hạ `torch`, `torchvision` hoặc CUDA runtime.

Nguồn chính thức:

- [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [VS Code WSL documentation](https://code.visualstudio.com/docs/remote/wsl)
- [PyTorch installation](https://pytorch.org/get-started/locally/)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [Metric3D](https://github.com/YvanYin/Metric3D)
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth)

## 1. Chuẩn bị Windows và WSL2

### 1.1 PowerShell — kiểm tra GPU và WSL

Mở PowerShell:

```powershell
nvidia-smi
wsl --status
wsl --list --verbose
```

Điều kiện đạt:

- `nvidia-smi` thấy `NVIDIA GeForce RTX 5060 Ti` và khoảng 16 GB VRAM.
- Distro Linux chạy bằng WSL version `2`.
- Windows NVIDIA driver đã được cập nhật.

Nếu chưa có WSL:

```powershell
wsl --install -d Ubuntu
```

Khởi động lại Windows nếu được yêu cầu. Không chạy `apt install nvidia-driver-*` trong WSL.

### 1.2 VS Code

Cài ba extensions của Microsoft:

1. `WSL`
2. `Python`
3. `Jupyter`

Nhấn `Ctrl+Shift+P` → `WSL: Connect to WSL using Distro...` → chọn distro vừa cài. Góc trái dưới VS Code phải hiện `WSL: <distro>` trước khi mở notebook.

### 1.3 WSL — kiểm tra GPU passthrough

Trong terminal WSL:

```bash
nvidia-smi
uname -a
```

Nếu `nvidia-smi` không chạy trong WSL thì dừng tại đây và sửa Windows driver/WSL trước. Không tiếp tục bằng CPU vì runtime đó không đại diện cho benchmark.

## 2. Cài Miniforge trong WSL

Nếu `conda --version` chưa chạy:

```bash
curl -L -o /tmp/Miniforge3.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/Miniforge3.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda init bash
```

Đóng/mở lại terminal WSL rồi kiểm tra:

```bash
conda --version
```

## 3. Mở source bundle đúng cách

Trong WSL, ổ `D:` tương ứng `/mnt/d`, ổ `E:` tương ứng `/mnt/e`.

```bash
export PROJECT_ROOT="/mnt/<drive>/<project-folder>"
export KHANG_ROOT="$PROJECT_ROOT/Phân chia/Khang"
test -f "$KHANG_ROOT/pyproject.toml"
cd "$KHANG_ROOT"
code .
```

Không mở notebook bằng VS Code Windows rồi chọn Python Windows. Toàn bộ Depth/TTC model work phải mở qua `WSL: <distro>`.

## 4. Chuẩn bị dataset

Khang cần đúng hai packages:

- `03_KHANG_DEPTH_TTC`
- `00_SHARED_INTEGRATION`

Không tải `_SEALED_TEST_DO_NOT_UPLOAD` và không tự resplit data.

### 4.1 PowerShell — verify hai packages

```powershell
$UploadRoot = 'D:\FA26AI71\upload_packages'
$KhangPackage = Join-Path $UploadRoot '03_KHANG_DEPTH_TTC'
$SharedPackage = Join-Path $UploadRoot '00_SHARED_INTEGRATION'
$MergedData = 'D:\FA26AI71\data-khang'

python "$KhangPackage\verify_data.py" --root $KhangPackage
python "$SharedPackage\verify_data.py" --root $SharedPackage

python "$UploadRoot\prepare_member_view.py" `
  --package-root $KhangPackage `
  --package-root $SharedPackage `
  --output $MergedData

$env:ADAS_DATA_ROOT = $MergedData
```

Thêm `--full` cho `verify_data.py` khi cần kiểm tra toàn bộ SHA-256. Không sửa trực tiếp image, depth mask, label hoặc manifest trong package.

### 4.2 WSL — đặt data/checkpoint roots

Thay đường dẫn cho đúng ổ đĩa trên máy Khang:

```bash
export ADAS_DATA_ROOT="/mnt/d/FA26AI71/data-khang"
export ADAS_CHECKPOINT_ROOT="/mnt/d/FA26AI71/checkpoints"

test -d "$ADAS_DATA_ROOT/canonical/KITTI/Depth"
test -d "$ADAS_DATA_ROOT/canonical/KITTI/Object"
test -d "$ADAS_DATA_ROOT/canonical/KITTI/Tracking"
test -d "$ADAS_DATA_ROOT/canonical/CCD"
test -d "$ADAS_DATA_ROOT/canonical/Integration"
```

KITTI Depth hiện là **evaluation-only**: 0 training pairs, 1.000 labeled validation và 500 unlabeled test. Chỉ benchmark official pretrained checkpoints; không ghi trong report rằng model đã được train/fine-tune trên KITTI Depth.

Shared Integration hiện có thể chưa có `timestamp_seconds`. Không báo TTC theo giây cho đến khi `dt_s` và provenance trong `configs/timebase.template.yaml` được khóa.

## 5. Tạo environment chính `adas-depth`

Environment này chạy shared tests, TTC/evaluator và Depth Anything V2 Metric.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
cd "$KHANG_ROOT"
conda env create -f envs/depth.yml
conda activate adas-depth
python -m pip install -e .
python -m ipykernel install --user \
  --name adas-depth \
  --display-name "Python (adas-depth)"
```

GPU gate bắt buộc:

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable: stop setup, do not fall back to CPU")
print("GPU:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
PY
```

Kết quả yêu cầu: `torch 2.11.0+cu128`, CUDA available `True`, GPU là RTX 5060 Ti.

## 6. Official repositories và source pins

Đặt repositories dưới `<PROJECT_ROOT>/external/depth`. Các revision dưới đây là snapshot đã khóa ngày 16/09/2026; không dùng `git pull` giữa experiment runs.

```bash
mkdir -p "$PROJECT_ROOT/external/depth"

if [ ! -d "$PROJECT_ROOT/external/depth/depth-anything-v2/.git" ]; then
  git clone https://github.com/DepthAnything/Depth-Anything-V2.git \
    "$PROJECT_ROOT/external/depth/depth-anything-v2"
fi
git -C "$PROJECT_ROOT/external/depth/depth-anything-v2" \
  checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf

if [ ! -d "$PROJECT_ROOT/external/depth/metric3d/.git" ]; then
  git clone https://github.com/YvanYin/Metric3D.git \
    "$PROJECT_ROOT/external/depth/metric3d"
fi
git -C "$PROJECT_ROOT/external/depth/metric3d" \
  checkout eb5b6fac0dc155e4e52f576e304fbf11655ff339

if [ ! -d "$PROJECT_ROOT/external/depth/unidepth/.git" ]; then
  git clone https://github.com/lpiccinelli-eth/UniDepth.git \
    "$PROJECT_ROOT/external/depth/unidepth"
fi
git -C "$PROJECT_ROOT/external/depth/unidepth" \
  checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
```

Nếu folder đã tồn tại, không clone đè. Chỉ kiểm tra:

```bash
git -C "$PROJECT_ROOT/external/depth/depth-anything-v2" rev-parse HEAD
git -C "$PROJECT_ROOT/external/depth/metric3d" rev-parse HEAD
git -C "$PROJECT_ROOT/external/depth/unidepth" rev-parse HEAD
```

## 7. Checkpoint policy

Checkpoint phải tải thủ công từ official release/model links, đặt trong `$ADAS_CHECKPOINT_ROOT/depth` và ghi SHA-256. Không dùng notebook/Kaggle code tự tải checkpoint lúc inference.

```bash
mkdir -p "$ADAS_CHECKPOINT_ROOT/depth"
sha256sum "$ADAS_CHECKPOINT_ROOT"/depth/*
```

Checkpoint Depth Anything V2 hiện dùng cho reference smoke:

```text
depth_anything_v2_metric_vkitti_vits.pth
```

Với Metric3D và UniDepth, giữ nguyên official filename đến khi adapter/config được pin. Mỗi checkpoint phải có: download URL, paper/model variant, license, SHA-256 và ngày xác minh.

## 8. Depth Anything V2 smoke

```bash
conda activate adas-depth
export DAV2_ROOT="$PROJECT_ROOT/external/depth/depth-anything-v2"
export DAV2_CHECKPOINT="$ADAS_CHECKPOINT_ROOT/depth/depth_anything_v2_metric_vkitti_vits.pth"
export SMOKE_IMAGE="$(find "$ADAS_DATA_ROOT/canonical/Integration/dev" \
  -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | head -n 1)"

test -f "$DAV2_CHECKPOINT"
test -n "$SMOKE_IMAGE"

cd "$DAV2_ROOT/metric_depth"
python run.py \
  --encoder vits \
  --max-depth 80 \
  --load-from "$DAV2_CHECKPOINT" \
  --img-path "$SMOKE_IMAGE" \
  --outdir "$KHANG_ROOT/artifacts/smoke/depth_anything_v2" \
  --save-numpy \
  --pred-only
```

Chỉ đánh dấu Depth Anything V2 `READY` nếu output `.png` và `_raw_depth_meter.npy` được tạo, không có CUDA error và giá trị raw depth hữu hạn/dương.

## 9. Metric3D isolated environment

Official Metric3D `requirements_v2.txt` pin `torch==2.0.1`, `torchvision==0.15.2` và `xformers==0.0.21`. Không chạy nguyên file đó trên RTX 5060 Ti.

```bash
cd "$KHANG_ROOT"
conda env create -f envs/metric3d.yml
conda activate adas-metric3d
python -m pip install -e .
python -m ipykernel install --user \
  --name adas-metric3d \
  --display-name "Python (adas-metric3d)"
```

Không cài `mmcv` hoặc `xformers` bằng lệnh làm thay đổi pinned Torch. Trước và sau mọi cài đặt thêm, chạy:

```bash
python -m pip freeze > /tmp/metric3d-before.txt
python -m pip install --dry-run mmcv xformers
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Metric3D giữ trạng thái **COMPATIBILITY PENDING** cho đến khi:

1. Modern `mmcv/xformers` build được xác minh không downgrade Torch.
2. Official ViT-Small checkpoint được tải thủ công và hash.
3. Một real-image inference chạy trên GPU, xuất metric-depth artifact.

Không âm thầm chuyển sang CPU và không báo Metric3D `READY` chỉ vì imports pass.

## 10. UniDepth isolated environment

```bash
cd "$KHANG_ROOT"
conda env create -f envs/unidepth.yml
conda activate adas-unidepth
python -m pip install -e .
python -m pip install -e "$PROJECT_ROOT/external/depth/unidepth" --no-deps
python -m ipykernel install --user \
  --name adas-unidepth \
  --display-name "Python (adas-unidepth)"
```

UniDepth upstream liệt kê `xformers`; wheel không khớp Torch/CUDA có thể gây `device kernel image is invalid` hoặc thay Torch. Trước khi cài:

```bash
python -m pip install --dry-run xformers
```

Nếu dry-run muốn thay `torch==2.11.0+cu128`, không tiếp tục. UniDepth giữ trạng thái **COMPATIBILITY PENDING** cho đến khi local checkpoint, camera/intrinsics handling và one-image GPU inference đều pass.

Sau khi tạo các environments, xác minh Python/Torch/CUDA/GPU riêng từng env:

```bash
for env_name in adas-depth adas-metric3d adas-unidepth; do
  echo "===== $env_name ====="
  conda run -n "$env_name" python -c \
    "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
done
```

## 11. Chạy tests và notebook

Shared code validation chạy trong `adas-depth`:

```bash
conda activate adas-depth
cd "$KHANG_ROOT"
python -m pytest tests/depth -q
bash scripts/verify.sh
```

Trong VS Code WSL:

1. Mở `notebooks/03_depth_ttc_baselines.ipynb`.
2. Chọn `Select Another Kernel` → `Jupyter Kernel` → `Python (adas-depth)`.
3. Chạy `Restart Kernel and Run All Cells`.
4. Giữ `SMOKE_MODE = True` cho đến khi source revision/checkpoint/command được pin.

Notebook smoke chỉ xác nhận shared logic và contract. Nó không chứng minh Metric3D/UniDepth inference đã sẵn sàng.

## 12. CARLA — setup sau

CARLA chạy phía Windows, không cài chung vào WSL model environments. Chỉ tạo environment sau khi Depth Anything V2, shared tests và notebook smoke đã pass:

```powershell
conda env create -f .\envs\carla-windows.yml
conda activate adas-carla
python -m pip install -e .
```

CARLA simulator và Python client phải cùng version. Chưa khóa simulator version thì giữ CARLA ở trạng thái `DEFERRED`; việc này không chặn KITTI Depth/TTC benchmarks.

## 13. Troubleshooting

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Kernel picker chỉ hiện `windows-x86_64` | VS Code đang mở ở Windows | `Ctrl+Shift+P` → `WSL: Reopen Folder in WSL` |
| Không thấy kernel | Chưa register `ipykernel` | Activate env rồi chạy `python -m ipykernel install --user ...` |
| `torch.cuda.is_available()` là `False` | Driver/WSL hoặc Torch wheel sai | Sửa GPU gate; không chạy benchmark bằng CPU |
| `no kernel image is available` | Torch/CUDA quá cũ cho RTX 5060 Ti | Xóa env lỗi và tạo lại từ YAML CUDA 12.8 |
| Torch bị đổi version sau `pip install` | Upstream dependency resolver downgrade | Khôi phục env; dùng `--dry-run` và `--no-deps` |
| `xformers`/`mmcv` build lỗi | Không có wheel phù hợp Torch/CUDA | Giữ model `COMPATIBILITY PENDING`; không ép cài bản cũ |
| Thiếu checkpoint | Chưa tải manual hoặc sai root | Kiểm tra `$ADAS_CHECKPOINT_ROOT/depth` và SHA-256 |
| KITTI unmatched samples | Package thiếu/hỏng hoặc root sai | Chạy lại `verify_data.py`; không tự xóa sample |
| TTC không có đơn vị giây | Chưa khóa `dt_s` | Không báo TTC seconds trước khi có provenance |

## 14. Definition of Ready

Máy Khang chỉ được xem là sẵn sàng khi:

- WSL thấy RTX 5060 Ti và Torch CUDA 12.8.
- `03_KHANG_DEPTH_TTC` và `00_SHARED_INTEGRATION` verify pass rồi merge thành một `ADAS_DATA_ROOT`.
- `adas-depth` chạy tests, notebook smoke và Depth Anything V2 real-image inference.
- Mỗi model-specific environment có kernel riêng và không thay Torch base.
- Metric3D/UniDepth chỉ chuyển từ `COMPATIBILITY PENDING` sang `READY` sau real-image GPU inference.
- Không có dataset/checkpoint auto-download trong notebook hoặc experiment command.
- CARLA oracle/predicted artifacts luôn tách biệt khi phase CARLA bắt đầu.
