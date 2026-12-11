# Runbook từ máy trắng đến bàn giao hoàn chỉnh - phần Triết

> **Đối tượng:** coding/research agent vận hành trên một máy Windows 11 mới, có NVIDIA GeForce RTX 4060, quyền administrator và Internet.
>
> **Mục tiêu:** dựng môi trường tái lập được, hoàn thành nghiên cứu YOLOv10n/s/m + ByteTrack, chạy full ADAS pipeline, tạo đầy đủ bằng chứng và bàn giao để một người khác có thể clean-rerun.
>
> **Source repository (private):** `https://github.com/quanntm1206/FA26AI71-vision-adas`
>
> **Superseded (2026-12-10):** this guide predates the final repository. The code now lives in the public repository
> https://github.com/quanntm1206/FA26AI50-GFA26AI09---Real-time-Vision-Based-Lane-Detection-Object-Detection-and-Collision-Warning;
> the old URL above is kept only as a record.
>
> **Ngày kiểm tra các liên kết setup:** 2026-09-21. Không suy diễn phiên bản "mới nhất" từ tài liệu này; tại thời điểm chạy phải mở lại các URL chính thức ở [Nguồn đã kiểm chứng](#nguồn-đã-kiểm-chứng) nếu installer hoặc CLI thay đổi.

---

## 0. Cách sử dụng runbook này

Thực hiện đúng thứ tự các phase. Mỗi phase chỉ được đánh dấu `PASS` khi đạt đủ **success gate** của phase đó. Không bỏ qua lỗi rồi tiếp tục training.

| Phase | Kết quả bắt buộc |
|---|---|
| A | Windows, driver, WSL2 và GPU preflight đạt |
| B | Ubuntu/WSL, Miniforge và GitHub authentication hoạt động |
| C | Clone đúng private repository, tạo branch làm việc |
| D | Hai data package được full-hash verify và tạo `ADAS_DATA_ROOT` |
| E | Environment detection cài được, PyTorch nhận CUDA, repo tests pass |
| F | Official source/checkpoint có revision, URL và SHA-256 |
| G | Contract/notebook/reference smoke pass trước training |
| H | Training/evaluation wrappers và artifact contract sẵn sàng |
| I | YOLOv10n/s/m screening hoàn chỉnh và shortlist được khóa |
| J | Confirmation 3 seeds cho hai ứng viên hoàn chỉnh |
| K | ByteTrack evaluation/ablation tách khỏi detector metrics |
| L | Full pipeline replay, benchmark RTX 4060 và failure analysis hoàn chỉnh |
| M | Clean rerun, report và handoff pass |

### 0.1 Quy ước prompt cho agent

Agent phải hành xử theo các quy tắc sau:

1. Inspect trước khi edit; không đoán CLI, schema, class order hoặc path.
2. Mọi lệnh có quyền admin, reboot, BIOS, driver, xóa file, overwrite data hoặc Git destructive operation đều phải xin xác nhận người dùng.
3. Mỗi lệnh dài phải được ghi vào `command.txt` hoặc script trong repo; không để experiment chỉ tồn tại trong shell history.
4. Không claim `DONE`, `PASS`, `READY` hoặc "model tốt hơn" nếu chưa có output kiểm chứng tương ứng.
5. Nếu tài liệu và code mâu thuẫn, code/config/test đã khóa trong repo là nguồn sự thật; ghi blocker thay vì tự sửa protocol.
6. Không sử dụng paid API/key. Chỉ dùng nguồn chính thức, public repository và package do người dùng bàn giao.

### 0.2 Approval gates

Agent **phải dừng và hỏi** trước khi:

- bật virtualization trong BIOS/UEFI;
- reboot hoặc chạy `wsl --shutdown` khi có process khác đang hoạt động;
- thay NVIDIA driver đang dùng;
- thay đổi Windows power plan;
- xóa/ghi đè Conda environment, data package, checkpoint hoặc artifact run;
- dùng `git reset --hard`, force-push, xóa branch/tag hoặc đổi visibility repository;
- upload data/checkpoint ra ngoài máy;
- thay protected config, split, class mapping, evaluator hoặc contract.

---

## 1. Mục tiêu khoa học và Definition of Done

### 1.1 Research question

Trong cùng BDD100K split, input size, augmentation, effective batch và training budget:

> YOLOv10n, YOLOv10s và YOLOv10m tạo trade-off như thế nào giữa detection accuracy, end-to-end latency, peak VRAM và độ ổn định; detector được chọn ảnh hưởng thế nào tới tracking stability của ByteTrack và full ADAS pipeline?

### 1.2 Full pipeline phải tạo được

```text
Video/Image
  -> frozen UFLD-R18 lane detector
  -> YOLOv10 detector được nghiên cứu
  -> ByteTrack track association
  -> frozen Depth Anything V2 Metric Small
  -> frozen robust temporal TTC/risk
  -> FrameRecord contract v1 + JSONL + summary CSV/JSON + overlay video
```

### 1.3 Thành quả cuối bắt buộc

- YOLOv10n/s/m screening, cùng seed `17`, cùng protocol.
- Hai model shortlist chạy confirmation với seeds `17`, `29`, `43`.
- Detector metrics báo riêng trước khi gắn tracker.
- ByteTrack output có `track_id`; tracking metrics không được trộn với detector mAP.
- Full pipeline sử dụng lane/depth/TTC reference đã đóng băng.
- Accuracy, FPS, p50/p95 latency và peak VRAM đo lại trên chính RTX 4060.
- Có config resolved, command, log, checkpoint hash, dependency snapshot, Git revision, raw metrics, failure cases và limitation.
- Notebook smoke/restart-and-run-all và CLI reproduction đều chạy được.
- Một clean checkout khác có thể tái lập kết quả mà không sửa tay output.

### 1.4 Protected files và invariants

Không tự sửa các file/quy ước sau:

- `src/adas_baselines/contracts.py` và `src/adas_baselines/pipeline.py` trong bundle Triết;
- `src/adas_baselines/detection/bdd100k.py` và `BDD100K_CLASSES`;
- fairness validation trong `src/adas_baselines/detection/config.py`;
- `configs/detection/screening.yaml`, `confirmation.yaml`, `augmentation_profiles.yaml`;
- BDD100K train/validation manifests, split, class order và coordinate conversion;
- official/frozen lane, depth, TTC implementation/config/checkpoint;
- evaluator formulas và output contract.

Nếu cần thay đổi hyperparameter, copy baseline config sang file experiment mới. Bảng kết quả phải giữ cả baseline và proposed config.

### 1.5 Những điều tuyệt đối không được làm

- Không dùng BDD100K test unlabeled để tune hoặc báo local accuracy.
- Không dùng Integration validation để debug từng lỗi nhỏ; debug trên dev, freeze rồi mới chạy validation.
- Không đổi resolution/batch/augmentation/budget riêng cho một YOLO variant rồi so sánh chung.
- Không để Ultralytics tự tải weights không được ghi provenance.
- Không chọn checkpoint bằng test metric.
- Không gọi training loss là detection accuracy.
- Không báo TTC theo giây khi `timestamp_seconds`/`dt_s` chưa được khóa và có provenance.
- Không bịa hoặc nội suy metric/seed bị thiếu; dùng nhãn `compute-limited` nếu thực sự thiếu compute.

---

## 2. Thông tin đã khóa trong repository

### 2.1 Detection protocol

| Phase | Models | Epochs | Patience | Seeds | Image size | Effective batch | Augmentation |
|---|---|---:|---:|---|---:|---:|---|
| Screening | YOLOv10n/s/m | tối đa 50 | 10 | 17 | 640 | 16 | `shared_bdd100k_v1` |
| Confirmation | hai model shortlist | tối đa 100 | 15 | 17, 29, 43 | 640 | 16 | `shared_bdd100k_v1` |

Nguồn trong repo:

- `configs/detection/screening.yaml`
- `configs/detection/confirmation.yaml`
- `configs/detection/augmentation_profiles.yaml`
- `tests/detection/test_config.py`

### 2.2 BDD100K class order

Không đổi thứ tự sau:

```text
0 pedestrian
1 rider
2 car
3 truck
4 bus
5 train
6 motorcycle
7 bicycle
8 traffic light
9 traffic sign
```

### 2.3 Official source revisions đã được dự án kiểm tra

| Component | Repository | Pinned revision | Vai trò |
|---|---|---|---|
| YOLOv10 | `https://github.com/THU-MIG/yolov10.git` | `453c6e38a51e9d1d5a2aa5fb7f1014a711913397` | detection training/inference |
| ByteTrack | `https://github.com/ifzhang/ByteTrack.git` | `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99` | research/reference tracking source |
| UFLD | `https://github.com/cfzd/Ultra-Fast-Lane-Detection.git` | `353df107756b8c03c22c27201e33fc63d84ecfe6` | frozen lane reference |
| Depth Anything V2 | `https://github.com/DepthAnything/Depth-Anything-V2.git` | `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf` | frozen metric-depth reference |

Không tự chuyển sang HEAD mới. Nếu repository redirect hoặc đổi owner, clone URL có thể redirect nhưng revision phải vẫn checkout được.

### 2.4 Data packages do người dùng bàn giao

| Package | Nội dung |
|---|---|
| `01_TRIET_KAGGLE` | BDD100K train 69,863 labeled images, val 10,000 labeled images, `bdd100k.yaml`, inventory và checksums |
| `00_SHARED_INTEGRATION` | Integration dev 5,089 frames, val 1,462 frames, KITTI payload/config và frozen checkpoints dùng chung |

Không nhận hoặc upload `_SEALED_TEST_DO_NOT_UPLOAD` trước final evaluation gate.

---

## 3. Phase A - Windows 11 và phần cứng

### 3.1 Preflight không thay đổi máy

Mở **Windows PowerShell** hiện có bằng quyền thường:

```powershell
$PSVersionTable
Get-ComputerInfo | Select-Object WindowsProductName, WindowsVersion, OsBuildNumber, CsTotalPhysicalMemory
Get-CimInstance Win32_Processor | Select-Object Name, VirtualizationFirmwareEnabled, SecondLevelAddressTranslationExtensions
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM
Get-Volume | Select-Object DriveLetter, FileSystem, SizeRemaining, Size
```

Chạy:

```powershell
nvidia-smi
```

**PASS khi:**

- Windows nhận RTX 4060;
- `nvidia-smi` chạy được;
- virtualization bật;
- ổ chứa WSL/data đủ chỗ cho hai package, environments, checkpoints và tối thiểu 20% headroom sau khi copy;
- RAM hệ thống tối thiểu 16 GiB. Nếu thấp hơn, dừng và báo local full-training không đạt cấu hình vận hành đã khóa.

Không hardcode dung lượng cần thiết. Tính từ package thực nhận:

```powershell
$handoff = Join-Path $env:USERPROFILE 'FA26AI71-handoff'
Get-ChildItem -LiteralPath $handoff -File -Recurse |
  Measure-Object Length -Sum |
  Select-Object Count, Sum
```

### 3.2 Windows Update và NVIDIA driver

1. Cài Windows updates còn thiếu.
2. Chỉ tải NVIDIA Windows driver từ trang chính thức trong phần nguồn.
3. **Không cài Linux NVIDIA display driver bên trong WSL.** WSL sử dụng Windows host driver theo NVIDIA CUDA on WSL guide.
4. Nếu cần reboot, ghi lại process đang chạy và xin approval trước.
5. Sau reboot, chạy lại `nvidia-smi` và lưu output vào handoff log.

### 3.3 Cài PowerShell 7, Git và GitHub CLI

Mở PowerShell bằng **Run as Administrator** sau khi được approval:

```powershell
winget source update
winget install --id Microsoft.PowerShell -e --source winget --accept-source-agreements --accept-package-agreements
winget install --id Git.Git -e --source winget --accept-source-agreements --accept-package-agreements
winget install --id GitHub.cli -e --source winget --accept-source-agreements --accept-package-agreements
```

Đóng terminal, mở `pwsh`, kiểm tra:

```powershell
pwsh --version
git --version
gh --version
```

Không ghi version kỳ vọng cứng trong report. Ghi version thực tế vào environment snapshot.

### 3.4 Cài WSL2 Ubuntu

Theo Microsoft WSL install guide:

```powershell
wsl --install -d Ubuntu
```

Nếu lệnh yêu cầu reboot, xin approval. Sau reboot:

```powershell
wsl --status
wsl --list --verbose
```

Ubuntu phải hiện `VERSION 2`. Nếu đang là version 1:

```powershell
wsl --set-version Ubuntu 2
```

Mở Ubuntu lần đầu, tạo Linux username không dấu/không khoảng trắng.

### 3.5 WSL resource policy

Không tạo `.wslconfig` nếu WSL hoạt động ổn. Chỉ cấu hình sau khi có bằng chứng thiếu RAM/swap.

Nếu cần, xin approval rồi tạo `$env:USERPROFILE\.wslconfig` theo RAM host:

```ini
[wsl2]
# Host >= 32 GiB: memory=24GB, swap=16GB
# Host 16-31 GiB: memory=12GB, swap=8GB
memory=12GB
swap=8GB
localhostForwarding=true
```

Sau đó:

```powershell
wsl --shutdown
```

Mở lại Ubuntu và kiểm tra:

```bash
free -h
swapon --show
```

### 3.6 Ngăn sleep trong training dài

Đây là thay đổi hệ thống, phải xin approval. Trước khi đổi, lưu trạng thái:

```powershell
powercfg /query SCHEME_CURRENT SUB_SLEEP | Out-File "$HOME\fa26ai71-power-before.txt"
```

Khi cắm nguồn AC:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

Không tắt thermal protection, fan control hoặc battery safety. Sau khi hoàn tất experiments, khôi phục power plan từ giá trị đã ghi.

---

## 4. Phase B - Ubuntu/WSL base tools và Miniforge

### 4.1 Cài base packages

Trong **Ubuntu/WSL Bash**:

```bash
set -euo pipefail
sudo apt update
sudo apt upgrade -y
sudo apt install -y \
  build-essential ca-certificates curl wget git git-lfs gnupg jq \
  rsync unzip zip tmux htop ffmpeg libgl1 libglib2.0-0 python3
git lfs install
```

Kiểm tra GPU bridge:

```bash
nvidia-smi
```

Nếu Windows thấy GPU nhưng WSL không thấy, dừng ở [CUDA không hoạt động](#cuda-không-hoạt-động-trong-wsl).

### 4.2 Cài GitHub CLI trong WSL từ official repository

Thực hiện lệnh Debian/Ubuntu chính thức:

```bash
(type -p wget >/dev/null || (sudo apt update && sudo apt install wget -y)) \
  && sudo mkdir -p -m 755 /etc/apt/keyrings \
  && out=$(mktemp) \
  && wget -nv -O"$out" https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  && cat "$out" | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg >/dev/null \
  && sudo chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
  && sudo mkdir -p -m 755 /etc/apt/sources.list.d \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
     | sudo tee /etc/apt/sources.list.d/github-cli.list >/dev/null \
  && sudo apt update \
  && sudo apt install gh -y
```

Đăng nhập bằng browser/device flow; không dán token vào log:

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth status
```

**Human gate:** người dùng phải cấp quyền đọc private repository `quanntm1206/FA26AI71-vision-adas`.

### 4.3 Cài Miniforge và verify upstream SHA-256

Đoạn dưới truy vấn GitHub release API tại thời điểm chạy, tải installer versioned cùng checksum tương ứng; không hardcode "latest version":

```bash
set -euo pipefail
mkdir -p "$HOME/Downloads/miniforge"
cd "$HOME/Downloads/miniforge"

python3 - <<'PY'
import json
import re
import urllib.request
from pathlib import Path

api = "https://api.github.com/repos/conda-forge/miniforge/releases/latest"
request = urllib.request.Request(api, headers={"User-Agent": "fa26ai71-setup"})
with urllib.request.urlopen(request) as response:
    release = json.load(response)

assets = {item["name"]: item["browser_download_url"] for item in release["assets"]}
pattern = re.compile(r"^Miniforge3-[0-9].*-Linux-x86_64\.sh$")
installers = sorted(name for name in assets if pattern.match(name))
if len(installers) != 1:
    raise SystemExit(f"Expected one versioned Linux x86_64 installer, got: {installers}")
installer = installers[0]
checksum = installer + ".sha256"
if checksum not in assets:
    raise SystemExit(f"Missing checksum asset: {checksum}")
for name in (installer, checksum):
    print(f"Downloading {name}")
    urllib.request.urlretrieve(assets[name], name)
Path("selected-installer.txt").write_text(installer + "\n", encoding="utf-8")
PY

INSTALLER="$(cat selected-installer.txt)"
sha256sum -c "${INSTALLER}.sha256"
bash "$INSTALLER" -b -p "$HOME/miniforge3"
```

Khởi tạo shell idempotently:

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda init bash
conda config --set auto_activate_base false
conda --version
```

Đóng/mở Ubuntu terminal hoặc chạy:

```bash
source "$HOME/.bashrc"
```

**PASS khi:** checksum báo `OK` và `conda --version` chạy được.

---

## 5. Phase C - Clone source và tạo branch an toàn

### 5.1 Clone private repository vào Linux filesystem

Không clone vào `/mnt/c` hoặc `/mnt/e` cho training chính vì hàng chục nghìn file ảnh nhỏ có thể làm I/O chậm. Clone vào WSL home:

```bash
set -euo pipefail
mkdir -p "$HOME/src"
cd "$HOME/src"
gh repo clone quanntm1206/FA26AI71-vision-adas
cd FA26AI71-vision-adas
git remote -v
git status --short
git log -1 --oneline
```

Repository phải sạch ngay sau clone.

### 5.2 Tạo branch làm việc

```bash
git switch -c codex/triet-detection-tracking
```

Không làm việc trực tiếp trên `main`.

### 5.3 Đặt biến đường dẫn

```bash
export PROJECT_ROOT="$HOME/src/FA26AI71-vision-adas"
export TRIET_ROOT="$PROJECT_ROOT/Phân chia/Triết"
test -f "$TRIET_ROOT/README.md"
test -f "$TRIET_ROOT/envs/detection.yml"
```

Tạo file environment riêng, không commit:

```bash
mkdir -p "$HOME/.config/fa26ai71"
cat > "$HOME/.config/fa26ai71/env.sh" <<'EOF'
export PROJECT_ROOT="$HOME/src/FA26AI71-vision-adas"
export TRIET_ROOT="$PROJECT_ROOT/Phân chia/Triết"
export FA26AI71_HOME="$HOME/fa26ai71"
export ADAS_PACKAGE_ROOT="$FA26AI71_HOME/packages"
export ADAS_DATA_ROOT="$FA26AI71_HOME/data"
export ADAS_WEIGHT_ROOT="$FA26AI71_HOME/weights"
EOF
```

Thêm đúng một dòng vào `.bashrc`:

```bash
grep -qxF 'source "$HOME/.config/fa26ai71/env.sh"' "$HOME/.bashrc" \
  || echo 'source "$HOME/.config/fa26ai71/env.sh"' >> "$HOME/.bashrc"
source "$HOME/.config/fa26ai71/env.sh"
mkdir -p "$ADAS_PACKAGE_ROOT" "$ADAS_DATA_ROOT" "$ADAS_WEIGHT_ROOT"
```

---

## 6. Phase D - Nhận, verify và mount data packages

### 6.1 Bàn giao package phía Windows

Người dùng đặt đúng hai folder sau vào:

```text
%USERPROFILE%\FA26AI71-handoff\01_TRIET_KAGGLE
%USERPROFILE%\FA26AI71-handoff\00_SHARED_INTEGRATION
```

Không đặt `_SEALED_TEST_DO_NOT_UPLOAD` trong handoff này.

PowerShell kiểm tra:

```powershell
$handoff = Join-Path $env:USERPROFILE 'FA26AI71-handoff'
$required = '01_TRIET_KAGGLE','00_SHARED_INTEGRATION'
foreach ($name in $required) {
    $path = Join-Path $handoff $name
    if (-not (Test-Path -LiteralPath $path -PathType Container)) {
        throw "Missing package: $path"
    }
}
$handoffWsl = (wsl.exe wslpath -a "$handoff").Trim()
$handoffWsl
```

### 6.2 Copy package vào WSL ext4

Trong cùng PowerShell, truyền path sang Bash bằng argument để tránh lỗi quoting/username:

```powershell
wsl.exe -e bash -lc '
set -euo pipefail
src="$1"
dst="$HOME/fa26ai71/packages"
mkdir -p "$dst"
rsync -a --info=progress2 "$src/01_TRIET_KAGGLE/" "$dst/01_TRIET_KAGGLE/"
rsync -a --info=progress2 "$src/00_SHARED_INTEGRATION/" "$dst/00_SHARED_INTEGRATION/"
' bash "$handoffWsl"
```

Không xóa package nguồn trên Windows cho đến khi clean rerun và handoff cuối đã pass.

### 6.3 Quick verify và full hash verify

Trong WSL:

```bash
source "$HOME/.config/fa26ai71/env.sh"

python3 "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE/verify_data.py" \
  --root "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE"
python3 "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION/verify_data.py" \
  --root "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION"
```

Mỗi lệnh phải in `READY files=<n> hashes=0`.

Chạy full SHA-256. Có thể mất lâu nhưng bắt buộc trước training chính thức:

```bash
python3 "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE/verify_data.py" \
  --root "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE" --full \
  | tee "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE/full-verify.log"

python3 "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION/verify_data.py" \
  --root "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION" --full \
  | tee "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION/full-verify.log"
```

**STOP/BLOCKER nếu:** thiếu file, size mismatch hoặc SHA-256 mismatch. Không sửa inventory/checksum để ép `READY`; yêu cầu người dùng bàn giao lại package.

### 6.4 Tạo unified `ADAS_DATA_ROOT`

Output phải trống ở lần đầu. Script fail-closed khi có mount conflict:

```bash
source "$HOME/.config/fa26ai71/env.sh"

if [ -e "$ADAS_DATA_ROOT/canonical" ]; then
  echo "STOP: ADAS_DATA_ROOT already contains canonical; inspect before continuing" >&2
  exit 1
fi

python3 "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE/prepare_member_view.py" \
  --package-root "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE" \
  --package-root "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION" \
  --output "$ADAS_DATA_ROOT"
```

Kiểm tra:

```bash
test -d "$ADAS_DATA_ROOT/canonical/BDD100K"
test -d "$ADAS_DATA_ROOT/canonical/Integration"
find "$ADAS_DATA_ROOT/canonical" -maxdepth 3 -type d | sort | sed -n '1,120p'
```

### 6.5 Tạo YOLO data config có absolute path

Không sửa `bdd100k.yaml` trong package. Sau khi environment ở Phase E có PyYAML, tạo runtime copy:

```bash
mkdir -p "$FA26AI71_HOME/runtime-configs"
conda activate adas-detection
python - <<'PY'
import os
from pathlib import Path
import yaml

package = Path(os.environ["ADAS_PACKAGE_ROOT"]) / "01_TRIET_KAGGLE"
output = Path(os.environ["FA26AI71_HOME"]) / "runtime-configs" / "bdd100k.absolute.yaml"
payload = yaml.safe_load((package / "bdd100k.yaml").read_text(encoding="utf-8"))
payload["path"] = str(Path(os.environ["ADAS_DATA_ROOT"]) / "canonical" / "BDD100K")
output.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(output)
PY
```

Verify class order:

```bash
python - <<'PY'
import os
from pathlib import Path
import yaml

p = Path(os.environ["FA26AI71_HOME"]) / "runtime-configs" / "bdd100k.absolute.yaml"
data = yaml.safe_load(p.read_text(encoding="utf-8"))
expected = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
actual = [data["names"][i] for i in range(10)]
assert actual == expected, (actual, expected)
assert Path(data["path"]).is_dir(), data["path"]
print("BDD_CONFIG_READY", p)
PY
```

---

## 7. Phase E - Detection environment và repository verification

### 7.1 Tạo/update Conda environment

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
cd "$TRIET_ROOT"

if conda env list | awk '{print $1}' | grep -qx adas-detection; then
  conda env update -n adas-detection -f envs/detection.yml --prune
else
  conda env create -f envs/detection.yml
fi

conda activate adas-detection
python -m pip install --upgrade pip
python -m pip install -e .
```

`envs/detection.yml` khóa Python 3.10 và `pytorch-cuda=12.1`. Đây là repo pin, không phải tuyên bố rằng CUDA 12.1 là phiên bản mới nhất.

### 7.2 CUDA/PyTorch preflight

```bash
python - <<'PY'
import json
import platform
import torch

report = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
print(json.dumps(report, indent=2))
if not report["cuda_available"]:
    raise SystemExit("CUDA_NOT_AVAILABLE")
if "RTX 4060" not in (report["gpu"] or ""):
    raise SystemExit(f"Unexpected benchmark GPU: {report['gpu']}")
PY
```

### 7.3 Chạy verification suite của bundle Triết

```bash
cd "$TRIET_ROOT"
bash scripts/verify.sh 2>&1 | tee "$FA26AI71_HOME/verify-triet.log"
```

Script chạy:

- toàn bộ pytest suite của bundle;
- `compileall` cho `src`;
- JSON parsing của configs/notebooks;
- notebook smoke cho tất cả notebooks.

Không tiếp tục nếu exit code khác `0`.

Chạy riêng các test liên quan phần Triết để có evidence rõ:

```bash
python -m pytest \
  tests/detection \
  tests/test_contracts.py \
  tests/test_pipeline.py \
  tests/test_artifacts.py \
  tests/test_manifests_cli.py \
  -q
```

### 7.4 Dependency snapshot

```bash
mkdir -p "$FA26AI71_HOME/environment"
conda env export --no-builds > "$FA26AI71_HOME/environment/adas-detection.conda.yml"
python -m pip freeze > "$FA26AI71_HOME/environment/adas-detection.pip-freeze.txt"
nvidia-smi -q > "$FA26AI71_HOME/environment/nvidia-smi-q.txt"
uname -a > "$FA26AI71_HOME/environment/uname.txt"
git -C "$PROJECT_ROOT" rev-parse HEAD > "$FA26AI71_HOME/environment/project-revision.txt"
```

---

## 8. Phase F - Official source và local checkpoints

### 8.1 Clone/pin YOLOv10 source

```bash
set -euo pipefail
mkdir -p "$PROJECT_ROOT/external/detection"

if [ ! -d "$PROJECT_ROOT/external/detection/yolov10/.git" ]; then
  git clone https://github.com/THU-MIG/yolov10.git \
    "$PROJECT_ROOT/external/detection/yolov10"
fi

git -C "$PROJECT_ROOT/external/detection/yolov10" fetch --all --tags
git -C "$PROJECT_ROOT/external/detection/yolov10" checkout --detach \
  453c6e38a51e9d1d5a2aa5fb7f1014a711913397

test "$(git -C "$PROJECT_ROOT/external/detection/yolov10" rev-parse HEAD)" = \
  "453c6e38a51e9d1d5a2aa5fb7f1014a711913397"
```

Cài pinned source vào detection environment. Environment file có thể đã cài PyPI `ultralytics`; pinned editable install dưới đây phải là implementation cuối cùng được import:

```bash
conda activate adas-detection
python -m pip uninstall -y ultralytics
python -m pip install -e "$PROJECT_ROOT/external/detection/yolov10"

python - <<'PY'
from pathlib import Path
import ultralytics
from ultralytics import YOLOv10

location = Path(ultralytics.__file__).resolve()
print("ultralytics:", location)
print("YOLOv10 import: PASS")
expected = Path.home() / "src" / "FA26AI71-vision-adas" / "external" / "detection" / "yolov10"
if expected not in location.parents:
    raise SystemExit(f"Pinned YOLOv10 source is not active: {location}")
PY
```

### 8.2 Clone ByteTrack source để provenance/reference

Runtime adapter hiện dùng Ultralytics ByteTrack integration; official ByteTrack source vẫn phải pin để research provenance, không cài đè dependency vào detection env:

```bash
mkdir -p "$PROJECT_ROOT/external/tracking"
if [ ! -d "$PROJECT_ROOT/external/tracking/bytetrack/.git" ]; then
  git clone https://github.com/ifzhang/ByteTrack.git \
    "$PROJECT_ROOT/external/tracking/bytetrack"
fi
git -C "$PROJECT_ROOT/external/tracking/bytetrack" fetch --all --tags
git -C "$PROJECT_ROOT/external/tracking/bytetrack" checkout --detach \
  d1bf0191adff59bc8fcfeaa0b33d3d1642552a99
```

### 8.3 Download YOLOv10 weights có chủ đích

Không dùng model name để framework tự download. Tải explicit từ official YOLOv10 release URL đã được README official công bố:

```bash
set -euo pipefail
mkdir -p "$ADAS_WEIGHT_ROOT/yolov10"
cd "$ADAS_WEIGHT_ROOT/yolov10"

for model in n s m; do
  file="yolov10${model}.pt"
  url="https://github.com/THU-MIG/yolov10/releases/download/v1.1/${file}"
  if [ ! -f "$file" ]; then
    curl -fL --retry 5 --retry-all-errors -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
done

sha256sum yolov10n.pt yolov10s.pt yolov10m.pt | tee SHA256SUMS.txt
cat > provenance.tsv <<'EOF'
file\turl\tsource_revision
yolov10n.pt\thttps://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.pt\t453c6e38a51e9d1d5a2aa5fb7f1014a711913397
yolov10s.pt\thttps://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.pt\t453c6e38a51e9d1d5a2aa5fb7f1014a711913397
yolov10m.pt\thttps://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10m.pt\t453c6e38a51e9d1d5a2aa5fb7f1014a711913397
EOF
```

Lưu ý: SHA-256 tự tính là integrity record cho file đã nhận, không phải publisher signature. Không được gọi nó là cryptographic publisher verification.

### 8.4 Smoke load từng checkpoint

```bash
conda activate adas-detection
python - <<'PY'
import os
from pathlib import Path
from ultralytics import YOLOv10

root = Path(os.environ["ADAS_WEIGHT_ROOT"]) / "yolov10"
for name in ("yolov10n.pt", "yolov10s.pt", "yolov10m.pt"):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(path)
    YOLOv10(str(path))
    print("LOAD_OK", name, path.stat().st_size)
PY
```

---

## 9. Phase G - Contract, notebook và reference smoke

### 9.1 Contract notebook

```bash
conda activate adas-detection
cd "$TRIET_ROOT"
jupyter nbconvert \
  --to notebook \
  --execute notebooks/00_contract_demo.ipynb \
  --output "$FA26AI71_HOME/00_contract_demo.executed.ipynb" \
  --ExecutePreprocessor.timeout=600
```

Validate mọi sample manifest/artifact mà notebook sinh bằng:

```bash
adas-baselines validate <path-to-manifest-or-jsonl>
```

### 9.2 Detection notebook smoke

Notebook hiện mặc định `SMOKE_ONLY=True`; nó không training và không tải weights:

```bash
jupyter nbconvert \
  --to notebook \
  --execute notebooks/02_detection_baselines.ipynb \
  --output "$FA26AI71_HOME/02_detection_baselines.smoke.executed.ipynb" \
  --ExecutePreprocessor.timeout=600
```

Không đổi `SMOKE_ONLY=False` rồi dùng notebook làm official runner. Experiment chính phải có CLI/config/log độc lập.

### 9.3 Reference pipeline gate

Trước khi thay detector:

1. Kiểm tra frozen checkpoints trong `00_SHARED_INTEGRATION/frozen_checkpoints`.
2. Ghi SHA-256 của UFLD-R18, reference YOLOv10s, Depth Anything V2 Metric Small và TTC config.
3. Chạy reference stack trên Integration dev subset.
4. Validate JSONL bằng contract CLI.
5. Lưu overlay video và run manifest.

Nếu repository chưa có executable full-pipeline CLI, thực hiện Phase H trước; không sửa notebook output bằng tay để giả lập reference run.

---

## 10. Phase H - Bổ sung automation còn thiếu trước official experiments

### 10.1 Current-state audit

Bundle hiện có contract, adapters, config validation, notebooks smoke và tests, nhưng không có official training/evaluation orchestration script cho toàn bộ experiment matrix. Agent phải bổ sung wrappers trước khi gọi experiment là reproducible.

Không sửa protected files. Tạo các entrypoint sau trong `Phân chia/Triết/scripts/`:

| Script | Trách nhiệm |
|---|---|
| `train_detection.py` | load/validate phase config, chạy đúng một model/seed, resume, lưu resolved config/provenance |
| `evaluate_detection.py` | chạy validation từ checkpoint đã khóa, xuất raw/per-class/summary metrics |
| `benchmark_detection.py` | đo preprocessing/inference/postprocessing/end-to-end latency và peak VRAM |
| `run_tracking.py` | chạy detector + ByteTrack theo frame order, xuất track JSONL và evaluator input |
| `run_full_pipeline.py` | ghép frozen lane + selected detector/tracker + frozen depth/TTC |
| `summarize_detection.py` | tổng hợp screening/confirmation, mean/std, Pareto shortlist và report tables |

### 10.2 CLI contract bắt buộc

`train_detection.py`:

```text
python scripts/train_detection.py
  --phase {screening,confirmation}
  --model {YOLOv10n,YOLOv10s,YOLOv10m}
  --seed <int>
  --data <absolute bdd100k yaml>
  --weights-root <directory>
  --artifact-root <directory>
  [--resume <last.pt>]
  [--dry-run]
```

Rules:

- load config bằng `adas_baselines.detection.load_detection_config`;
- từ chối model/seed không thuộc phase config;
- từ chối checkpoint không tồn tại;
- từ chối relative dataset root hoặc class order sai;
- `--dry-run` in resolved command/config nhưng không khởi tạo training;
- official run tạo directory mới, không overwrite;
- resume phải kiểm tra model, seed, phase và config hash khớp run cũ;
- truyền local `.pt` path, không truyền bare model name;
- dùng `nbs=16` để pinned YOLOv10 trainer duy trì nominal/effective batch 16;
- augmentation lấy nguyên từ `shared_bdd100k_v1`;
- set `deterministic=True`, `seed=<seed>`, `imgsz=640`, `device=0`, `cache=False`;
- lưu `best.pt` và `last.pt` theo behavior official, không rename trước khi hash.

`evaluate_detection.py`:

```text
python scripts/evaluate_detection.py
  --checkpoint <best.pt>
  --data <absolute bdd100k yaml>
  --split val
  --artifact-root <same run directory>
```

Chỉ cho phép `val` trong screening/confirmation. Final test phải là command/gate riêng sau khi mọi quyết định đã freeze.

`benchmark_detection.py`:

```text
python scripts/benchmark_detection.py
  --checkpoint <best.pt>
  --manifest <integration dev/val manifest>
  --warmup 50
  --iterations 500
  --repeats 3
  --batch 1
  --imgsz 640
  --output <benchmark.json>
```

`run_tracking.py` phải nhận explicit tracker config path; không dùng implicit package default không được snapshot.

### 10.3 Tests bắt buộc cho wrappers

Tạo tests trước/đồng thời với implementation:

- dry-run resolve đúng n/s/m checkpoint và seed;
- reject auto-download/bare checkpoint name;
- reject test split trong screening/confirmation;
- reject unequal effective batch;
- reject run directory đã tồn tại;
- resume reject config hash/model/seed mismatch;
- artifact manifest hash đủ mọi output file;
- benchmark gọi CUDA synchronize quanh timing;
- tracker giữ frame order và reset state giữa videos;
- full pipeline merge theo `frame_id`, timestamp, coordinates, units và null semantics.

Sau mỗi thay đổi:

```bash
cd "$TRIET_ROOT"
python -m pytest tests/detection tests/test_pipeline.py tests/test_artifacts.py -q
bash scripts/verify.sh
```

### 10.4 Artifact layout bắt buộc

```text
artifacts/detection/<model>/<phase>-seed<seed>/
├── command.txt
├── run_manifest.json
├── resolved_config.json
├── environment/
│   ├── conda.yml
│   ├── pip-freeze.txt
│   ├── git-revisions.json
│   └── nvidia-smi.txt
├── logs/
│   ├── train.log
│   ├── eval.log
│   └── monitor.csv
├── weights/
│   ├── best.pt
│   ├── last.pt
│   └── SHA256SUMS.txt
├── metrics/
│   ├── raw/
│   ├── detection-summary.json
│   ├── per-class.csv
│   └── curves/
├── timing/
│   └── benchmark.json
├── predictions/
├── failure-cases/
└── status.json
```

`status.json` dùng state: `PREPARED`, `RUNNING`, `INTERRUPTED`, `TRAINED`, `EVALUATED`, `BENCHMARKED`, `COMPLETE`, `FAILED`. Chỉ wrapper được đổi state; không sửa tay để giả complete.

---

## 11. Phase I - Smoke training YOLOv10n/s/m

### 11.1 Mục tiêu smoke

Smoke không dùng để xếp hạng. Nó chỉ xác nhận:

- data loader đọc đúng image/label;
- forward/backward chạy trên GPU;
- không có NaN/Inf;
- artifact schema được tạo;
- checkpoint `last.pt` có thể resume;
- YOLOv10n/s/m đều chạy trong protocol công bằng.

### 11.2 Smoke config

Tạo config experiment mới, không sửa baseline:

```text
configs/detection/smoke-local.yaml
```

Khóa:

- 1 epoch hoặc số batch hữu hạn;
- seed 17;
- imgsz 640;
- effective batch 16;
- cùng augmentation profile;
- `cache=False`;
- data là BDD train/val thật;
- output tách riêng `artifacts/detection/<model>/smoke-seed17`.

### 11.3 OOM fairness ladder

Baseline thử `batch=16`, `nbs=16`.

Nếu **bất kỳ** model nào OOM:

1. Giữ baseline config bất biến.
2. Tạo `smoke-local-batch8.yaml` và áp dụng `batch=8`, `nbs=16` cho **cả ba model**.
3. Nếu vẫn OOM, dùng `batch=4`, `nbs=16` cho cả ba.
4. Không dùng batch khác nhau trong cùng comparison table.
5. Ghi OOM stack, peak VRAM và config fallback vào decision log.

### 11.4 Resume smoke

Với mỗi model:

1. chạy một phần và tạo `last.pt`;
2. dừng cleanly;
3. resume bằng explicit path;
4. xác nhận epoch/optimizer state tiếp tục, không restart từ đầu;
5. hash checkpoint sau resume.

Pinned trainer hỗ trợ dạng:

```bash
yolo detect train resume model=/absolute/path/to/last.pt
```

Official run vẫn phải gọi wrapper, không chạy ad-hoc CLI nếu wrapper đã sẵn sàng.

**PASS khi:** cả ba model smoke pass, resume pass, tests pass và không có artifact overwrite.

---

## 12. Phase I - Screening YOLOv10n/s/m

### 12.1 Preflight mỗi run

```bash
source "$HOME/.config/fa26ai71/env.sh"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adas-detection
cd "$TRIET_ROOT"

python scripts/train_detection.py \
  --phase screening \
  --model YOLOv10n \
  --seed 17 \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
  --artifact-root "$TRIET_ROOT/artifacts/detection" \
  --dry-run
```

Review dry-run:

- phase/model/seed đúng;
- epochs 50, patience 10, imgsz 640;
- effective batch 16;
- local checkpoint path;
- train/val split đúng;
- no auto-download;
- output directory mới.

### 12.2 Chạy trong tmux

```bash
tmux new -s triet-screening
```

Trong tmux, chạy lần lượt n, s, m. Không chạy song song trên một RTX 4060 vì làm sai latency/VRAM evidence và tăng OOM risk:

```bash
python scripts/train_detection.py --phase screening --model YOLOv10n --seed 17 \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
  --artifact-root "$TRIET_ROOT/artifacts/detection"

python scripts/train_detection.py --phase screening --model YOLOv10s --seed 17 \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
  --artifact-root "$TRIET_ROOT/artifacts/detection"

python scripts/train_detection.py --phase screening --model YOLOv10m --seed 17 \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
  --artifact-root "$TRIET_ROOT/artifacts/detection"
```

Detach: `Ctrl+B`, rồi `D`. Reattach:

```bash
tmux attach -t triet-screening
```

### 12.3 Evaluate và benchmark

Với từng run, chọn `best.pt` theo validation behavior đã khóa rồi chạy:

```bash
python scripts/evaluate_detection.py \
  --checkpoint <absolute-run-path>/weights/best.pt \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --split val \
  --artifact-root <absolute-run-path>

python scripts/benchmark_detection.py \
  --checkpoint <absolute-run-path>/weights/best.pt \
  --manifest <integration-dev-manifest> \
  --warmup 50 --iterations 500 --repeats 3 --batch 1 --imgsz 640 \
  --output <absolute-run-path>/timing/benchmark.json
```

### 12.4 Screening table

Ít nhất gồm:

| Model | mAP50-95 | mAP50 | Precision | Recall | p50 E2E ms | p95 E2E ms | FPS | Peak VRAM MiB | Params | Early-stop epoch | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|

Không copy COCO benchmark từ paper vào cột reproduced BDD100K.

### 12.5 Quy tắc shortlist quyết định-complete

1. Loại run `FAILED`, NaN, data mismatch, protocol mismatch hoặc thiếu artifact.
2. Xác định Pareto set trên validation `mAP50-95` (cao hơn), p95 end-to-end latency (thấp hơn) và peak VRAM (thấp hơn).
3. **Accuracy candidate:** model có validation mAP50-95 cao nhất.
4. **Efficiency candidate:** model có p95 thấp nhất trong nhóm đạt ít nhất 95% mAP50-95 của accuracy candidate.
5. Nếu hai tiêu chí chọn cùng một model, chọn model Pareto kế tiếp theo mAP50-95; tie-break bằng p95 rồi peak VRAM.
6. Ghi quyết định vào `artifacts/detection/selection/screening-shortlist.json`, gồm input metrics, rule và selected models.
7. Khóa shortlist trước confirmation. Không thay shortlist sau khi xem test.

---

## 13. Phase J - Confirmation hai ứng viên, ba seeds

### 13.1 Matrix bắt buộc

Hai model shortlist × seeds `17`, `29`, `43` = sáu runs.

Mỗi run:

- max 100 epochs;
- patience 15;
- imgsz 640;
- shared augmentation;
- effective batch 16;
- local checkpoint và data;
- artifact directory mới;
- validation only cho model selection.

### 13.2 Chạy matrix

```bash
for model in <SHORTLIST_MODEL_1> <SHORTLIST_MODEL_2>; do
  for seed in 17 29 43; do
    python scripts/train_detection.py \
      --phase confirmation \
      --model "$model" \
      --seed "$seed" \
      --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
      --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
      --artifact-root "$TRIET_ROOT/artifacts/detection"
  done
done
```

Không tiếp tục sang seed sau nếu run trước kết thúc bất thường mà chưa phân loại nguyên nhân.

### 13.3 Thống kê

Cho từng model báo:

- raw metric mỗi seed;
- mean và sample standard deviation cho mAP50-95, mAP50, precision, recall;
- median p95 latency/peak VRAM qua ba benchmark repeats trên checkpoint đã chọn;
- training completion/early-stop epoch;
- failure rate và warning count.

Không gọi ba seed là confidence interval. Nếu thêm 95% bootstrap CI, mô tả rõ resampling unit và implementation, đồng thời vẫn giữ mean/std per seed.

### 13.4 Freeze final detector

Chọn final detector trên validation evidence và integration constraints. Tạo:

```text
artifacts/detection/selection/final-detector.json
```

File phải chứa:

- selected model/checkpoint SHA-256;
- source revision;
- config hash;
- seed;
- validation metrics;
- runtime/VRAM;
- selection rationale;
- rejected alternatives và lý do;
- timestamp freeze.

Sau freeze, không retrain/tune dựa trên test.

---

## 14. Phase K - ByteTrack

### 14.1 Tách detector và tracker

Detector comparison kết thúc trước khi tracker tuning bắt đầu. Tracking không được thay đổi bảng xếp hạng detector screening.

Baseline tracker config phải snapshot từ pinned runtime:

```bash
mkdir -p "$TRIET_ROOT/artifacts/tracking/configs"
python - <<'PY'
from pathlib import Path
import ultralytics

src = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" / "bytetrack.yaml"
dst = Path("artifacts/tracking/configs/bytetrack-baseline.yaml").resolve()
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_bytes(src.read_bytes())
print(src, "->", dst)
PY
sha256sum artifacts/tracking/configs/bytetrack-baseline.yaml
```

Pinned config hiện có các tham số association như `track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`. Không sửa baseline copy.

### 14.2 Frame-order gate

Trước tracking:

- sort bằng sequence + numeric frame index, không sort lexicographic đơn thuần;
- assert timestamps không giảm khi timestamp tồn tại;
- reset tracker giữa video/sequence;
- không reset giữa các frame trong cùng sequence;
- record skipped/corrupt frames;
- preserve original `frame_id`.

### 14.3 Tracking baseline và ablation

1. Chạy frozen detector + baseline ByteTrack trên Integration dev/KITTI dev manifest.
2. Chạy evaluator được project chấp thuận.
3. Báo HOTA, MOTA, IDF1, ID switches, fragments, mostly-tracked/mostly-lost và end-to-end FPS khi evaluator hỗ trợ.
4. Nếu tune tracker, copy config và thay **một nhóm tham số mỗi experiment**.
5. Tune trên dev; chỉ chạy validation sau khi freeze config.
6. Không dùng tracker test result để sửa detector.

### 14.4 Tracker ablation tối thiểu

| Run | Detector | Tracker config | Mục đích |
|---|---|---|---|
| T0 | final detector | no tracker | detector-only reference |
| T1 | final detector | baseline ByteTrack | tracking baseline |
| T2 | final detector | threshold ablation | association sensitivity |
| T3 | final detector | buffer ablation | occlusion/track persistence |

Nếu không đủ compute, T0 và T1 vẫn bắt buộc; T2/T3 ghi `compute-limited` thay vì dựng số liệu.

### 14.5 ByteTrack success gate

- mỗi tracked detection có `track_id` hợp lệ hoặc null theo contract;
- không có ID carry-over giữa sequences;
- raw evaluator output được lưu;
- metric detector-only và detector+tracker nằm ở hai bảng riêng;
- failure gallery có occlusion, crowd, small object, night và frame-order failure checks.

---

## 15. Phase L - Full pipeline và RTX 4060 benchmark

### 15.1 Frozen stack

Full pipeline của Triết chỉ thay detector/tracker. Giữ:

- lane: UFLD-R18 frozen checkpoint;
- depth: Depth Anything V2 Metric Small frozen checkpoint;
- TTC: robust temporal TTC frozen config;
- contract/pipeline merge semantics.

Hash toàn bộ frozen config/checkpoint và ghi vào run manifest.

### 15.2 Integration protocol

1. Dev subset: smoke/debug path, schema, visualization và threshold.
2. Freeze final detector, tracker config và full stack config.
3. Validation: model/stack selection theo `docs/integration_pipeline_selection_protocol.md`.
4. Test: chỉ sau final freeze và khi sealed-test gate được người dùng mở.

### 15.3 TTC timestamp limitation

Shared Integration package ghi `timestamp_seconds=null` ở trạng thái bàn giao. Cho đến khi `dt_s` và provenance được khóa:

- không báo TTC theo giây;
- giữ TTC/risk field null hoặc nhãn unavailable theo contract;
- không giả định FPS từ tên video;
- ghi limitation trong report và artifact summary.

### 15.4 Benchmark protocol RTX 4060

Trước benchmark:

- cắm nguồn AC;
- đóng game/browser workload/GPU app không cần thiết;
- ghi Windows power mode, driver, GPU name, temperature idle;
- đảm bảo không có training process song song;
- batch 1, cùng input resolution/protocol;
- chạy một full pipeline process tại một thời điểm.

Mỗi benchmark:

- warm-up 50 frames;
- timed 500 frames hoặc toàn bộ manifest nếu ít hơn;
- 3 repeats;
- `torch.cuda.synchronize()` trước/sau timed GPU region;
- đo riêng preprocessing, model inference, postprocessing/tracking và end-to-end;
- báo p50, p95, mean, standard deviation, FPS;
- reset `torch.cuda.reset_peak_memory_stats()` trước repeat;
- báo `torch.cuda.max_memory_allocated()` và peak process/GPU memory;
- ghi thermal/throttling warning.

### 15.5 Required stack variants

Benchmark tối thiểu:

| Variant | Detector/tracker |
|---|---|
| Reference | YOLOv10s + baseline ByteTrack |
| Fast | efficiency candidate + frozen tracker |
| Accurate | accuracy candidate + frozen tracker |
| Proposed | final selected detector + frozen/tuned ByteTrack |

Không gọi `Oracle` là deployable result; nếu protocol yêu cầu Oracle, ghi rõ nó chỉ là upper-bound analysis.

### 15.6 Full pipeline outputs

- validated FrameRecord JSONL;
- summary JSON và flat CSV;
- overlay video;
- raw component predictions;
- timing/VRAM report;
- run manifest + hashes;
- failure-case frames/clips;
- warnings/null-field counts;
- config/revision/environment snapshot.

Validate:

```bash
adas-baselines validate <full-pipeline-run>/run_manifest.json
adas-baselines validate <full-pipeline-run>/frames.jsonl
```

---

## 16. Theo dõi training dài và resume

### 16.1 Monitor không làm thay đổi run

Terminal 1:

```bash
watch -n 30 nvidia-smi
```

Terminal 2:

```bash
watch -n 30 'free -h; echo; df -h "$HOME"; echo; ps -eo pid,etime,%cpu,%mem,rss,cmd | grep -E "[y]olo|[t]rain_detection"'
```

Log:

```bash
tail -F <run>/logs/train.log
```

Monitor CSV nên ghi mỗi 30 giây:

- timestamp UTC;
- process alive;
- GPU util/memory/temp/power;
- system RAM/swap;
- disk free;
- log last-modified age;
- latest epoch/metric;
- newest checkpoint path/hash time.

### 16.2 Stalled-run rule

Không tự kết luận hung chỉ vì GPU util tại một sample là 0%. Run bị nghi stalled khi đồng thời:

- process còn sống;
- log không đổi quá 10 phút;
- checkpoint không đổi;
- GPU util thấp liên tục;
- CPU/disk không có hoạt động hợp lý.

Thu thập evidence trước khi terminate:

```bash
ps -ef --forest
nvidia-smi
free -h
df -h
tail -n 200 <run>/logs/train.log
dmesg | tail -n 100
```

### 16.3 Resume rule

Resume chỉ từ `last.pt` cùng run/config/model/seed:

```bash
python scripts/train_detection.py \
  --phase <phase> --model <model> --seed <seed> \
  --data "$FA26AI71_HOME/runtime-configs/bdd100k.absolute.yaml" \
  --weights-root "$ADAS_WEIGHT_ROOT/yolov10" \
  --artifact-root "$TRIET_ROOT/artifacts/detection" \
  --resume <absolute-run-path>/weights/last.pt
```

Không resume `last.pt` vào config hoặc seed khác.

---

## 17. Troubleshooting playbook

### CUDA không hoạt động trong WSL

Triệu chứng: Windows `nvidia-smi` pass nhưng WSL/PyTorch fail.

1. Kiểm tra `wsl --list --verbose` là WSL2.
2. Update Windows NVIDIA driver theo NVIDIA WSL guide.
3. Không cài Linux NVIDIA display driver trong WSL.
4. Reopen WSL; chỉ chạy `wsl --shutdown` sau approval.
5. Re-run `nvidia-smi` và PyTorch preflight.
6. Nếu vẫn fail, lưu driver/Windows/WSL diagnostics và báo blocker.

### Conda solver fail

1. Không tự bỏ pin `python=3.10` hoặc `pytorch-cuda=12.1`.
2. Chạy `conda clean --index-cache` rồi retry.
3. Lưu full solver output.
4. Kiểm tra PyTorch official install matrix hiện hành.
5. Nếu repo pin không còn resolve được, đề xuất environment lock update thành change riêng có test; không âm thầm thay.

### YOLOv10 import nhầm package

```bash
python - <<'PY'
import ultralytics
print(ultralytics.__file__)
PY
```

Path phải nằm trong pinned `external/detection/yolov10`. Nếu không:

```bash
python -m pip uninstall -y ultralytics
python -m pip install -e "$PROJECT_ROOT/external/detection/yolov10"
```

### OOM

1. Lưu stack trace, `nvidia-smi`, batch/config và peak memory.
2. Kill orphan process sau approval nếu có.
3. Không giảm batch riêng cho YOLOv10m.
4. Dùng fairness ladder batch16 -> batch8/nbs16 -> batch4/nbs16 cho cả comparison set.
5. `cache=False`, giảm workers nếu system RAM pressure.
6. Không giảm imgsz dưới 640 trong official comparison.

### WSL RAM/swap pressure

1. `free -h`, `swapon --show`, `dmesg | tail`.
2. Giảm data-loader workers trước.
3. Không bật RAM cache cho dataset.
4. Nếu cần `.wslconfig`, dùng Phase A policy và xin approval trước `wsl --shutdown`.

### Dataset mismatch/hash mismatch

- Dừng ngay.
- Không sửa `package_inventory.csv` hoặc `SHA256SUMS.txt`.
- Không bỏ file lỗi khỏi manifest.
- Gửi path, expected/actual size/hash cho người bàn giao.
- Chỉ chạy lại sau khi package được thay thế và full verify pass.

### Unicode/path-space issue

- Code/data active nằm trong WSL paths không dấu: `$HOME/src/...`, `$HOME/fa26ai71/...`.
- Luôn quote variables: `"$PROJECT_ROOT"`, `"$ADAS_DATA_ROOT"`.
- Không ghép command bằng string rồi `eval`.
- Windows-to-WSL path dùng `wslpath`, không tự thay `C:\` thành `/mnt/c/` bằng string replace.

### Corrupt checkpoint

1. Không overwrite checkpoint lỗi.
2. So SHA-256 với manifest/run record.
3. Thử load trong process riêng.
4. Nếu `last.pt` lỗi, dùng checkpoint trước đó cùng run nếu có và ghi data loss.
5. Nếu không có checkpoint hợp lệ, restart run với run ID mới; không giả resume.

### Disk gần đầy

- Warning khi free space < 15%; stop-before-failure khi < 8% hoặc không đủ cho ít nhất hai checkpoint + logs.
- Không xóa checkpoint/artifact đang được manifest tham chiếu.
- Nén raw predictions sau khi hash; cập nhật manifest cho archive mới.
- Không commit weights/runs/artifacts vào Git.

---

## 18. Failure analysis và report

### 18.1 Failure taxonomy tối thiểu

- small/distant objects;
- heavy occlusion/crowd;
- night/low light/glare;
- rain/blur;
- truncated objects;
- rare classes;
- false traffic sign/light;
- track fragmentation/ID switch;
- lane/depth/TTC downstream impact từ missed/false detection.

### 18.2 Failure gallery rule

Mỗi gallery item phải có:

- frame/sequence ID;
- split;
- model/checkpoint hash;
- GT + prediction overlay;
- confidence/class/track ID;
- category nguyên nhân;
- impact lên tracking/TTC/full pipeline;
- proposed mitigation được đánh nhãn hypothesis, không gọi là proven nếu chưa ablate.

### 18.3 Report tables

1. Environment/hardware/provenance.
2. Screening detector table.
3. Confirmation per-seed và mean/std.
4. Detector per-class metrics.
5. Tracking baseline/ablation.
6. Full pipeline Fast/Balanced/Accurate/Proposed.
7. Runtime/VRAM.
8. Failure taxonomy counts.
9. Limitations và negative results.

### 18.4 Evidence strength

- **Strong:** protocol khóa, đủ seeds, raw artifacts, reproducible, no leakage.
- **Moderate:** đủ screening/validation nhưng thiếu một phần confirmation/ablation.
- **Weak:** single seed, preliminary smoke hoặc missing evaluator evidence.
- **Speculative:** hypothesis/idea chưa chạy.

Conclusion không được mạnh hơn evidence.

---

## 19. Clean rerun và handoff

### 19.1 Clean checkout verification

Sau khi code/report hoàn chỉnh:

```bash
cd "$HOME/src"
gh repo clone quanntm1206/FA26AI71-vision-adas FA26AI71-clean-rerun
cd FA26AI71-clean-rerun
git checkout <FINAL_COMMIT>
```

Tạo environment clean mới, không reuse environment development:

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda env create -n adas-detection-clean -f "Phân chia/Triết/envs/detection.yml"
conda activate adas-detection-clean
python -m pip uninstall -y ultralytics
python -m pip install -e "$PROJECT_ROOT/external/detection/yolov10"
python -m pip install -e "Phân chia/Triết"
```

Chạy verify, notebook smoke, one-batch training smoke, resume smoke, artifact validation và một short full-pipeline replay.

### 19.2 Git hygiene

Trước mỗi push:

```bash
git status --short
git diff --check
git diff --stat
```

Không commit:

- datasets;
- checkpoints/weights;
- `artifacts/`, `runs/`, `wandb/`;
- `.env`, tokens, credentials;
- Conda environment directory;
- private sealed-test outputs.

Commit source/config/tests/docs và compact result summaries không chứa restricted payload.

### 19.3 Handoff manifest

Tạo `docs/results/triet/HANDOFF.md` và `handoff.json` gồm:

- final Git commit/branch;
- repository URL;
- environment snapshot hashes;
- source repository revisions;
- data package/inventory hashes;
- final model/config/checkpoint hash;
- all reproduction commands;
- artifact storage location và integrity hashes;
- screening/confirmation/tracking/full-pipeline summaries;
- known failures/limitations;
- incomplete work với lý do thực;
- clean-rerun evidence;
- reviewer name/time.

### 19.4 Final review commands

```bash
cd "$TRIET_ROOT"
bash scripts/verify.sh
python -m pytest -q
python -m compileall -q src scripts
git -C "$PROJECT_ROOT" diff --check
```

Validate từng final run manifest và JSONL bằng `adas-baselines validate`.

---

## 20. Agent không được tuyên bố hoàn thành nếu...

- [ ] Không có full SHA-256 verification của cả hai data package.
- [ ] PyTorch không nhận RTX 4060 trong WSL.
- [ ] Source YOLOv10/ByteTrack không pin đúng revision.
- [ ] Checkpoint tự download nhưng thiếu URL/hash/provenance.
- [ ] Repo tests hoặc notebook smoke fail.
- [ ] Chưa chạy đủ YOLOv10n/s/m screening.
- [ ] Hai confirmation candidates chưa đủ seeds 17/29/43, trừ khi ghi rõ `compute-limited`.
- [ ] Dùng test để tune/chọn checkpoint.
- [ ] Detector metrics bị trộn với tracking metrics.
- [ ] ByteTrack không reset giữa sequences hoặc frame order chưa verify.
- [ ] Full pipeline không dùng frozen lane/depth/TTC reference.
- [ ] TTC theo giây được báo khi timestamp/dt provenance chưa khóa.
- [ ] Thiếu p95 latency hoặc peak VRAM trên RTX 4060.
- [ ] Artifact manifest thiếu file hash.
- [ ] Failure cases/limitations/negative results chưa được ghi.
- [ ] Chỉ notebook chạy được nhưng CLI reproduction không chạy được.
- [ ] Clean checkout rerun chưa pass.
- [ ] Có data, weight, artifact lớn hoặc secret trong Git status/commit.
- [ ] Kết luận mạnh hơn evidence thực tế.

Chỉ khi toàn bộ mục áp dụng đã pass mới được ghi `COMPLETE`.

---

## 21. Mẫu blocker report

```markdown
# BLOCKER

- Time (UTC):
- Phase:
- Command:
- Exit code:
- First actionable error:
- Relevant file/path:
- Expected:
- Actual:
- Evidence paths:
- Actions already tried:
- Why continuing would invalidate results:
- Required user action:
```

Không gửi toàn bộ log dài trong chat; lưu log vào artifact và trích đoạn lỗi quyết định.

---

## 22. Nguồn đã kiểm chứng

Các URL dưới đây đã trả HTTP 200 khi kiểm tra ngày 2026-09-21. Re-check tại thời điểm setup vì installer/CLI có thể thay đổi.

### Setup/platform

- Microsoft - Install WSL: <https://learn.microsoft.com/windows/wsl/install>
- Microsoft - Install PowerShell on Windows: <https://learn.microsoft.com/powershell/scripting/install/install-powershell-on-windows>
- Git for Windows: <https://git-scm.com/download/win>
- GitHub CLI Linux installation: <https://github.com/cli/cli/blob/trunk/docs/install_linux.md>
- NVIDIA CUDA on WSL User Guide: <https://docs.nvidia.com/cuda/wsl-user-guide/index.html>
- Miniforge official repository/releases: <https://github.com/conda-forge/miniforge>
- PyTorch Start Locally: <https://pytorch.org/get-started/locally/>

### Model/tracking

- YOLOv10 official repository: <https://github.com/THU-MIG/yolov10>
- YOLOv10 paper: <https://arxiv.org/abs/2405.14458>
- ByteTrack official repository (current GitHub redirect): <https://github.com/FoundationVision/ByteTrack>
- ByteTrack paper: <https://arxiv.org/abs/2110.06864>
- Ultralytics train mode documentation: <https://docs.ultralytics.com/modes/train/>
- Ultralytics track mode documentation: <https://docs.ultralytics.com/modes/track/>

### Project-local sources of truth

- `README.md`
- `DATASET_PATHS.md`
- `configs/detection/README.md`
- `configs/detection/screening.yaml`
- `configs/detection/confirmation.yaml`
- `configs/detection/augmentation_profiles.yaml`
- `docs/output-contract-v1.md`
- `docs/integration_pipeline_selection_protocol.md`
- `scripts/verify.sh`
- `tests/detection/`
- `tests/test_contracts.py`
- `tests/test_pipeline.py`

---

## 23. Quick command index

```bash
# Load paths
source "$HOME/.config/fa26ai71/env.sh"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adas-detection

# Project
cd "$PROJECT_ROOT"
git status --short

# Triết bundle
cd "$TRIET_ROOT"
bash scripts/verify.sh

# Data verify
python3 "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE/verify_data.py" --root "$ADAS_PACKAGE_ROOT/01_TRIET_KAGGLE" --full
python3 "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION/verify_data.py" --root "$ADAS_PACKAGE_ROOT/00_SHARED_INTEGRATION" --full

# GPU
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Monitor
watch -n 30 nvidia-smi
free -h
df -h "$HOME"

# Git pre-push
git status --short
git diff --check
git diff --stat
```

Runbook này là execution contract. Nếu một bước chưa có implementation trong repo, agent phải triển khai wrapper/test đã đặc tả ở Phase H; không được bỏ qua rồi tạo kết quả thủ công.
