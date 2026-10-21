# AGENTS_D4 — hướng dẫn máy bạn (fold B)

Tài liệu này đủ để một agent chỉ đọc markdown trong repo và làm Drop 1. Không cần biết phần còn lại của dự án. Mọi lệnh chạy trên Windows, trong PowerShell, từ thư mục gốc của repo (nơi có file `AGENTS.md`). Script nằm tại `Phân chia/Integration_Triet_Khang/docker/d4-train/run_jobs.ps1`.

## Mục tiêu

D4 là lần fine-tune thứ hai của detector, chia cho hai máy:

| Máy | Nhánh git | Việc |
|---|---|---|
| `m1_quan` | `object/d4-20261020-m1-quan-foldA` | fold A (máy của Quân) |
| `m2_friend` | `object/d4-20261020-m2-friend-foldB` | fold B (máy này) |

Máy này chỉ làm fold B và smoke của `m2_friend`. Không chạy job của `m1_quan`.

Drop 1 (việc bây giờ): cài máy, dựng image Docker, giải nén BDD, chạy smoke 1 epoch trên 1% dữ liệu để chứng minh máy train được. Chỉ dùng pack BDD. Chưa có pack A73.

Drop 2 (để sau): Quân thêm pack A73 và bật các job thật. Khi đó `jobs.json` đổi `status` của job fold B từ `pending_data` sang `ready`. Agent `git pull` rồi chạy `run_jobs.ps1 -Step run`. Hàm train thật (`train_job`) sẽ có trong bản cập nhật đó. Bây giờ job fold còn `pending_data` thì lệnh `run` dừng với exit 3, không được tự train.

Thứ tự lệnh Drop 1, sau Bước 0 và Bước 1:

```
run_jobs.ps1 -Step build
run_jobs.ps1 -Step preflight
run_jobs.ps1 -Step setup
run_jobs.ps1 -Step smoke
```

Một lệnh gộp cùng thứ tự đó (build rồi preflight rồi setup rồi smoke, không gồm `run`):

```
run_jobs.ps1 -Step all
```

`run` chỉ dùng ở Drop 2:

```
run_jobs.ps1 -Step run
```

Thư mục làm việc mặc định `D:\d4_work` (đổi bằng `-Work` nếu ổ khác còn trống):

- `in\` — file tải từ Drive
- `data\` — dataset đã giải nén
- `out\` — kết quả smoke và (Drop 2) kết quả từng job
- `logs\` — log từng bước

## Luật cấm

- Không đổi hyperparameter. Recipe trong `jobs.json` và lệnh smoke đã khóa: epochs, lr0, imgsz, batch, patience, optimizer, seed, deterministic, `h_repeat`, `s_repeat`, `ignore_mask`. Ngoại lệ duy nhất là `batch` khi CUDA OOM: smoke tự thử lại batch 8 một lần và ghi `batch_override`. Không sửa tay recipe.
- Không commit và không push data, weight (`*.pt`, `best.pt`, `last.pt`), hoặc log có ảnh.
- Không sửa `Phân chia/Integration_Triet_Khang/protocol/*.json` và không sửa `Phân chia/Integration_Triet_Khang/contracts/*`.
- Chỉ push đúng nhánh của máy này: `object/d4-20261020-m2-friend-foldB`. Không force-push. Không push nhánh máy kia và không push nhánh base `object/d4-20261020-base`.
- Hỏi người trước khi cài phần mềm hệ thống (driver NVIDIA, Docker Desktop, WSL). Agent không tự cài.
- Không mở ảnh trong `in\`, `data\`, `out\` và không upload ảnh đó đi đâu trừ thư mục kết quả Drive `ADAS/jobs/d4_20261020/results/m2_friend/`.

## Bước -1 lấy repo (một lần)

Quân đã mời tài khoản GitHub của máy này làm collaborator của `quanntm1206/FA26AI71-vision-adas`. Clone vào đường dẫn ngắn
(tránh lỗi đường dẫn dài Windows), checkout đúng nhánh máy này:

```powershell
git clone https://github.com/quanntm1206/FA26AI71-vision-adas.git D:\fa26_d4
git -C D:\fa26_d4 checkout object/d4-20261020-m2-friend-foldB
```

Mọi lệnh bên dưới chạy với thư mục hiện tại là `D:\fa26_d4` (repo root). Kiểm `git -C D:\fa26_d4 branch --show-current`
in đúng `object/d4-20261020-m2-friend-foldB`.

## Bước 0 kiểm máy

Hỏi người nếu thiếu driver, Docker hoặc WSL. Không tự cài.

1. `nvidia-smi` phải chạy được. Driver Windows >= 570.65. GPU NVIDIA, VRAM >= 16 GB.
2. Docker Desktop dùng backend WSL2 và bật GPU. Lệnh sau phải in bảng GPU, không lỗi:

```powershell
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

3. Ổ chứa `-Work` (mặc định `D:`) còn >= 120 GB trống. Ổ chứa file đĩa Docker (vhdx của WSL) cũng phải còn chỗ; nếu ổ C đầy thì chuyển disk image của Docker sang ổ còn trống trước khi build.

```powershell
Get-PSDrive D
```

Nhìn cột `Free`. Đổi tên ổ nếu `-Work` không nằm trên `D:`.

## Bước 1 lấy file từ Google Drive

Tải 4 file về `<Work>\in\` (mặc định `D:\d4_work\in\`). Giữ nguyên tên file. Tài khoản Google của máy này đã được Quân share.

Folder job `ADAS/jobs/d4_20261020/` — https://drive.google.com/drive/folders/1GXlHTMQb2W7t3A5utNakRApA7fYT_fqT :

- `d1_rfs_best.pt` (22.5 MB)
- `inputs.sha256.json`

Pack BDD nằm ở `ADAS/data/packages/` (không nằm trong `jobs/`):

- `bdd100k_det_yolo_v2.zip` (4.7 GB) — https://drive.google.com/file/d/1U3WJSOrhJLPsZ-sDFHTqbA5DRW-0kJtU/view
- `bdd100k_det_yolo_v2.zip.sha256.json` — https://drive.google.com/file/d/1i29csKDQGC-xGSuuZlwr3nOGoKqHCuPK/view

Nếu không truy cập được link nào, dừng và báo người (không tìm bản khác trên mạng).

`inputs.sha256.json` có object `files`: mỗi khóa là tên file trong cùng thư mục `in\`, giá trị là sha256 hex hoặc object có
trường `sha256`. Preflight đối chiếu đúng file đó. Không sửa file cho khớp hash.

Parent weight trên Drive tên `d1_rfs_best.pt`. Trong container đường dẫn là `/in/d1_rfs_best.pt`. Nếu file đã được đặt tên `d1_best.pt` thì script vẫn nhận.

Drop 2 thêm 2 file vào cùng `in\`, lấy từ folder job `ADAS/jobs/d4_20261020/` (README ghi placeholder `<DRIVE_LINK>`, link folder ở trên):

- `d4_pack_foldB.zip` (~2.07 GB) https://drive.google.com/file/d/1VxV72HCd6WpdzxbW7Qd6dIRmkVhecFv6/view
- `d4_pack_foldB.zip.sha256.json` https://drive.google.com/file/d/1f6q65_eyEcQ2SdRRDJsv1y0UCx9dor03/view

`-Step setup` giải nén zip của máy này (tên lấy từ `jobs.json`; máy bạn là `d4_pack_foldB.zip`) khi file có trong `in\` kèm `.sha256.json` (`setup-pack` vào `/data/d4_pack`). Chưa có hai file này thì setup chỉ giải BDD, như Drop 1.

## Bước 2 preflight

Image phải có trước (Bước 3). Lần đầu hãy chạy Bước 3 rồi quay lại bước này, hoặc dùng `run_jobs.ps1 -Step all`.

```powershell
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step preflight
```

```
run_jobs.ps1 -Step preflight
```

Dòng cần thấy, dòng cuối của phần kiểm trong container:

```
PREFLIGHT PASS
```

Phía trên là từng dòng `gpu`, `torch`, `ultralytics`, `disk`, `inputs` với hậu tố `PASS` và một gợi ý `fix:`. `PREFLIGHT FAIL` thì làm theo `fix:` của dòng `FAIL`, rồi chạy lại đúng lệnh. Không đổi version torch hay ultralytics.

## Bước 3 build

Từ repo root. Script tự lấy `git rev-parse HEAD`, gắn vào image `fa26ai71-d4:<12 ký tự đầu>`, và truyền `GIT_COMMIT`.

```powershell
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step build
```

```
run_jobs.ps1 -Step build
```

Lệnh Docker tương đương, đứng tại repo root (`<sha>` là output của `git rev-parse HEAD`, `<short>` là 12 ký tự đầu):

```powershell
docker build --build-arg GIT_COMMIT=<sha> -f "Phân chia/Integration_Triet_Khang/docker/d4-train/Dockerfile" -t fa26ai71-d4:<short> .
```

Kỳ vọng: dòng `IMAGE fa26ai71-d4:` và Docker báo build xong. Image không chứa data và không chứa weight.

## Bước 4 setup

```powershell
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step setup
```

```
run_jobs.ps1 -Step setup
```

Kỳ vọng: dòng cuối in đường dẫn `data_container.yaml` trong container, dạng `/data/bdd100k_det_yolo/data_container.yaml`. File này là `data.yaml` sau khi đổi `path:` sang đúng thư mục trong container. Không sửa tay file yaml.

## Bước 5 smoke

```powershell
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step smoke
```

```
run_jobs.ps1 -Step smoke
```

Smoke train từ parent weight, 1 epoch, `fraction=0.01`, imgsz 960, batch 16, SGD, lr0 0.002, seed 17, deterministic, workers 4. Kỳ vọng dòng `SMOKE ok=true` và file `D:\d4_work\out\smoke\smoke_result.json` với `"schema": "d4-smoke-v1"` và `"ok": true`. Nếu CUDA OOM, script thử lại đúng một lần với batch 8 và ghi `batch_override`. Không tự hạ batch thêm.

## Bước 6 upload

Upload hai thứ lên Drive `ADAS/jobs/d4_20261020/results/m2_friend/`:

- `out\smoke\smoke_result.json`
- file log smoke trong `logs\` (tên dạng `smoke_<thời điểm>.log`)

Không commit gì. Không đính kèm ảnh, `best.pt`, hay zip dataset.

## Bước 7 Drop 2

Khi Drop 2 đã có trên nhánh này (`train_job` gọi `machine/exp/train_d4.py`), kéo code, rồi `-Step setup` lại, rồi `-Step run`. Setup lần này giải nén `d4_pack_foldB.zip` nếu file nằm trong `in\` kèm `.sha256.json`. `-Step run` truyền `--pack /data/d4_pack --bdd /data/bdd100k_det_yolo`.

```powershell
git pull
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step setup
powershell -ExecutionPolicy Bypass -File "Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1" -Machine m2_friend -Work D:\d4_work -Step run
```

```
run_jobs.ps1 -Step setup
run_jobs.ps1 -Step run
```

`run` đi lần lượt job fold B của máy này. Thêm `-Job d4_foldB_s17_maskon` (đổi id) để chạy một job. Job đã có `out\results\<job>\result.json` thì bỏ qua. Có `out\results\<job>\weights\last.pt` mà chưa có result json thì gọi lại với `--resume`. Không xoá run cũ.

Mỗi job xong, upload cả thư mục `out\results\<job>\` (result json, `best.pt`, `results.csv`, log) lên `ADAS/jobs/d4_20261020/results/m2_friend/`. Vẫn không commit weight hay data.

Job còn `pending_data` thì container in `pending_data` và thoát mã 3. Dừng và báo người, không tự sửa `status`.

## Báo cáo

Gửi Quân đúng các dòng sau, chép từ log và từ `smoke_result.json`:

```
PREFLIGHT: <dòng PREFLIGHT PASS hoặc PREFLIGHT FAIL>
smoke ok: <true hoặc false>
GPU: <tên gpu>
wall seconds: <wall_s>
batch_override: <null hoặc object batch_override>
```

Kèm đường dẫn log trong `logs\`. Chưa có `PREFLIGHT PASS` và `ok: true` thì chưa báo xong Drop 1.

## Bảng lỗi thường gặp

| Triệu chứng | Cách sửa |
|---|---|
| Docker không thấy GPU (`docker run --gpus all ... nvidia-smi` lỗi) | Bật backend WSL2 và GPU trong Docker Desktop. Hỏi người trước khi cài lại driver hoặc Docker. |
| CUDA OOM lúc smoke | Để script tự chạy lại batch 8 một lần. Không tự hạ thêm. Nếu lần đó cũng OOM, dừng và gửi log. |
| Hết đĩa | Cần >= 120 GB trên ổ work và >= 40 GB tại `/out`. Xoá image Docker cũ không thuộc `fa26ai71-d4` chỉ khi người đồng ý. Không xoá `out\results`. |
| Sai sha256 | Tải lại đúng file zip kèm `.sha256.json`. Không sửa nội dung zip. |
| Build: `TLS handshake timeout` tới `auth.docker.io` | Mạng chập chờn. Chạy `docker pull python:3.11-slim-bookworm` rồi build lại. |
| Build: `THESE PACKAGES DO NOT MATCH THE HASHES` (wheel CUDA lớn, vd. `nvidia-cusparselt-cu12`) | File tải về bị hỏng (đã gặp trên máy Quân; tải lại thì đúng hash). Chạy lại `-Step build`. KHÔNG tắt kiểm hash, KHÔNG đổi version. |
| Ổ chứa Docker (`docker info` → `Docker Root Dir` / vhdx) còn < 25 GB | Image ~6 GB nén + ~6 GB giải nén, cộng build cache. Dọn hoặc chuyển disk image Docker trước khi build. Trên máy Quân ổ D: xuống 1.2 GB lúc giải nén image. |
| Drive hết quota / không tải được | Đợi quota hoặc nhờ Quân chia sẻ lại folder job. Không tìm bản zip khác trên mạng. |
| File vhdx của WSL nằm trên ổ đã đầy | Chuyển disk image của Docker sang ổ còn trống, rồi build lại. |

## Theo dõi tiến trình

Mỗi bước ghi `logs\<bước>_<yyyyMMdd_HHmmss>.log` và đồng thời in ra màn hình. Xem đuôi log:

```powershell
Get-Content -Wait D:\d4_work\logs\<tên file log>
```

Dòng đầu của mỗi lần chạy script có dạng `LOG D:\d4_work\logs\...`. Dùng đúng tên đó với `Get-Content -Wait`.
