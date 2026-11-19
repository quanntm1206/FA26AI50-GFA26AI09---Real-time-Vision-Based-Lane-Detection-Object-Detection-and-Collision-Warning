# FA26AI71 ADAS Baseline Package

## Đọc trước (cập nhật 2026-11-04)

Đồ án FA26AI71: hệ hỗ trợ lái xe bằng camera chạy thời gian thực, gồm phát hiện làn (CLRNet-R18 / UFLD), phát hiện + bám vật thể
(YOLOv8s ft960 + BoT-SORT, bản điện thoại yolo11n TFLite) và cảnh báo va chạm (khoảng cách đơn mắt + TTC theo tỉ lệ box).

| Cần gì | Ở đâu |
|---|---|
| Nhánh mới nhất (tổng hợp) | `release/fa26ai71-20261104`; bảng mọi nhánh, tên cũ → mới, tag lưu trữ: [`docs/BRANCHES.md`](docs/BRANCHES.md) |
| Số liệu, hình, model, log → file nguồn | [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md), [`docs/key_numbers.json`](docs/key_numbers.json) |
| **Báo cáo Object đầy đủ (EN)** | [`docs/reports/object/FA26AI71_Object_Report.md`](docs/reports/object/FA26AI71_Object_Report.md) |
| Báo cáo Task 2 (lane, object, TTC) | `docs/reports/task2/` |
| Review 2: D4/W2/R5, pre-registration, kết quả | `docs/reports/review2/` |
| E5: model cho điện thoại | [`docs/reports/e5/E5_report.md`](docs/reports/e5/E5_report.md), code `object_rv2/e5/` |
| Khung báo cáo cuối | `docs/reports/final/` |
| Runtime chung, contract, gate | `Phân chia/Integration_Triet_Khang/` (README, REQUIREMENTS) |

Kiểm tra nhanh: `python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"`. Dataset và weight không nằm trong git
(xem `DATA_LOCATIONS.md` ở thư mục data). Phần dưới là mô tả khung ban đầu (tháng 9/2026), giữ để tra cứu.

Khung thực nghiệm paper-based cho lane detection, object detection/tracking, metric depth và collision warning. Ba thành viên nhận cùng một **full pipeline**, dùng chung output contract và chỉ nghiên cứu sâu một component.

## Reference stack

`UFLD-R18 -> YOLOv10s -> ByteTrack -> Depth Anything V2 Metric Small -> robust temporal TTC`

- Triết: chuyên sâu YOLOv10n/s/m + ByteTrack.
- Quân: chuyên sâu Canny-Hough, UFLD, LaneATT, RESA, CLRNet; quản lý contract/integration.
- Khang: chuyên sâu Depth Anything V2, Metric3D, UniDepth x 4 TTC methods.

Mỗi model xuất `FrameRecord` contract v1. Baseline config, official split, evaluator, coordinates, units và null semantics không được sửa trong nhánh cá nhân.

## Bắt đầu

```powershell
$env:ADAS_DATA_ROOT = 'E:\Đồ án\data'
python -m pip install -e .
pwsh scripts/verify.ps1
```

WSL2:

```bash
export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'
python -m pip install -e .
bash scripts/verify.sh
```

Đọc theo thứ tự:

1. `E:\Đồ án\data\README.md` - trạng thái và cách mount dataset.
2. `Phân chia\README.md` - contract, timeline và cách ghép nhóm.
3. `Phân chia\<Tên>\README.md` và `DATASET_PATHS.md` - Definition of Done cá nhân.
4. `notebooks/00_contract_demo.ipynb`, sau đó notebook chuyên sâu.

## Dataset

Dữ liệu canonical nằm ngoài repo tại `E:\Đồ án\data\canonical`; member folders chỉ chứa manifests/path templates. Source cũ trong `Data\` được giữ nguyên.

```powershell
python scripts/relocate_prepared_data.py --target-root 'E:\Đồ án\data'
```

Script copy-only, resumable, fail-closed khi destination khác kích thước, kiểm tra split counts, trích KITTI Tracking, tạo group-disjoint Integration manifests và sinh validation report/inventory.

## Kiểm thử và notebooks

- `scripts/verify.ps1`/`.sh`: tests, compile, config JSON và notebook smoke.
- Notebook mặc định smoke mode, không tự tải dataset/checkpoint.
- Full training chạy qua official repository đã pin và config experiment mới.
- Runtime cuối chỉ báo trên RTX 4060 laptop; training dùng Kaggle hoặc RTX 5060 Ti.

Các config có placeholder/`PIN_BEFORE_TRAINING` cố ý fail-closed cho tới khi official revision, checkpoint, license và command được xác minh.
