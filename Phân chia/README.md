# Hướng dẫn chung - Ba full pipeline

## Mục tiêu đã chốt

Mỗi thành viên phải chạy được pipeline hoàn chỉnh:

`Video/Image -> Lane -> Detection -> Tracking -> Metric Depth -> TTC/Risk -> Visualization/Artifacts`

Mỗi người chỉ nghiên cứu sâu và train/fine-tune một component. Các component còn lại dùng reference stack đã khóa:

| Thành viên | Component chuyên sâu | Baseline bắt buộc |
|---|---|---|
| Triết | Detection/Tracking | YOLOv10n, YOLOv10s, YOLOv10m + ByteTrack |
| Quân | Lane Detection và final integration | Canny-Hough, UFLD-R18, LaneATT, RESA, CLRNet |
| Khang | Metric Depth/TTC | Depth Anything V2 Metric Small, Metric3D, UniDepth x 4 TTC methods |

Reference stack chung là UFLD-R18 + YOLOv10s + ByteTrack + Depth Anything V2 Metric Small + robust temporal TTC. Không ghi đè reference config/checkpoint khi thử cải tiến.

## Bắt đầu từ đâu?

1. Đọc `README.md` và `DATASET_PATHS.md` trong folder cá nhân.
2. Đặt `ADAS_DATA_ROOT` theo `E:\Đồ án\data\README.md`.
3. Chạy `notebooks/00_contract_demo.ipynb` rồi notebook chuyên sâu.
4. Chạy `scripts/verify.ps1` hoặc `scripts/verify.sh` trước khi train.
5. Chạy reference pipeline trên Integration manifest trước khi thay model chuyên sâu.

## Nhận data để train

Upload packages nằm tại `E:\Đồ án\upload_packages`. Không gửi nguyên canonical data root.

| Thành viên | Package chuyên sâu | Package dùng chung |
|---|---|---|
| Triết | `01_TRIET_KAGGLE` | `00_SHARED_INTEGRATION` |
| Quân | `02_QUAN_CULANE` | `00_SHARED_INTEGRATION` |
| Khang | `03_KHANG_DEPTH_TTC` | `00_SHARED_INTEGRATION` |

Sau khi tải/mount, chạy `verify_data.py`; chỉ tiếp tục khi kết quả là `READY`. Nếu hai package nằm ở hai thư mục khác nhau, chạy `prepare_member_view.py` để tạo một `ADAS_DATA_ROOT` thống nhất. Không upload `_SEALED_TEST_DO_NOT_UPLOAD`.

## Shared files không được tự sửa

- `src/adas_baselines/contracts.py` và `pipeline.py`.
- Dataset official split, class order, coordinate/unit convention và evaluator formulas.
- Baseline configs đã dùng trong bảng đối chứng.
- Các cell contract ở đầu notebook.

Nếu cần thay đổi, Quân mở đề xuất có lý do, migration note và regression test. Chỉ merge sau khi cả ba bundle được cập nhật đồng thời.

## Output và cách ghép

Mỗi adapter trả `FrameRecord` contract v1. Ghép theo `frame_id`, timestamp, coordinates, units và null semantics. Checkpoint không phải interface; prediction chuẩn hóa mới là interface.

```text
LaneEstimate -----------------------\
Detections + track_id ---------------+--> IntegratedPipeline --> TTC/Risk --> Demo
Metric Depth -----------------------/
```

Mỗi run lưu tại `artifacts/<component>/<model>/<run_id>/` và có config, run manifest, JSONL, summary JSON, CSV, raw evaluator output, timing/VRAM, failure cases và checkpoint hash/link khi có.

## Definition of Done chung

- Environment tái tạo được và notebook restart-and-run-all thành công.
- Có full experiment chạy lại được bằng CLI/config, không chỉ output chụp màn hình.
- Có dataset/split manifest hash, seed, revision, hardware và dependency snapshot.
- Báo accuracy, FPS, p95 latency và peak VRAM theo cùng protocol.
- Có baseline table, ablation, failure cases, limitations và report section.
- Full pipeline replay xuất JSONL/video đúng contract, không sửa tay.
- Không thay đổi protected files trong nhánh cá nhân.

## Timeline đến 10/10/2026 (kế hoạch ban đầu, đã hết hiệu lực; hệ thống cuối cùng xem README.md ở thư mục gốc)

| Ngày | Mốc bắt buộc |
|---|---|
| 15-17/09 | Data/README/contract/reference stack được khóa |
| 18-20/09 | Environment, notebook smoke và full reference pipeline |
| 21-27/09 | Specialist baseline screening |
| 28/09-03/10 | Confirmation, seeds/bootstrap CI và ablation |
| 04-06/10 | Ba full pipelines chạy cùng Integration manifest |
| 07-08/10 | Report, figures, tables và demo |
| 09/10 | Review chéo và clean rerun |
| 10/10 | Freeze report, code, checkpoints, manifests và results |

## Quy tắc research

Kết luận phải dựa trên primary paper, official repository/checkpoint và reproduced result. Blog/Kaggle notebook chỉ dùng tham khảo thao tác. Không gọi model tốt nhất độc lập là pipeline tốt nhất: sau 10/10 phải shortlist Pareto và benchmark Fast, Balanced, Accurate, Proposed và Oracle theo [`integration_pipeline_selection_protocol.md`](integration_pipeline_selection_protocol.md).
