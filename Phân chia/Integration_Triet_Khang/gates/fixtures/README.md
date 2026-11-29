# Fixtures

`example_pass/{triet,khang,integration}` = bài nộp **giả** (mọi số là placeholder `SYNTHETIC_FIXTURE_NOT_A_RESULT`), chỉ để xem format và để test gate. Không trích số từ đây vào báo cáo.

Kết quả gate hiện tại trên fixture:
- `khang`, `integration`: `READY`.
- `triet`: `INCOMPLETE` — DET-01 = PENDING vì sha256 pack `bdd100k_det_yolo_v2` (sửa lỗi v1 thiếu pedestrian/motorcycle/bicycle) chưa được đăng ký trong `protocol/dataset_registry_v1.json` (pack chưa build); VTC-01 = PENDING tương tự cho `vehicle_type_cls_v1`. Đây là hành vi đúng.

Sinh lại: `python gates/make_fixtures.py --out <thư mục mới>` (không ghi đè thư mục đã có).
