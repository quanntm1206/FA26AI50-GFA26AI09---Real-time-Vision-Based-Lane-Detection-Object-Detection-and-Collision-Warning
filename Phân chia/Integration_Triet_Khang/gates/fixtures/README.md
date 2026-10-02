# Fixtures

`example_pass/{triet,khang,integration}` = bài nộp **giả** (mọi số là placeholder `SYNTHETIC_FIXTURE_NOT_A_RESULT`), chỉ để xem format và để test gate. Không trích số từ đây vào báo cáo.

Kết quả gate hiện tại trên fixture:
- `khang`, `integration`: `READY`.
- `triet`: `INCOMPLETE` — SEG-01 = PENDING vì sha256 pack BDD100K ins_seg chưa được đăng ký trong `protocol/train_protocol_v1.json` (pack chưa build). Đây là hành vi đúng.

Sinh lại: `python gates/make_fixtures.py --out <thư mục mới>` (không ghi đè thư mục đã có).
