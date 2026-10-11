# results/ — kết quả nhỏ đã commit (số liệu của report)

Copy từ `outputs/` (git-ignored) của máy Khang, ngày 2026-10-08. Mỗi `eval/<key>/RUN_DIR.txt` ghi tên run gốc.

| Thư mục | Nội dung |
|---|---|
| `eval/` | `results.json` + `tables.md` + `method_states.json` của mọi lượt chấm (val R1–R4, ablation, test final, paper) |
| `model/` | `b_shape_ens_48_b_residual.json` = model B (3 seed) dùng trong hook runtime; `priors_split_day.json` = prior chiều cao fit trên KITTI train |
| `submission_meta/` | `size_prior_v1.json` (FUS-01), `distance_eval.json` (FUS-03), `manifest.json`, `gate_report.json` (OVERALL READY) |
| `tracking/` | đánh giá end-to-end trên KITTI Tracking 0000–0003 và 0018–0020 |
| `carla/` | FUS-03 chi tiết từng vật + camera của tập CARLA |
| `runtime_parity/` | hàm size-cue của hook chấm trên test object (0.0769) |
| `objects/` | thống kê bảng object, split, phân bố loại xe |
| `TEST_OPENED.json` | thời điểm mở test (1 lần) |
