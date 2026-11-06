# Scripts: số → việc → chương

**Môi trường:**
- **V** = `D:/adas_work/.venv` (torch CUDA, transformers, ultralytics; không có sklearn/scipy).
- **P** = `D:/adas_work/.venv_paper` (sklearn, scipy, torch CPU).
- Package đã pin trong `requirements-venv.txt` và `requirements-venv_paper.txt`.

| Script | Env | Việc | Chương |
|---|---|---|---|
| 00_data_stats | V | Thống kê dữ liệu, phễu làm sạch | I |
| 01_make_split | V | Chia theo ngày, holdout, kiểm trùng dHash | I |
| 03_run_distance | V | B1, B2 DisNet, V1, V2, V3 + ablation (mốc tâm). `--open-test` đã dùng 2 lần | II–III |
| 04_run_ttc | V | TTC + cảnh báo trên KITTI Tracking | IV |
| 05_latency | V | Độ trễ từng phần | IV |
| 06_failure_cases | V | Nhóm lỗi, hình ví dụ | III |
| 07_demo_video | V | Video demo | IV |
| 07b_detector_quality | V | P/R/AP50 của detector trên Val | III |
| 10_audit_repeatability | P | Kiểm độ lặp lại R1–R5 | V |
| 11_audit_accuracy | P | Ngân sách lỗi, mốc mặt gần | V |
| 12b_disnet_reference → 12_select_on_val | V → P | DisNet theo mốc; chọn SVR trên Val | V |
| 13_independence_tracking | P | Chuỗi Tracking độc lập | V |
| 15_lodo, 14_confirm | P | LODO; cổng G1–G6 của v4 | V |
| 16_carla_exploratory, 17_v4_figures | P | CARLA (mô tả), bảng/hình v4 | V |
| 40–45 | P | Ước lượng tiêu cự từ ảnh (kết quả âm) | VI |
| 50_fm_cache | V | Depth Anything V2 theo vật (không đọc D3) | VII |
| 52_select_v6 | V | Oracle holdout, chọn CAND trên Val, viết protocol | VII |
| 53_lodo_v6 | V | LODO cho CAND (G3) | VII |
| 56_test3_confirm | V | Mở D3 lần 3 (đã dùng; luôn từ chối vì `TEST_OPENED_3rd.json` đã có) | VII |
| 90_snapshot_results | V | Chép kết quả đã ghim vào `results/` (+ MANIFEST) | — |
| 91_verify_reproduce | V | Chạy lại 52 + 53 từ đầu vào đã ghim, so với `results/` | — |

**Không có số 02, 08, 09, 18–39, 46–49, 51, 54, 55, 57.** Đó là chỗ trống trong cách đánh số, không phải script bị xoá.
