# Distance_TTC_v2 — mirror trên repo nhóm (Khang, 2026-11-10)

Module ước lượng khoảng cách + TTC bằng camera đơn (KITTI). Repo gốc nằm local trên máy Khang
(`D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2`), được đẩy lên đây để máy khác dùng (app AdasTest, prompt
`PROMPT_APP_TEST_DEPTH_TTC_20261110.md`).

| Nhánh trên repo nhóm | Nhánh gốc | Nội dung |
|---|---|---|
| `pipeline/dev-depth-ttc` | `master` | V2/V2-M prior, FUc, DisNet, LS-5, EKF-h (`src/dtt/ttc_kf.py`), focal module, khoa_luan.md |
| `pipeline/exp-depth-ttc-v10` | `exp/ttc-v10` | master + TTC từ ảnh (OX-M/OX-P), Phụ lục H |

Đọc trước: `README.md`, `report/khoa_luan.md` (bản luận văn), `report/report.md` (nhật ký thí nghiệm).

## Lịch sử đã được lọc — SHA khác với báo cáo
Trước khi đẩy, lịch sử git được viết lại (`git filter-branch`) để bỏ model và ảnh dataset khỏi repo nhóm.
Mọi SHA commit vì vậy **khác** SHA trích trong báo cáo (vd protocol `0614f72`, `21e523e`). Mỗi commit có dòng
`Original-commit: <sha cũ>` ở cuối message; tra bằng:

    git log --all --grep "Original-commit: 0614f72"

## File không có trên GitHub (đã chuyển lên Google Drive)
Drive: `ADAS/pipeline_khang_depth_ttc_20261110/`
(https://drive.google.com/drive/folders/1OAWBE4ACdTg_hA4C4MPWOx-n0S3N-qn3)

| Đường dẫn trong repo | File trên Drive | SHA-256 |
|---|---|---|
| `results/20261109T054330Z_vtype_export/vtype_int8.onnx` | `vtype_int8.onnx` | `741f164416c44fe3883850d6ea0c09cb1c51bfa6788863a2fca770597fa94f1a` |
| `results/20261109T054330Z_vtype_export/vtype_fp32.onnx` | `vtype_fp32.onnx.part0` + `.part1` (chia vì giới hạn upload) | `b87875aa8e79a2dd081fa9aa6ecd3f1e75ff8e85eaabd6d0281f4b6d73ddb317` |
| `results/20261109T054033Z_vtype_kitti/grid_val_by_pred.jpg` | `grid_val_by_pred.jpg` (ảnh crop KITTI) | `6eec9354c301f60ab8b89743859aced14ec3f095227c59095e382da01cea9ca0` |

Ghép bản fp32:

    cat vtype_fp32.onnx.part0 vtype_fp32.onnx.part1 > vtype_fp32.onnx
    sha256sum vtype_fp32.onnx   # phải ra b87875aa...

Các model này là bộ phân loại kiểu xe VTID2 — **kết quả âm** (khoa_luan Phụ lục G), không dùng trong app.
Dữ liệu KITTI và các output lớn (`outputs/`) không nằm trong repo (gitignore); bản snapshot JSON để tái lập ở `results/`.
