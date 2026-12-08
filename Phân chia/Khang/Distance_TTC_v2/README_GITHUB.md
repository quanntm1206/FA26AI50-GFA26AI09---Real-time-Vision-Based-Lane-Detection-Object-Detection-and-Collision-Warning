# Bản trên GitHub (2026-11-21) — lịch sử đã lọc

Bản copy của repo local `Distance_TTC_v2` nhánh `exp/v13-ttc-model` (tip local `cc26db6`). Mỗi commit có dòng `Original-commit: <sha>`
trỏ về commit local (SHA khác vì lịch sử được viết lại). Đã bỏ khỏi toàn bộ lịch sử:

| File | Lý do | Ở đâu |
|---|---|---|
| `results/20261109T054330Z_vtype_export/vtype_fp32.onnx`, `vtype_int8.onnx` | model phân loại loại xe (v8, kết quả âm, không dùng trong pipeline), 10 + 2.8 MB | Drive `ADAS/pipeline_khang_depth_ttc_20261110/` (lần push 2026-11-10) |
| `results/20261109T054033Z_vtype_kitti/grid_val_by_pred.jpg` | ảnh ghép crop KITTI (dữ liệu bên thứ 3) | tái tạo bằng `scripts/72_vtype_kitti.py` |

Model dùng trong pipeline (`results/v13_deploy/`: L1 ensemble int8 10 MB, OX-M int8 1.4 MB) **được giữ**. Dữ liệu (KITTI, nuScenes, Argoverse 2) và `outputs/`
không nằm trong repo. Xem `README.md`.
