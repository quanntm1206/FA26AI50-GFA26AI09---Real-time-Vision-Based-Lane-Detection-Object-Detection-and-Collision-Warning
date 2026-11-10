# ADAS_Pipeline_v1 — mirror trên repo nhóm (Khang, 2026-11-10)

Pipeline tích hợp lane ∥ object → khoảng cách/TTC → hành lang ego → cảnh báo, và app Android `android_adas`
(bản port Kotlin, có LS-5 TTC ở `android_adas/app/src/main/java/vn/fa26/adaspipe/Pipeline.kt`).
Repo gốc nằm local trên máy Khang (`D:\FPTUNIVERSITY\Do_an\ADAS_Pipeline_v1`).

| Nhánh trên repo nhóm | Nhánh gốc | Nội dung |
|---|---|---|
| `pipeline/dev-adas-v1` | `master` | E1/E2/E3/E4 (báo cáo tổng Task 2 Chương 6), app + bench, handoff E5 |
| `pipeline/exp-adas-v1-range-v4` | `exp/range-v4` | prior V2-M, hành lang L1, app L1 (`h_lateral`) |
| `pipeline/exp-adas-v1-range-v6` | `exp/range-v6` | + FUc (`range.fusion_gp`, mặc định tắt) |
| `pipeline/exp-adas-v1-range-v7` | `exp/range-v7` | + `ttc.filter` (mặc định `ekf_h`), `range.vehicle_type` (tắt) |

## Lịch sử đã được lọc — SHA khác với báo cáo
Lịch sử được viết lại để bỏ 239 file build Android (`android_bench/app/build`, `android_bench/build`,
`android_bench/.gradle`, ~73 MB `.so`) bị commit nhầm ở commit cũ (đã untrack sau đó). Đó là output build,
tạo lại bằng Gradle, nên **không** đưa lên Drive. SHA commit khác SHA trong báo cáo (vd protocol E1 `990927d`);
mỗi commit có dòng `Original-commit: <sha cũ>`:

    git log --all --grep "Original-commit: 990927d"

Model/weight (CLRNet, D1, …) không nằm trong repo: xem `config.yaml` (đường dẫn qua biến môi trường
`ADAS_MATERIAL`, `QUAN_REPO`, `DOAN_ROOT`) và Drive `ADAS/` (Pipeline-material). Mỗi weight kiểm SHA-256 khi nạp.
