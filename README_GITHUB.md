# Bản trên GitHub (2026-11-21) — lịch sử đã lọc

Bản copy của repo local `ADAS_Pipeline_v1` nhánh `exp/math-model-v13` (tip local `6a0025c`). Mỗi commit có dòng
`Original-commit: <sha>`. Đã bỏ khỏi lịch sử: `android_bench/app/build/` (output build Android: `.so` ONNX Runtime 12–20 MB/ABI, tạo lại
bằng `./gradlew assembleRelease`). Chế độ math / model của khoảng cách và TTC cần repo `Distance_TTC_v2` (nhánh `ttc/dev-oxs-v13-20261121`)
tại `{root}/Distance_TTC_v2` hoặc biến môi trường `DTT_REPO` — xem mục "Chế độ math vs model" trong `README.md`.
