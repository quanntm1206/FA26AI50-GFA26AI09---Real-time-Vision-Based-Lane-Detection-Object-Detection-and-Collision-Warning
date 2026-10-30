# Distance_TTC_v2 — Khoảng cách + TTC + Cảnh báo (KITTI, camera đơn)

**Một pipeline duy nhất:**

```
Ảnh → YOLOv10s (box + lớp) → Z = f · H_eff[lớp] / h_box → Z(t) qua 5 frame → TTC = Z / v_tiến_lại → Safe / Warning / Critical
```

- `f`: tiêu cự từ calib KITTI. `h_box`: chiều cao box YOLO (px). `H_eff`: "chiều cao hiệu dụng" mỗi lớp, đo từ tập Train (6 con số, xem `report/report.md` §3.3).
- Ngưỡng: Critical ≤ 1,5 s, Warning ≤ 2,7 s (lựa chọn thiết kế, sửa trong `config.yaml`).

## Kết quả (Test lần 2, box YOLO, n = 1.247)

| | AbsRel | MAE (m) |
|---|---|---|
| B1 tam giác đồng dạng, H cố định | 0,0944 | 2,05 |
| B2 DisNet (3 seed) | 0,0801 ± 0,0061 | 1,54 |
| B2e DisNet ensemble 3 seed | **0,0737** | **1,46** |
| **V2 (đề xuất)** | 0,0781 | 1,59 |

V2 ngang DisNet 1 model, thua ensemble ~0,004, không cần train. Test đã mở 2 lần (lý do: sửa lỗi cách đánh giá) — xem report §2.1.

TTC (KITTI Tracking): MAE 0,365 s (box GT) / 1,17 s (YOLO+ByteTrack); recall cảnh báo 0,969 / 0,936. YOLO 9 ms/ảnh trên RTX 5060 Ti.

## Ở đâu có gì

| Thư mục | Nội dung |
|---|---|
| `01_research/papers.md` | Paper đã kiểm chứng + lập luận chọn phương pháp |
| `config.yaml` | Mọi đường dẫn, seed, prior, ngưỡng |
| `src/dtt/` | `kitti_io` đọc dữ liệu · `split` chia theo ngày · `geometry` công thức khoảng cách · `disnet` baseline B2 · `ttc` TTC + cảnh báo · `metrics` |
| `scripts/` | `00` thống kê · `01` split · `03` khoảng cách + ablation · `04` TTC · `05` latency · `06` failure cases · `07_*` detector / video demo |
| `tests/` | `pytest -q tests` |
| `outputs/` | Kết quả JSON (có `_meta`) + hình; `TEST_OPENED_1st_prefix.json` + `TEST_OPENED.json` = 2 lần mở Test |
| `report/` | `report.md` → `report.pdf` (`sh build_pdf.sh`) |

## Chạy

Python: `D:\adas_work\.venv` (torch, ultralytics, opencv, pandas, matplotlib). Lệnh đầy đủ ở cuối `report/report.md`.
