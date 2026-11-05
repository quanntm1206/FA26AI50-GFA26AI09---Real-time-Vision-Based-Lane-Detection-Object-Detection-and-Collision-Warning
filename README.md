# Distance_TTC_v2 — Khoảng cách + TTC + Cảnh báo (KITTI, camera đơn)

**Một pipeline duy nhất:**

```
Ảnh → YOLOv10s (box + lớp) → Z = f · H_eff[lớp] / h_box → Z(t) qua 5 frame → TTC = Z / v_tiến_lại → Safe / Warning / Critical
```

- `f`: tiêu cự từ calib KITTI. `h_box`: chiều cao box YOLO (px). `H_eff`: "chiều cao hiệu dụng" mỗi lớp, đo từ tập Train (6 con số, xem `report/report.md` §3.3).
- Ngưỡng: Critical ≤ 1,5 s, Warning ≤ 2,7 s (lựa chọn thiết kế, sửa trong `config.yaml`).

## Cập nhật 2026-10-30: đọc trước

Kiểm định ở `report/report.md` Chương V cho thấy `H_eff` (V2) đo khoảng cách **tới tâm xe**. So với **mặt gần nhất** (mốc va chạm), V2 báo xa hơn thực tế.

| Val, box YOLO, mốc mặt gần (n = 3.002) | AbsRel | Bias |
|---|---|---|
| V2 đang dùng trong pipeline | 0,1210 | +0,089 |
| **V2-M (đề xuất): `Z = f·H/h`, H fit theo mặt gần** | **0,0831** | +0,013 |
| SVR theo paper Tomas 2023 (S1) | 0,0821 | +0,014 |

SVR bị loại theo cổng chốt trước: LODO gộp xấu hơn V2-M +0,0026 [+0,0017; +0,0034]. Prior V2-M: `protocols/priors_near_v2m.json`. Nhánh `exp/range-v4` trong `ADAS_Pipeline_v1` áp prior này, **chưa merge**: hành lang đã chỉnh để giữ FCW cũ (§5.10); lead-only và THW đã qua, cut-in không qua cổng số alert, L1 trên app đã build nhưng chưa chạy trên A73 (§5.11). Đính chính cho báo cáo tổng và slide: `report/DINH_CHINH_bao_cao_tong_va_slide.md`.

## Cập nhật 2026-11-03: ước lượng tiêu cự từ ảnh (`src/dtt/focal`, report Chương VI)

Module chỉ dùng ảnh: điểm tụ (IAC) và tự hiệu chỉnh từ hai khung hình. Toán kiểm bằng test tổng hợp (`56 passed`). Trên KITTI, protocol khoá trước, **G1–G4 FAIL**:
- chỉ 1/15 chuỗi test trả số (0007, sai −3,4%); số còn lại bị từ chối vì xe gần như đi thẳng hoặc kết quả không ổn định;
- điểm tụ ảnh tĩnh lệch −8,5% (D2) và −15,8% (dev D1).

Chưa thay được bàn cờ; chỉ dùng làm kiểm tra chéo khi có đoạn xe rẽ.

## Cập nhật 2026-11-05: FUc (Chương VII)

`FUc` = V2-M gộp theo độ bất định với cue mặt đường `f_y·H_cam/(y2 − c_y)`. Cue này tự hiệu chỉnh theo từng camera bằng trung vị `GP/V2-M` trên các detection, không dùng nhãn. Không train; khoảng 0,002 ms/vật.

| Test D3 lần mở thứ 3 (khoá trước, `protocols/protocol_v6.json`), mốc mặt gần, n = 1.247 | AbsRel |
|---|---|
| V2-M | 0,0878 |
| **FUc** | **0,0707**, Δ −0,0172 [−0,0207; −0,0141], 5/5 cổng |

Lợi ích chủ yếu đến từ box YOLO; với box GT thì không có lợi trên D3. Model depth tải sẵn (Depth Anything V2) không giúp. Trong pipeline: nhánh `exp/range-v6`, `range.fusion_gp.enabled` mặc định tắt, chưa merge.

## Kết quả cũ, theo mốc tâm xe (Test lần 2, box YOLO, n = 1.247)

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
| `protocols/` | `protocol_v4.json` (khoá trước khi chấm), `priors_near_v2m.json` |
| `report/` | `report.md` → `report.pdf` (`sh build_pdf.sh`) |

## Chạy

Python: `D:\adas_work\.venv` (torch, ultralytics, opencv, pandas, matplotlib). Lệnh đầy đủ ở cuối `report/report.md`.
