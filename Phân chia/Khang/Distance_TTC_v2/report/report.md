---
title: "Ước lượng khoảng cách, TTC và cảnh báo va chạm bằng camera đơn trên KITTI"
subtitle: "Báo cáo Task 2 — Review lần 2 (module Khoảng cách + TTC)"
date: "2026-10-28"
---

> **Đây là nhật ký thí nghiệm (2026-10-28 → 11-05), giữ nguyên để truy vết.** Bản khoá luận chính là `report/khoa_luan.md` (PDF: `report/khoa_luan.pdf`). Một số số và giải thích ở đây đã được thay thế; khi khác nhau, dùng bản khoá luận.

# Tóm tắt (đọc 1 phút)

**Bài toán.** Từ 1 camera trước xe: (1) phát hiện xe/người xung quanh bằng YOLO, (2) tính **khoảng cách** tới từng vật bằng **tam giác đồng dạng**, (3) theo dõi khoảng cách theo thời gian để tính **TTC** (time-to-collision), (4) **cảnh báo** người lái 3 mức Safe / Warning / Critical.

**Pipeline (1 đường thẳng, không nhánh phụ):**

```
Ảnh → YOLOv10s (box + class) → Z = f·H/h (tam giác đồng dạng) → Z(t) qua 5 frame → TTC = Z / v_tiến_lại → mức cảnh báo
```

**Kết quả chính (Test, box từ YOLO, n = 1.247 vật; lần mở Test thứ 2 — sau khi sửa lỗi review, xem §2.1):**

| Phương pháp | AbsRel ↓ [CI 95%] | MAE (m) ↓ | δ<10% ↑ |
|---|---|---|---|
| B1 — tam giác đồng dạng, chiều cao "sách giáo khoa" | 0,0944 [0,0896; 0,0993] | 2,053 | 0,640 |
| B2 — DisNet (MLP), trung bình 3 seed | 0,0801 ± 0,0061 | 1,540 | 0,696 |
| B2e — DisNet, ensemble 3 seed | **0,0737** [0,0700; 0,0776] | **1,464** | 0,731 |
| **V2 (đề xuất) — tam giác đồng dạng + chiều cao hiệu dụng học từ Train** | 0,0781 [0,0736; 0,0829] | 1,593 | **0,739** |

- V2 giảm AbsRel so với B1 **−0,0163** chỉ bằng cách thay **6 con số** (chiều cao mỗi lớp), không train mạng.
- V2 **ngang DisNet 1 model** (chênh −0,0020, CI [−0,0051; +0,0012] chứa 0) và **thua ensemble 3 DisNet ~0,004** — giống hệt kết luận trên Val (V2 0,0822 / DisNet 0,0829 / ensemble 0,0780). Ưu điểm của V2: không train, không dao động theo seed, giải thích được bằng 1 công thức; δ<10% cao nhất.
- TTC trên KITTI Tracking (18 chuỗi, 24.629 frame): MAE **0,365 s** (box GT) / **1,17 s** (YOLO + ByteTrack, median 0,38 s); recall cảnh báo (Warning+Critical) **0,969 / 0,936**.
- Phát hiện quan trọng (có chứng minh + số): **sai prior chiều cao làm khoảng cách sai, nhưng không làm TTC sai** — đổi prior từ B1 sang V2 giảm sai số khoảng cách trên Tracking 2,32 → 1,65 m nhưng TTC MAE giữ nguyên 0,365 s.
- Tốc độ: YOLO 9,1 ms/ảnh trên RTX 5060 Ti (110 FPS); khoảng cách + TTC < 0,3 ms/frame trên CPU.

**Cập nhật 2026-10-30 (Chương V, đọc trước khi dùng các số trên):**

- Các AbsRel ở bảng trên đo **tới tâm xe** (`location.Z`). Với cảnh báo va chạm, đại lượng đúng là khoảng cách **tới mặt gần nhất**. So với mốc này, V2 báo xa hơn thực tế: AbsRel Val tăng 0,0822 → 0,1210, bias Car +13,6% (box YOLO).
- **Phương án đề xuất mới là V2-M:** vẫn `Z = f·H/h` nhưng `H` fit đúng mốc mặt gần. AbsRel Val 0,0831, bias +1,3%.
- Cải tiến theo paper Tomas 2023 (SVR) **bị loại** theo cổng chốt trước: LODO gộp xấu hơn V2-M +0,0026 [+0,0017; +0,0034].
- Giải thích "phối cảnh" ở bản trước đã được đính chính (§3.3).

**Cập nhật 2026-11-05 (Chương VII):** phương án **FUc** = V2-M gộp với cue mặt đường tự hiệu chỉnh theo camera (không train, không dùng nhãn), chấm một lần trên Test D3 lần mở thứ 3 với danh sách khoá trước. AbsRel mặt gần, box YOLO: **V2-M 0,0878 → FUc 0,0707, Δ −0,0172 [−0,0207; −0,0141]**, qua 5/5 cổng. Với box GT không có lợi trên D3. Model depth tải sẵn (Depth Anything V2) không giúp. Mức bằng chứng Moderate.

**Mọi số trong báo cáo được đọc từ file JSON trong `outputs/` (đường dẫn ghi ở từng bảng).**

---

# Chương 0 — Research: chọn phương pháp

Bảng paper đã kiểm chứng ở `01_research/papers.md`. Lập luận rút ra:

1. **Tam giác đồng dạng (pinhole).** Vật cao `H` mét ở khoảng cách `Z` chiếu lên ảnh cao `h` pixel với tiêu cự `f` pixel: `h/f = H/Z` ⇒ **`Z = f·H/h`**. `f` có trong calib KITTI, `h` lấy từ box YOLO, chỉ `H` là phải *giả định theo lớp* ⇒ sai số đến từ (i) `H` giả định sai, (ii) `h` đo sai (box lệch, bị che, bị cắt mép). Dùng chiều cao vì chiều rộng box đổi theo góc nhìn xe.
2. **Baseline B1** = công thức trên với `H` cố định (Car 1,5 m, Van 2,0, Truck 3,0, Tram 3,5, Pedestrian/Cyclist 1,75 m) — cách làm phổ biến trong các hệ FCW camera đơn [Dagan 2004; Stein 2003].
3. **Baseline B2** = **DisNet** [Haseeb 2018]: MLP 3×100 nơ-ron, vào `1/h, 1/w, 1/đường chéo` (tương đối) + kích thước trung bình lớp → ra khoảng cách. Là đại diện "học máy" có số liệu KITTI để so sánh.
4. **TTC.** TTC = `Z / v_tiến_lại`. Hai cách: (a) đạo hàm chuỗi `Z(t)`; (b) **scale-change** [Dagan 2004]: vì `Z ∝ 1/h` nên `TTC ≈ 1 / (d ln h / dt)` — `H` bị triệt tiêu. Đây là cơ sở lý thuyết cho phát hiện "prior sai không làm TTC sai" (kiểm chứng ở Chương IV).
5. **Ngưỡng cảnh báo.** Euro NCAP định nghĩa TTC (thời gian đến va chạm nếu giữ nguyên vận tốc) nhưng không tìm được 1 ngưỡng chung áp cho mọi kịch bản ⇒ ngưỡng **Warning ≤ 2,7 s, Critical ≤ 1,5 s là lựa chọn thiết kế**, nằm trong `config.yaml`, không khẳng định là chuẩn.

---

# Chương I — Dữ liệu (Dataset pipeline)

## 1.1 Nguồn dữ liệu

| Dataset | Nguồn | Online/Offline | Số mẫu | Định dạng | Dung lượng | Trường dùng |
|---|---|---|---|---|---|---|
| KITTI Object 2D/3D (training) | cvlibs.net/datasets/kitti [Geiger 2012] | Public, tải về dùng offline | 7.481 ảnh, 51.865 nhãn | PNG + TXT | ảnh 5.932,6 MB; nhãn 4,0 MB; calib 11,5 MB | type, truncated, occluded, bbox 2D, dimensions (h,w,l), location Z, calib P2 |
| KITTI Tracking (training) | như trên | Public, offline | 18 chuỗi (0000–0020, thiếu 4/9/13), 10 Hz | PNG + TXT | ảnh ~5,0 GB; nhãn 7,6 MB | frame, track_id, type, bbox, location Z |

- **Nhóm không thu thập dữ liệu offline riêng: 0 mẫu.** Toàn bộ là public dataset.
- Nhãn là **nhãn gốc KITTI** (đo bằng LiDAR + người gán của KITTI) ⇒ nhóm không gán nhãn, **không có Cohen's Kappa** (không có nhiều người gán).
- Ảnh không cùng kích thước: 4 cỡ (1242×375: 6.057 ảnh; 1224×370: 770; 1238×374: 358; 1241×376: 296) — mỗi cỡ ứng với 1 ngày ghi hình / 1 bộ calib.
- **Ground truth khoảng cách** = `location.Z` (khoảng cách dọc trục camera, mét) — đúng đại lượng TTC cần.

## 1.2 Làm sạch

![Funnel làm sạch nhãn KITTI Object](../outputs/20261028T054013Z_data_stats/fig_cleaning_funnel.png){width=85%}

| Bước | Tiêu chí | Còn lại | Bỏ đi |
|---|---|---|---|
| 0 | Tất cả nhãn | 51.865 | — |
| 1 | Bỏ `DontCare`, `Misc`, `Person_sitting` (không có kích thước/ý nghĩa cho khoảng cách) | 39.375 | 12.490 |
| 2 | Chiều cao box ≥ 25 px (box quá nhỏ, `h` sai 1 px = sai >4% khoảng cách) | 34.884 | 4.491 |
| 3 | occluded ≤ 1 (bỏ vật bị che nặng/không rõ) | 25.622 | 9.262 |
| 4 | truncated ≤ 0,3 (bỏ vật bị cắt mép ảnh >30%) | 22.674 | 2.948 |
| 5 | Z ≥ 1 m | 22.674 | 0 |

Tiêu chí 2–4 theo mức "Moderate" của KITTI benchmark. Không có giá trị thiếu (missing) trong nhãn KITTI. Chuẩn hoá: mỗi ảnh dùng **tiêu cự của chính calib của nó** (fx = 707,0–721,5 px) — không giả định 1 camera chung.

**Kiểm tra trùng lặp:** dHash 8×8 trên cả 7.481 ảnh, ngưỡng Hamming ≤ 4: 40.594 cặp gần trùng (chủ yếu frame liên tiếp cùng chuỗi), trong đó **chỉ 8 cặp nằm ở 2 tập khác nhau** (0,02%). (`outputs/20261028T053937Z_split/summary.json`)

## 1.3 Chia Train/Val/Test chống rò rỉ

KITTI Object lấy frame từ các video; frame liền kề gần như giống hệt nhau ⇒ **chia ngẫu nhiên theo ảnh sẽ rò rỉ**. Nhóm chia **theo ngày ghi hình** (các ảnh chung 1 calibration = 1 ngày), cả ngày thuộc về đúng 1 tập:

| Tập | Ngày (fx) | Ảnh | Tỷ lệ | Vật sau lọc |
|---|---|---|---|---|
| Train | D1 (721,54) | 6.057 (909 làm holdout cho early-stopping DisNet — chọn theo **cụm ảnh gần trùng** dHash, nên 0 cặp gần trùng nằm vắt train↔holdout; trước khi sửa là 3.425 cặp) | 81,0% | 17.531 |
| Val | D2 (707,05) + D4 (718,86) | 1.066 | 14,2% | 3.662 |
| Test | D3 (718,34) | 358 | 4,8% | 1.481 |

**Đánh đổi (nói thẳng):** KITTI chỉ có 4 bộ calib và 1 ngày chiếm 81% ảnh ⇒ không thể đạt 70/15/15. Chọn chống leakage thay vì tỷ lệ đẹp ⇒ Test nhỏ (358 ảnh, 1 ngày, **0 Truck, 0 vật > 60 m**) ⇒ CI trên Test rộng hơn Val.

## 1.4 Thống kê và mất cân bằng (định lượng)

![Phân bố lớp theo tập](../outputs/20261028T054013Z_data_stats/fig_class_per_split.png){width=85%}

| Lớp (Train, sau lọc) | Số vật | Tỷ lệ |
|---|---|---|
| Car | 13.656 | 77,9% |
| Pedestrian | 1.178 | 6,7% |
| Van | 1.023 | 5,8% |
| Cyclist | 741 | 4,2% |
| Truck | 673 | 3,8% |
| Tram | 260 | 1,5% |

- **Imbalance ratio lớn nhất / nhỏ nhất = 13.656 / 260 = 52,5 : 1** (Car : Tram). Car : Cyclist = 18,4 : 1.
- Mất cân bằng theo **khoảng cách** (Train): 0–20 m 6.452 (36,8%), 20–40 m 8.125 (46,3%), 40–60 m 2.500 (14,3%), > 60 m **454 (2,6%)** ⇒ tỷ lệ 20–40 m : >60 m = 17,9 : 1.
- Phân bố Val khác Train: Pedestrian chiếm 43,0% Val (1.574/3.662) so với 6,7% Train ⇒ đây là **domain shift giữa các ngày** (D2 là cảnh đô thị đông người).

![Phân bố khoảng cách theo tập](../outputs/20261028T054013Z_data_stats/fig_distance_per_split.png){width=85%}

## 1.5 Xử lý mất cân bằng

- **Phương pháp hình học (B1, V1, V2) không train ⇒ không cần cân bằng**; thay vào đó báo cáo metric **tách theo lớp và theo khoảng cách** để lớp hiếm không bị che khuất bởi Car.
- **DisNet (B2)** có train ⇒ dùng **trọng số mẫu trong loss = 1/√(tần suất ô (lớp × bin khoảng cách))**, chuẩn hoá trung bình 1, **chỉ tính trên Train** (Val/Test giữ nguyên phân bố gốc). Lý do gắn với dữ liệu: lỗi khoảng cách lớn nhất nằm ở vật xa và lớp hiếm (bảng 3.4), đúng các ô hiếm. Dùng căn bậc hai thay vì 1/tần suất vì ô nhỏ nhất (Tram > 60 m) chỉ vài mẫu — trọng số 1/tần suất sẽ làm loss bị vài mẫu chi phối.

![Tỷ trọng hiệu dụng mỗi ô trước/sau khi đặt trọng số](../outputs/20261028T060235Z_distance_val_yolo/fig_weights_before_after.png){width=85%}

## Trả lời câu hỏi phản biện Chương I

| Câu hỏi | Trả lời |
|---|---|
| Dữ liệu offline bao nhiêu mẫu? | 0 — chỉ dùng public KITTI Object + Tracking. |
| Nhận xét mất cân bằng định lượng? | Car 77,9% / Tram 1,5%, ratio 52,5:1; >60 m chỉ 2,6%. |
| Chia trước hay sau augmentation? | Không dùng augmentation/oversampling. Trọng số chỉ tính trên Train, sau khi chia. |
| Kiểm tra trùng lặp giữa tập? | Có: 8 cặp gần trùng giữa các tập trên 7.481 ảnh (dHash ≤ 4); chia theo ngày nên không frame liền kề nào nằm 2 tập. |
| Ai gán nhãn? | KITTI gán (LiDAR + annotator); nhóm không gán ⇒ không có Kappa. |
| Vì sao chọn kỹ thuật cân bằng này? | Lỗi tập trung ở lớp hiếm + vật xa; 1/√freq tránh để vài mẫu Tram xa chi phối loss. |

---

# Chương II — Tái dựng 2 baseline

## 2.1 Cấu hình đồng nhất

| Hạng mục | Giá trị |
|---|---|
| Phần cứng | Intel i5-14400F (8 thread), NVIDIA RTX 5060 Ti 16 GB, Windows 11 |
| Phần mềm | Python 3.11.9, torch 2.11.0+cu128, ultralytics 8.4.171 |
| Detector (dùng chung mọi phương pháp) | YOLOv10s (`yolov10s_best.pt`, của nhóm), imgsz 640, conf 0,25, match GT bằng IoU ≥ 0,5 |
| Seed | 17 (split, bootstrap, chọn ví dụ); DisNet 3 seed 17 / 29 / 41 |
| DisNet | 3 lớp ẩn × 100, SELU, Adam lr 1e-3, batch 256, tối đa 200 epoch, early-stop patience 20 theo AbsRel holdout |
| Cấu hình | `config.yaml` (hash SHA-256 lưu trong `_meta` mọi file kết quả) |

Đánh giá ở 2 chế độ: **GT box** (cô lập lỗi của công thức khoảng cách) và **YOLO box** (pipeline thật; ghép 1-1 tham lam theo IoU ≥ 0,5: 82,0% vật Val, 84,2% vật Test được ghép).

**Lịch sử mở Test (minh bạch):** Test đã mở **3 lần** (lần 3 ngày 2026-11-05, Chương VII).

| Lần | Thời điểm (UTC) | Code | Lý do | Kết quả lưu ở |
|---|---|---|---|---|
| 1 | 2026-10-28 05:48:59 | trước khi sửa lỗi review | đánh giá cuối sau khi chọn V2 trên Val | `outputs/TEST_OPENED_1st_prefix.json`, `outputs/20261028T054925Z_ablation_test` |
| 2 | 2026-10-28 06:07:54 | sau khi sửa 3 lỗi review (§4.6) | lỗi ở **cách đánh giá** (ghép box, holdout DisNet), không phải chọn phương pháp | `outputs/TEST_OPENED.json`, `outputs/20261028T060818Z_ablation_test` |
| 3 | 2026-11-05 07:39:41 | protocol v6 commit `7bd82ec` | chấm một lần danh sách mô hình khoá trước (V2-M, FUc và các ứng viên phụ), theo yêu cầu của user | `outputs/TEST_OPENED_3rd.json`, `outputs/20261105T074034Z_test3_confirm` |

Giữa 2 lần **không có quyết định nào dựa trên số Test**: V2 được chọn từ Val trước lần 1; lần 2 chỉ chạy lại cùng các phương pháp bằng code đã sửa. Báo cáo dùng số lần 2; số lần 1 giữ trong bảng §3.5 để đối chiếu. Số **Val** là bản sau khi sửa (`outputs/20261028T060235Z_ablation_val`).

## 2.2 Paper vs Thực nghiệm

| Baseline | Paper báo | Nhóm đo (Val, GT box) | Nhóm đo (Test, GT box) | Chênh lệch |
|---|---|---|---|---|
| B1 tam giác đồng dạng, H cố định | Không có số KITTI cùng giao thức trong paper đã kiểm chứng (Dagan/Stein là hệ thống thương mại, không báo AbsRel) | AbsRel 0,1025 [0,0991; 0,1061] | 0,0875 [0,0839; 0,0913] | n/a |
| B2 DisNet | AbsRel ≈ 0,106 trên KITTI (số **trích lại** từ bảng của DistFormer, chưa đọc bản gốc) | 0,0708 ± 0,0127 (3 seed); ensemble 0,0672 | 0,0696 ± 0,0124 [0,0670; 0,0722]; ensemble 0,0632 | thấp hơn paper ~3,5 điểm % (tốt hơn) |

## 2.3 Gap Analysis

**B2 (DisNet) cho kết quả TỐT hơn số paper ~3,5 điểm phần trăm ⇒ kiểm tra rò rỉ trước:**

- Rò rỉ ảnh: chia theo ngày ⇒ không frame liền kề nào ở 2 tập; chỉ 8/40.594 cặp gần trùng nằm khác tập. Holdout (early-stopping) lấy từ ngày Train, không đụng Val/Test ⇒ **không có bằng chứng rò rỉ sang Val/Test**.
- Có 1 rò rỉ **bên trong Train** đã tìm ra và sửa: holdout ban đầu là frame ngẫu nhiên ⇒ 3.425 cặp gần trùng vắt train↔holdout ⇒ early-stopping lạc quan. Sau khi chọn holdout theo cụm (0 cặp vắt), DisNet Val GT box đổi 0,0620 ± 0,0024 → **0,0708 ± 0,0127** — std tăng 5 lần, tức DisNet nhạy với seed hơn nhiều so với số cũ cho thấy.
- Nguyên nhân có bằng chứng:
  - **(c) Tiền xử lý / tập đánh giá khác:** nhóm lọc theo mức Moderate (bỏ box < 25 px, bị che nặng, bị cắt >30%) — những vật này chính là vật khó; paper DisNet đánh giá cả vật xa (dải "long range"). Bằng chứng: AbsRel tăng theo khoảng cách (V1: 0,091 ở 0–20 m → 0,217 ở > 60 m, Val).
  - **(a) Domain/GT khác:** DisNet gốc dùng GT khoảng cách từ laser tới vật (Euclid), nhóm dùng `Z` của nhãn 3D KITTI (trục camera).
  - **(d) Thông tin lớp:** B2 dùng **lớp GT** để tra kích thước trung bình (đúng paper), nên B2 trên GT box là cận trên lạc quan; trên YOLO box B2 tụt về 0,0829 (Val) / 0,0801 (Test lần 2).
- (b) hyperparameter: dùng đúng kiến trúc/optimizer của paper; nhưng 3 seed lệch nhau ± 0,0127 ⇒ một lần chạy duy nhất có thể lệch tới ~1,3 điểm % — lý do phải báo mean ± std.

**B1:** không có số paper cùng giao thức ⇒ không tính gap. Lỗi B1 có cấu trúc rõ: **bias −9,5% (luôn ước lượng gần hơn thực tế)** — phân tích ở Chương III.

## Trả lời câu hỏi phản biện Chương II

| Câu hỏi | Trả lời |
|---|---|
| Thấp hơn paper bao nhiêu? | B2 **cao hơn** (tốt hơn) paper ~4,4 điểm % AbsRel; B1 không có số paper so được. |
| Nguyên nhân chênh lệch? | (c) lọc Moderate bỏ vật khó, (a) GT Z thay vì laser, (d) dùng lớp GT — có số đi kèm ở 2.3. |
| Chạy mấy lần, seed nào? | DisNet 3 seed (17/29/41): Val 0,0708 ± 0,0127 (GT box), 0,0829 ± 0,0062 (YOLO box). Phương pháp hình học là tất định ⇒ dùng bootstrap 2.000 lần lấy CI 95%. |
| Baseline tune công bằng chưa? | DisNet: early-stopping trên holdout cho từng seed, giữ cấu hình paper. V2 chỉ fit 6 số trên Train, không tune trên Val/Test. |
| Cao hơn paper — rò rỉ? | Đã kiểm tra: chia theo ngày, 8 cặp gần trùng khác tập; tìm và sửa 1 rò rỉ trong Train (holdout); Test mở 2 lần, lý do ghi ở §2.1. |

---

# Chương III — Phương pháp đề xuất (V1 → V2 → V3)

Nguyên tắc: **mỗi phiên bản chỉ đổi 1 thứ**, và chỉ đổi khi failure analysis của bản trước chỉ ra lỗi cụ thể. Chọn phiên bản trên **Val**; Test chỉ dùng để báo cáo (mở 2 lần, lý do ở §2.1, không lần nào dùng để chọn).

## 3.1 V1 — Prior chiều cao học từ Train + lớp từ YOLO

- Thay `H` "sách giáo khoa" bằng **median `dimensions.h` của từng lớp trên Train** (Car 1,51, Van 2,045, Truck 2,85, Tram 3,61, Pedestrian 1,72, Cyclist 1,76 m; đính chính 2026-10-30, số cũ trong bản trước lấy từ lần fit trước khi sửa tập fit).
- Lớp lấy từ **YOLO** thay vì nhãn GT (pipeline thật). Detector (huấn luyện kiểu BDD) không có lớp Van ⇒ Van bị gọi là car/truck.
- **Kết quả Val (YOLO box):** AbsRel 0,1019 so với B1 0,1035 — prior học từ dims.h: +0,0000 [−0,0006; +0,0007]; lớp YOLO: −0,0015 [−0,0036; +0,0005] ⇒ cả 2 CI chứa 0, **không có tín hiệu cải thiện**. Nói thẳng: V1 thất bại, và lý do được phân tích dưới đây.

## 3.2 Failure analysis của V1 (Val, YOLO box, n = 3.002)

**Không chọn tay ví dụ:** mọi vật có |sai số tương đối| > 20% được xếp vào **1 nhóm duy nhất** theo thứ tự ưu tiên (sai lớp > sát mép ảnh > bị che > xa > khác). Ảnh ví dụ mỗi nhóm lấy **ngẫu nhiên seed 17**.

| Nhóm lỗi (\|err\| > 20%) | V1: 323 vật (10,8%) | V2: 257 vật (8,6%) |
|---|---|---|
| Sai lớp (YOLO ≠ GT, chủ yếu Van) | 86 (27%) | 67 (26%) |
| Sát mép ảnh (≤ 3 px) | 23 (7%) | 22 (9%) |
| Bị che (occluded = 1) | 102 (32%) | 141 (55%) |
| Xa (> 40 m) | 22 (7%) | **0** |
| Khác | 90 (28%) | **27 (11%)** |

(`outputs/20261028T060237Z_failure_cases/failure_groups.json`)

**Quan sát quan trọng nhất — lỗi có hướng:** V1 có **bias −7,1%** trên toàn Val (Car ≈ **−10%**), tức là **luôn đoán gần hơn thực tế** — không phải nhiễu ngẫu nhiên. Bias lớn dần theo khoảng cách (−5% ở 0–20 m → −12,5% ở 40–60 m).

![Sai số tương đối có dấu theo khoảng cách: V1 (trái) bị lệch âm có hệ thống, V2 (phải) quanh 0](../outputs/20261028T060237Z_failure_cases/fig_bias_scatter.png){width=100%}

## 3.3 V2 — sửa lỗi của V1: "chiều cao hiệu dụng"

> **Đính chính 2026-10-30.** Bản trước giải thích `H_eff > H` là do "hiệu ứng phối cảnh nhìn từ trên cao", và kết luận đây là lỗi của mô hình. **Giải thích đó sai.** Kiểm định ở Chương V cho thấy nguyên nhân chính là **lệch mốc đo**: nhãn `location.Z` là **tâm** khối xe, còn box nhìn thấy mặt gần nhất. So với mặt gần nhất, `H` đo được gần như bằng chiều cao thật ở mọi lớp. Bảng dưới cũng đã sửa cột "H thật": bản trước dùng số từ lần fit cũ (Truck 3,29 m thay vì 2,85 m). Các số AbsRel của V2 không đổi vì chúng vẫn đo đúng so với tâm xe.

**Lỗi X → giả thuyết → thay đổi Y → kết quả:**

- **Lỗi X:** so với `location.Z`, V1 đoán gần hơn ~10% với Car, có hệ thống.
- **Nguyên nhân (đã đính chính):** công thức `Z = f·H/h` đo tới mặt xe nhìn thấy, còn `location.Z` là tâm xe, xa hơn khoảng nửa chiều dài xe. Median `d` ước lượng được: Car 2,27 m so với nửa chiều dài 1,95 m; Van 2,57 so với 2,36 m (Chương V).
- **Thay đổi Y:** không dùng chiều cao thật mà dùng **chiều cao hiệu dụng** đo thẳng từ dữ liệu Train: `H_eff = median( Z_gt · h_box / f )` theo từng lớp. Vẫn là công thức tam giác đồng dạng, chỉ đổi 6 con số. Thực chất, `H_eff` "nới" chiều cao để bù cho mốc tâm xe.

| Lớp | H thật (median dims.h) | **H_eff** (V2, so với tâm) | Tăng | H so với mặt gần | Tăng |
|---|---|---|---|---|---|
| Car | 1,510 | **1,712** | +13,4% | 1,544 | +2,2% |
| Van | 2,045 | **2,313** | +13,1% | 2,053 | +0,4% |
| Truck | 2,850 | **3,385** | +18,8% | 2,881 | +1,1% |
| Tram | 3,610 | **4,196** | +16,2% | 3,629 | +0,5% |
| Pedestrian | 1,720 | **1,762** | +2,5% | 1,717 | −0,1% |
| Cyclist | 1,760 | **1,824** | +3,6% | 1,761 | +0,1% |

(`outputs/20261030T094659Z_audit_accuracy/audit_accuracy.json`, mục `a1`.)

- **Kết quả (Val, YOLO box):** AbsRel 0,1019 → **0,0822**, Δ = **−0,0197 [−0,0225; −0,0169]**; bias −0,071 → +0,007. Nhóm lỗi "xa" giảm 22 → 0, "khác" 90 → 27.

## 3.4 V3 — thử thêm cue mặt đường (ground-plane)

- **Lỗi còn lại của V2:** 55% lỗi lớn là vật **bị che** ⇒ box thiếu phần trên/dưới ⇒ `h` sai.
- **Giả thuyết:** đáy box chạm đường; với camera cao 1,65 m [KITTI setup], `Z_gp = f · 1,65 / (y_đáy − c_y)` là thước đo thứ 2, không phụ thuộc chiều cao vật [Stein 2003].
- **Thay đổi:** `Z = exp(w·ln Z_V2 + (1−w)·ln Z_gp)`, `w` fit trên Train bằng grid search ⇒ **w = 0,90**.
- **Kết quả:** GT box Val giảm nhẹ −0,0023 [−0,0038; −0,0009]; **YOLO box Val không đổi (+0,0004 [−0,0009; +0,0018])**; Test YOLO box **xấu hơn +0,0053 [+0,0039; +0,0067]**. Lý do: cạnh đáy box YOLO dao động mạnh hơn cạnh đáy box GT; camera dao động pitch khi xe phanh/qua gờ. ⇒ **Không giữ V3. Phương pháp cuối = V2.**

## 3.5 Bảng ablation tổng hợp

Mỗi dòng thêm **1 thay đổi**; cột Δ là chênh với dòng ngay trên, CI 95% bootstrap ghép cặp (2.000 lần). (`outputs/20261028T060235Z_ablation_val/ablation.md`, `outputs/20261028T054925Z_ablation_test/ablation.md`)

**Val (dùng để chọn; sau khi sửa lỗi review; n GT = 3.662, n YOLO = 3.002):**

| Phiên bản | Thay đổi | AbsRel GT box | AbsRel YOLO box [CI] | Δ YOLO [CI 95%] | MAE YOLO (m) | δ<10% YOLO | Bias YOLO |
|---|---|---|---|---|---|---|---|
| B1 | H cố định, lớp GT | 0,1025 | 0,1035 | — | 2,477 | 0,596 | −0,068 |
| V1a | + H = median dims.h (Train) | 0,1046 | 0,1035 | +0,0000 [−0,0006; +0,0007] | 2,453 | 0,593 | −0,071 |
| V1 | + lớp từ YOLO | 0,1056 | 0,1019 | −0,0015 [−0,0036; +0,0005] | 2,293 | 0,599 | −0,071 |
| **V2** | **+ chiều cao hiệu dụng** | 0,0774 | **0,0822 [0,0792; 0,0852]** | **−0,0197 [−0,0225; −0,0169]** | 1,902 | **0,731** | +0,007 |
| V3 | + fusion ground-plane | 0,0751 | 0,0826 [0,0794; 0,0859] | +0,0004 [−0,0009; +0,0018] | 1,921 | 0,728 | +0,025 |
| B2 (tham chiếu) | DisNet, trung bình 3 seed | 0,0708 ± 0,0127 | 0,0829 ± 0,0062 | — | 1,765 | 0,677 | +0,011 |
| B2e (tham chiếu) | DisNet, ensemble 3 seed | **0,0672** | **0,0780** | — | **1,710** | 0,717 | +0,011 |

**Test lần 2 (code đã sửa; n GT = 1.481, n YOLO = 1.247) — số dùng trong báo cáo:**

| Phiên bản | AbsRel GT box [CI] | AbsRel YOLO box [CI] | Δ YOLO vs dòng trên [CI] | MAE YOLO (m) | δ<10% YOLO | Bias YOLO |
|---|---|---|---|---|---|---|
| B1 | 0,0875 [0,0839; 0,0913] | 0,0944 [0,0896; 0,0993] | — | 2,053 | 0,640 | −0,033 |
| V1a | 0,0892 | 0,0886 [0,0840; 0,0932] | −0,0058 [−0,0065; −0,0051] | 1,933 | 0,678 | −0,038 |
| V1 | 0,0921 | 0,0904 [0,0852; 0,0957] | +0,0018 [−0,0012; +0,0048] | 1,959 | 0,682 | −0,041 |
| **V2** | 0,0697 [0,0664; 0,0730] | **0,0781 [0,0736; 0,0829]** | **−0,0122 [−0,0161; −0,0084]** | 1,593 | **0,739** | +0,027 |
| V3 | 0,0704 | 0,0835 [0,0791; 0,0882] | +0,0054 [+0,0041; +0,0069] | 1,751 | 0,698 | +0,042 |
| B2 DisNet (3 seed) | 0,0696 ± 0,0124 | 0,0801 ± 0,0061 | — | 1,540 | 0,696 | +0,033 |
| B2e DisNet ensemble | **0,0632** [0,0605; 0,0659] | **0,0737** [0,0700; 0,0776] | — | **1,464** | 0,731 | +0,033 |

So sánh trực tiếp trên Test YOLO box: V2 − DisNet = −0,0020 [−0,0051; +0,0012] (ngang); DisNet − B1 = −0,0143 [−0,0188; −0,0098]. (`outputs/20261028T060818Z_ablation_test`, `…060818Z_distance_test_yolo/distance.json`)

**Test lần 1 (trước khi sửa, giữ để đối chiếu; n YOLO = 1.258):** B1 0,0946 · V1 0,0971 · **V2 0,0790** · V3 0,0843 · DisNet 0,0861. V2 gần như không đổi giữa 2 lần (0,0790 → 0,0781); DisNet đổi nhiều hơn (0,0861 → 0,0801) vì holdout và kích thước lớp được sửa.

**Đọc bảng (trung thực):**

- Đóng góp thật duy nhất là **chiều cao hiệu dụng** (−0,018 đến −0,028 AbsRel, CI không chứa 0 ở cả Val và Test, cả 2 loại box). Prior học từ dims.h (V1a) và lớp từ YOLO (V1) đều có CI chứa 0 hoặc gần 0 trên Val.
- **Với GT box, DisNet tốt hơn V2** (Val 0,0708 / ensemble 0,0672 vs 0,0774). **Với YOLO box trên Val, V2 ngang DisNet 1 model** (0,0822 vs 0,0829 ± 0,0062) **nhưng thua ensemble 3 DisNet** (0,0780) khoảng 0,004. Test lần 2 xác nhận y hệt: V2 0,0781 vs DisNet 0,0801 (chênh CI chứa 0) vs ensemble 0,0737. V2 không cần train mạng, giải thích được bằng 1 công thức + 6 con số, và không dao động theo seed (DisNet std 0,006–0,013). Đánh đổi: ensemble DisNet chính xác hơn ~0,004 AbsRel nhưng cần train 3 mạng và là hộp đen.

## 3.6 Lỗi còn lại và đề xuất tiếp (V4 cho Task 3)

| Lỗi còn lại của V2 (Val, YOLO) | Số | Giả thuyết | Đề xuất |
|---|---|---|---|
| Bị che | 141 (55% lỗi lớn) | box chỉ bao phần nhìn thấy ⇒ `h` nhỏ ⇒ Z quá xa | Khi box bị che, dùng chiều rộng hoặc giữ Z theo track (Kalman) |
| Sai lớp | 67 (26%) | detector không có lớp Van; Van gọi là car ⇒ H quá nhỏ (Van bias −10,5%) | Thêm lớp Van khi fine-tune YOLO trên KITTI, hoặc phân loại phụ |
| Truck | n = 40, AbsRel 0,310, bias −0,31 | truck/bus gộp làm 1 lớp nhưng kích thước rất khác | Tách prior bus/truck |

![Ví dụ lỗi nhóm "bị che" (ngẫu nhiên, seed 17): box GT xanh, YOLO đỏ](../outputs/20261028T060237Z_failure_cases/fig_failures_occluded.png){width=100%}

![Ví dụ lỗi nhóm "sai lớp"](../outputs/20261028T060237Z_failure_cases/fig_failures_class_mismatch.png){width=100%}

## 3.7 Chất lượng detector (Val, IoU ≥ 0,5, conf ≥ 0,25)

| Lớp | GT | Precision | Recall | AP50* |
|---|---|---|---|---|
| Car | 1.540 | 0,554 | **0,938** | 0,904 |
| Pedestrian | 1.574 | 0,683 | 0,792 | 0,750 |
| Truck | 49 | 0,625 | 0,816 | 0,747 |
| Cyclist | 288 | 0,027 | 0,122 | 0,026 |

\*AP all-point, là cận dưới vì cache chỉ giữ box conf ≥ 0,25. Precision Car thấp chủ yếu vì xe xa/nhỏ KITTI không gán nhãn (bị tính FP). Cyclist gần như 0: KITTI gán 1 box bao **người + xe đạp**, detector vẽ box riêng cho người và cho xe ⇒ không khớp IoU — đây là khác biệt định nghĩa nhãn, không hẳn là detector kém.

---

# Chương IV — TTC, cảnh báo, kết quả trực quan, khả thi

## 4.1 Thiết lập TTC (KITTI Tracking, 18 chuỗi, 10 Hz)

- **GT TTC:** với mỗi track, fit đường thẳng `Z(t)` trên 5 frame gần nhất (0,5 s) ⇒ tốc độ tiến lại `v = −độ dốc`; nếu `v > 0,5 m/s` thì `TTC = Z / v`, ngược lại = Safe.
- **Dự đoán:** (a) **dist-diff**: làm y hệt nhưng trên `Ẑ = f·H/h`; (b) **scale-change** [Dagan 2004]: fit `ln h` theo thời gian, `TTC = 1/độ dốc` (có hiệu chỉnh nửa cửa sổ). Cả 2 dùng cùng cửa sổ 5 frame.
- **Mức cảnh báo:** Critical nếu TTC ≤ 1,5 s; Warning nếu ≤ 2,7 s; còn lại Safe.
- 2 chế độ: **GT box + GT track id** (cô lập chất lượng TTC) và **YOLO + ByteTrack** (pipeline thật, match GT bằng IoU ≥ 0,5 để chấm).
- Kiểm thử đơn vị: xe tiến lại 5 m/s từ 30 m ⇒ tại 20 m cả 2 cách cho TTC = 4 s sai < 2%; xe đi xa ⇒ Safe (`tests/test_ttc.py` PASS).

## 4.2 Kết quả TTC

| Chế độ | Frame / track | Frame có GT TTC ≤ 10 s | Phương pháp | MAE (s) | Median (s) | Sai số tương đối | Z MAE (m) |
|---|---|---|---|---|---|---|---|
| GT box | 24.629 / 597 | 13.015 | dist-diff, prior B1 | 0,365 | 0,228 | 0,128 | 2,32 |
| GT box | | | **dist-diff, prior V2** | 0,365 | 0,228 | 0,128 | **1,67** |
| GT box | | | scale-change | 0,366 | 0,233 | 0,129 | — |
| YOLO + ByteTrack | 18.247 / 533 | 9.714 | dist-diff, prior B1 | 1,163 | 0,384 | 0,263 | 2,26 |
| YOLO + ByteTrack | | | **dist-diff, prior V2** | 1,170 | 0,384 | 0,264 | **1,80** |
| YOLO + ByteTrack | | | scale-change | 1,162 | 0,380 | 0,263 | — |

(`outputs/20261028T053702Z_ttc_gt`, `…060247Z_ttc_gt`, `…053710Z_ttc_yolo`, `…060251Z_ttc_yolo`)

**Phát hiện chính, kiểm chứng bằng số:** đổi prior B1 → V2 giảm sai số **khoảng cách** 28% (2,32 → 1,67 m) nhưng **TTC không đổi** (0,365 → 0,365 s), và scale-change (không dùng H) cho cùng kết quả. Lý do toán học: `Ẑ = f·H/h` ⇒ `TTC = Ẑ / (−dẐ/dt) = h / (dh/dt)` — **H triệt tiêu**. Hệ quả thiết kế: **cảnh báo va chạm có thể tin vào TTC ngay cả khi khoảng cách tuyệt đối còn sai ~8%**; khoảng cách chính xác chỉ cần cho hiển thị/ACC.

**YOLO làm TTC xấu đi 3,2 lần MAE** (0,365 → 1,17 s) nhưng median chỉ 0,23 → 0,38 s ⇒ sai số đuôi dài: vài frame box YOLO giật (chiều cao đổi vài px) làm `dh/dt` nhảy. Hướng sửa (Task 3): làm mượt `h` theo track (Kalman / cửa sổ dài hơn khi tốc độ thấp).

![TTC dự đoán vs GT (GT box)](../outputs/20261028T060247Z_ttc_gt/fig1_ttc_scatter.png){width=95%}

## 4.3 Cảnh báo 3 mức

Ma trận nhầm lẫn (hàng = GT, cột = dự đoán; dist-diff prior V2):

| GT \\ Dự đoán | Safe | Warning | Critical | Recall |
|---|---|---|---|---|
| **GT box** Safe | 19.097 | 551 | 0 | 0,972 |
| Warning | 72 | 2.138 | 546 | 0,776 |
| Critical | 83 | 59 | 2.083 | 0,936 |
| **YOLO** Safe | 13.364 | 712 | 127 | 0,941 |
| Warning | 239 | 1.632 | 403 | 0,718 |
| Critical | 20 | 94 | 1.656 | 0,936 |

- **Recall (Warning + Critical gộp) = 0,969 (GT box) / 0,936 (YOLO)** — tức trong các frame thực sự nguy hiểm, 93,6% được cảnh báo ở pipeline thật.
- **Báo nhầm:** YOLO cảnh báo sai 839/14.203 frame Safe (5,9%); chỉ 127 (0,9%) bị báo Critical nhầm.
- Nhầm lẫn chủ yếu giữa Warning ↔ Critical (ranh giới 1,5 s, sai số median 0,38 s) — ít nguy hiểm hơn nhầm Safe ↔ Critical (GT box: 0 frame Safe bị báo Critical; 83 frame Critical bị báo Safe).

![Ma trận nhầm lẫn cảnh báo](../outputs/20261028T060247Z_ttc_gt/fig2_confusion.png){width=95%}

**Hạn chế phải nói thẳng:** chưa lọc làn đường ⇒ xe đỗ bên đường / xe ngược chiều mà xe ta đang tiến lại cũng tính là "đang tiến lại" ⇒ 2.225 frame Critical (327 track) trong KITTI phần lớn **không phải** tình huống va chạm thật. Đây là đánh giá **độ chính xác ước lượng TTC**, chưa phải đánh giá FCW đúng nghĩa. Task 3: thêm lọc hành lang trước xe (|X| < nửa làn).

## 4.4 Kết quả trực quan

- Video demo: `outputs/demo_20261028T053702Z_ttc_gt_0007_dd.mp4` (GT box) và `outputs/demo_20261028T053710Z_ttc_yolo_0007_dd.mp4` (YOLO), chuỗi 0007 (nhiều frame cảnh báo nhất): box màu xanh/cam/đỏ theo mức cảnh báo, nhãn `Z=… m TTC=… s`.

![Ví dụ 1 track: Z(t) và TTC(t), GT vs dự đoán](../outputs/20261028T060247Z_ttc_gt/fig3_example_track.png){width=95%}

## 4.5 Đánh giá khả thi (đo thật)

| Thành phần | Phần cứng | Trung bình | p50 | p95 | Thông lượng |
|---|---|---|---|---|---|
| YOLOv10s, 640, batch 1 (200 ảnh) | RTX 5060 Ti | 9,07 ms | 8,45 ms | 12,80 ms | 110 FPS |
| YOLOv10s, 640, batch 1 (30 ảnh) | i5-14400F CPU | 39,7 ms | 39,6 ms | 42,9 ms | 25 FPS |
| Khoảng cách V2 (≈6,9 box/frame) | CPU, numpy | 0,014 ms | 0,013 ms | 0,022 ms | — |
| TTC (2 phương pháp) | CPU, numpy | 0,254 ms | 0,204 ms | 0,607 ms | — |

- Model: `yolov10s_best.pt` **15,75 MB, 8.074.092 tham số**. Phần khoảng cách V2 = **6 số thực** (không có model).
- ⇒ Toàn pipeline ≈ 9,3 ms/frame trên GPU (~107 FPS), ≈ 40 ms trên CPU (~25 FPS) — **đủ cho camera 10 Hz của KITTI cả khi chỉ có CPU**. Chưa đo trên thiết bị nhúng (Jetson) — để Task 3.
- (`outputs/20261028T054811Z_latency/latency.json`)

## 4.6 Hạn chế và rủi ro

1. **Test nhỏ (358 ảnh, 1 ngày, 0 Truck, 0 vật > 60 m)** do chia theo ngày ⇒ kết luận cho Truck / vật xa chỉ dựa trên Val.
2. **Prior là của KITTI** (camera cao 1,65 m, xe châu Âu). Đổi camera/xe ⇒ phải đo lại 6 số `H_eff` (cần vài trăm vật có GT khoảng cách).
3. **TTC chưa lọc làn đường** ⇒ chưa phải số FCW thật (4.3).
4. **Vật bị che / sai lớp** là 83% lỗi lớn còn lại của V2.
5. **YOLO làm TTC nhiễu** (MAE 0,365 → 1,17 s) — rủi ro báo sai khi box giật.
6. Prior `H_eff` fit trên KITTI Object, TTC chấm trên KITTI Tracking — 2 bộ có thể lấy từ cùng các video gốc; vì chỉ 6 tham số được chuyển sang nên rủi ro rò rỉ thấp, nhưng nêu ra để minh bạch.
7. Số DisNet paper (0,106) là số trích lại, chưa đọc từ bản gốc.
8. **Phát hiện khi review code (sau lần mở Test thứ 1) — ĐÃ SỬA, chạy lại Val và mở Test lần 2 (§2.1):**
   (a) script khoảng cách ghép GT↔YOLO theo IoU lớn nhất cho từng GT, chưa ép 1-1 (script detector và TTC đã 1-1) ⇒ có thể vài box YOLO được dùng 2 lần, ảnh hưởng nhỏ tới n và AbsRel chế độ YOLO;
   (b) prior V1/V1a (median dims.h) và kích thước trung bình lớp của DisNet fit trên toàn bộ Train chưa lọc (gồm cả holdout), trong khi V2/V3 fit trên Train đã lọc trừ holdout — không rò rỉ sang Val/Test nhưng hai bước ablation dùng tập fit khác nhau;
   (c) holdout của DisNet là 15% frame ngẫu nhiên của ngày Train ⇒ gần trùng frame train ⇒ early-stopping lạc quan, có thể làm DisNet hơi thiệt.
   Đã sửa: ghép 1-1 (`src/dtt/matching.py`, có unit test), mọi prior fit trên cùng tập Train đã lọc trừ holdout, holdout chọn theo cụm ảnh gần trùng (cặp vắt train↔holdout 3.425 → 0). Ảnh hưởng lớn nhất: DisNet Val GT box 0,0620 → 0,0708 (số cũ lạc quan); V2 gần như không đổi (Val 0,0835 → 0,0822; Test 0,0790 → 0,0781, YOLO box).
9. **Test đã mở 2 lần** khi viết chương này, sau đó mở lần 3 ở Chương VII (§2.1). Không có quyết định chọn phương pháp nào dựa trên Test, nhưng từ nay mọi thay đổi phương pháp (Task 3) cần một tập test mới.

## 4.7 Kế hoạch Task 3

| Việc | Sửa lỗi nào | Cách đo |
|---|---|---|
| Lọc hành lang trước xe (|X| < 1,8 m) | 4.3: cảnh báo xe bên đường | precision cảnh báo, số báo nhầm / phút |
| Làm mượt `h` theo track (Kalman 1D) | 4.2: YOLO TTC MAE 1,17 s | TTC MAE YOLO, mục tiêu < 0,6 s |
| Fine-tune YOLO có lớp Van, box Cyclist kiểu KITTI | 3.6: 33% lỗi do sai lớp | AbsRel Van, recall Cyclist |
| Xử lý vật bị che (giữ Z theo track) | 3.6: 50% lỗi lớn | AbsRel nhóm occluded |
| Đo latency trên thiết bị nhúng | 4.5 | ms/frame |

---

# Chương V — Kiểm định V2 và cải tiến theo Tomas 2023 (2026-10-30)

**Câu hỏi:** (1) V2 có vấn đề về độ lặp lại và độ chính xác không? (2) Phương pháp của paper Tomas et al. 2023 có cải thiện được V2 không?

**Trả lời ngắn:**

| Câu hỏi | Kết luận | Mức bằng chứng |
|---|---|---|
| V2 có lặp lại được không? | Code: có, chênh 0,0. Hệ số H: tốt với Car, Cyclist; Pedestrian lệch 5,2%; Van, Truck lệch lớn giữa các ngày (ít mẫu). Cùng 1 xe qua nhiều frame: dao động σ ≈ 5% với box YOLO | Moderate |
| V2 có chính xác không? | Đúng với mốc tâm xe, **sai với mốc va chạm**: báo xa hơn, bias log +0,111 trên Tracking (box YOLO) | Moderate |
| Giải thích cũ của V2 có đúng không? | **Không**, lỗi là lệch mốc đo, không phải phối cảnh | Moderate |
| SVR theo paper có tốt hơn không? | **Không**: 4/6 cổng FAIL | Moderate |
| Nên dùng gì? | **V2-M**: `Z = f·H/h`, H fit theo mặt gần nhất; pipeline dùng prior cũ cho vị trí ngang để giữ FCW (§5.10) | Moderate |

**Phạm vi:** Test (ngày D3) **không được đọc nhãn hay ảnh** trong toàn bộ chương này. Mỗi script loại 2.749 nhãn của 358 frame D3 ngay sau khi nạp và có assert. Kết luận chỉ áp dụng cho camera kiểu KITTI.

## 5.1 Đánh giá paper (source gate)

Tomas et al., CIIS 2023, ACM, doi:10.1145/3638209.3638216. Venue chưa xác minh được rank (`unverified`).

| Tiêu chí | Quan sát trong paper | Đánh giá |
|---|---|---|
| Metric | "Accuracy 97,3%" theo `(TH/A)·100`, không định nghĩa cách gộp | Không so được; sai +20% và −20% có thể bù nhau |
| Dữ liệu | 450 train, 150 test, tự thu, chia 3:1 | Không nêu chống rò rỉ |
| Baseline | So với số 80,4% của một nghiên cứu khác, dữ liệu khác | Không so sánh trực tiếp |
| Lặp lại | Không có seed, không có CI | Không đánh giá được |
| Mô tả phương pháp | Phần phương pháp nói hiệu chỉnh F từ chiều rộng và 1 vật mẫu; phần kết quả nói SVR trên chiều cao, chiều rộng, tỉ lệ, vị trí | Thiếu nhất quán, phải diễn giải |

⇒ Mức bằng chứng **Weak**. Chỉ dùng paper làm nguồn ý tưởng, **không** dùng 97,3% làm mục tiêu.

**Hai ý tưởng được kiểm:** hiệu chỉnh từ 1 vật mẫu (R2, §5.3) và SVR trên feature của box (§5.5).

**Liên hệ với V2:** V2 **không hiệu chỉnh camera**. Tiêu cự `f` lấy từ calib KITTI. Paper hiệu chỉnh tích `F·H` từ 1 vật mẫu, V2 ước lượng cùng đại lượng đó từ trung vị của hàng nghìn vật.

## 5.2 Accuracy: V2 đang đo tới đâu?

Nhãn KITTI `location.Z` là **tâm** khối xe, trong khi camera nhìn thấy và va chạm xảy ra ở **mặt gần nhất**:

`Z_near = Z − (l/2·|sin ry| + w/2·|cos ry|)`

Công thức đã kiểm bằng cách so với 4 góc của khối 3D trên 200 nhãn thật (`tests/test_reference.py`).

**Bằng chứng 1, chiều cao đo ngược theo 2 mốc** (`outputs/20261030T094659Z_audit_accuracy`):

| Lớp | n | H thật | H so với tâm | H so với mặt gần | `d` theo mốc tâm (m) | l/2 (m) |
|---|---:|---:|---:|---:|---:|---:|
| Car | 11.730 | 1,510 | 1,712 | **1,544** | 2,27 | 1,95 |
| Van | 884 | 2,045 | 2,313 | **2,053** | 2,57 | 2,36 |
| Truck | 517 | 2,850 | 3,385 | **2,881** | 6,92 | 5,41 |
| Tram | 238 | 3,610 | 4,196 | **3,629** | 6,69 | 7,61 |
| Pedestrian | 986 | 1,720 | 1,762 | **1,717** | 0,40 | 0,37 |
| Cyclist | 662 | 1,760 | 1,824 | **1,761** | 0,85 | 0,90 |

`d` là phần bù khi viết `Z = f·H/h + d`, và nó xấp xỉ nửa chiều dài xe.

**Bằng chứng 2, trung vị `Z·h/(f·H)` của Car theo khoảng cách:**

| Khoảng cách (m) | 0–10 | 10–20 | 20–30 | 30–40 | 40–60 |
|---|---:|---:|---:|---:|---:|
| So với tâm | 1,297 | 1,171 | 1,101 | 1,075 | 1,058 |
| So với mặt gần | **1,012** | **1,017** | **1,014** | **1,013** | **1,011** |

Nếu nguyên nhân chính là phối cảnh thì tỉ số so với mặt gần vẫn phải lệch rõ; số đo cho thấy nó gần như phẳng. Phần lệch ~1–2% còn lại chưa được giải thích riêng.

![Tỉ số theo khoảng cách cho 2 mốc](../outputs/20261030T094659Z_audit_accuracy/fig_a1_ratio_vs_distance.png){width=95%}

**Hậu quả:** khi chấm theo mặt gần trên Val (n = 3.002, box YOLO):

| Phương pháp | AbsRel [CI 95%] | Bias |
|---|---|---|
| V2-asis (H_eff đang chạy trong pipeline) | 0,1210 [0,1169; 0,1249] | +0,089 |
| **V2-M** (H fit theo mặt gần) | **0,0831** [0,0800; 0,0866] | +0,013 |

Theo lớp, bias tương đối của V2-asis (GT box / YOLO box): Car +0,114 / +0,136; Van −0,009 / +0,062; Truck −0,163 / −0,149; Pedestrian −0,012 / +0,039; Cyclist +0,034 / +0,177. Với Car, V2-asis báo **xa hơn** thực tế, tức phía **không an toàn** cho FCW.

**Ngân sách sai số** (Val, mốc mặt gần; `outputs/20261030T094659Z_audit_accuracy`, mục `a2`):

| Bước | AbsRel [CI 95%] | Đóng góp |
|---|---|---|
| 1. Box GT + chiều cao thật của chính xe đó (oracle) | **0,0139** [0,0127; 0,0153] | Sàn sai số |
| 2. + chiều cao trung vị theo lớp GT | 0,0666 [0,0648; 0,0685] | **+0,0527** |
| 3. + lớp từ detector | 0,0683 [0,0662; 0,0705] | +0,0017 |
| 4. + box YOLO (trên 3.002 vật ghép được) | 0,0831 [0,0800; 0,0866] | +0,0142 (ghép cặp) |

![Ngân sách sai số](../outputs/20261030T104634Z_v4_figures/fig_error_budget.png){width=80%}

⇒ **Nguồn sai lớn nhất là chiều cao khác nhau giữa các xe trong cùng lớp**, không phải sai lớp. Nếu biết đúng chiều cao từng xe, công thức tam giác đồng dạng chỉ sai ~1,4%.

**Sai lệch chọn mẫu:** AbsRel chỉ tính trên vật YOLO bắt được. Recall trên Val là 0,82 (Car 0,94, Cyclist 0,33), nên 18% vật không có trong các số trên.

## 5.3 Repeatability: đo lại có ra cùng kết quả không?

**R1, chạy lại code** (`outputs/20261030T094814Z_audit_repeatability`, `20261030T094846Z_ablation_val`): fit V2 2 lần cho byte giống hệt nhau. Các phương pháp hình học và cả DisNet đều chênh **0,0** so với kết quả cũ.

**R2, cần bao nhiêu vật để hiệu chỉnh?** N = 1 chính là cách hiệu chỉnh của paper. Lặp 500 lần, chấm trên Val:

| Mốc | AbsRel, N = 1 [2,5%; 97,5%] | AbsRel, toàn bộ | N nhỏ nhất đạt CV < 2%: Car / Van / Truck / Ped / Cyc / Tram |
|---|---|---|---|
| Mặt gần | 0,110 [0,083; 0,194] | **0,0831** | 30 / 300 / 300 / 30 / 30 / 30 |
| Tâm | 0,115 [0,081; 0,208] | 0,0822 | 100 / 300 / không đạt / 30 / 30 / 100 |

⇒ Hiệu chỉnh từ 1 vật có thể làm AbsRel xấu tới 0,194. **Lấy trung vị trên vài chục tới vài trăm vật là đủ**, và mốc mặt gần cần ít vật hơn hoặc bằng mốc tâm ở mọi lớp.

![AbsRel theo N](../outputs/20261030T094814Z_audit_repeatability/fig_r2_absrel_vs_N.png){width=75%}

**R3, đổi ngày ghi hình** (H theo mặt gần, % lệch so với D1):

| Lớp | D1 (n) | D2 (n) | D4 (n) |
|---|---|---|---|
| Car | 1,541 (13.656) | 1,523, −1,2% (426) | 1,519, −1,4% (1.114) |
| Pedestrian | 1,716 (1.178) | 1,806, +5,2% (1.574) | — |
| Cyclist | 1,761 (741) | 1,743, −1,0% (288) | — |
| Van | 2,072 (1.023) | 1,883, −9,1% (**23**) | 2,534, +22,3% (188) |
| Truck | 2,917 (673) | — | 4,068, +39,5% (**49**) |

⇒ Car ổn định. Van và Truck lệch lớn nhưng có ít mẫu ngoài D1 và hình dạng đa dạng, nên chưa xác định được nguyên nhân. Hạn chế: mỗi ngày gắn với một calib, nên không tách được yếu tố camera và cảnh.

![H theo ngày](../outputs/20261030T094814Z_audit_repeatability/fig_r3_H_per_day.png){width=85%}

**R4, cùng 1 xe qua nhiều frame** (KITTI Tracking, `e = log(Ẑ/Z)` theo track, mốc mặt gần):

| Phương pháp | Box | Track | Bias | σ giữa các xe | σ trong 1 xe | ICC | RC |
|---|---|---:|---:|---:|---:|---:|---:|
| V2-asis | GT | 561 | +0,069 | 0,093 | 0,038 | 0,86 | 0,104 |
| V2-asis | YOLO | 469 | +0,111 | 0,107 | 0,054 | 0,79 | 0,151 |
| **V2-M** | GT | 561 | −0,007 | 0,086 | 0,038 | 0,84 | 0,104 |
| **V2-M** | YOLO | 469 | +0,029 | 0,106 | 0,052 | 0,81 | **0,144** |

RC = 2,77·σ_trong: 2 lần đo cùng 1 xe có thể lệch tới khoảng 14% với box YOLO.

⇒ **Tách rõ accuracy và repeatability:** đổi V2-asis sang V2-M sửa bias (+0,111 → +0,029) mà gần như không đổi độ lặp lại (đúng kỳ vọng, vì chỉ đổi 1 hệ số nhân). ICC ≈ 0,8 nghĩa là phần lớn phương sai sai số là **lệch ổn định theo từng xe**, nên làm mượt theo thời gian sẽ giảm giật nhưng không sửa được phần này.

Hạn chế: R4 có cả 0018 và 0019, là các chuỗi trùng ảnh với ngày Test (§5.6). Chỉ có phương pháp hình học được chấm trên chúng và không có lựa chọn nào dựa vào đó.

**R5, box lệch vài pixel:** ±1 px làm Z đổi 1,60%, ±2 px đổi 3,21% (V2-M, Val). Theo khoảng cách ở ±1 px: 0,99% (0–20 m), 2,46% (20–40 m), 2,99% (40–60 m), 3,10% (> 60 m).

## 5.4 TTC khi đổi mốc

Tính lại GT TTC cho cả 2 mốc (`outputs/20261030T094659Z_audit_accuracy`, mục `a5`). Sai số có dấu trung bình = dự đoán − GT:

| Box | Dự đoán | So với TTC tới tâm | So với TTC tới mặt gần |
|---|---|---:|---:|
| GT | scale-change | −0,236 s | **+0,061 s** |
| GT | dist-diff, V2-asis | −0,229 s | +0,070 s |
| YOLO | scale-change | +0,081 s | **+0,404 s** |

Lệch thời gian tương ứng với khoảng cách tâm–mặt gần: 0,304 s (GT), 0,329 s (YOLO).

![Sai số có dấu của TTC theo mốc](../outputs/20261030T104634Z_v4_figures/fig_ttc_reference.png){width=70%}

- **Với box GT:** giả thuyết đúng. Scale-change đo tới mặt nhìn thấy, sai lệch −0,236 s so với tâm thu về +0,061 s so với mặt gần. Số TTC 0,365 s ở §4.2 đã chứa lệch hệ thống này do chấm theo tâm.
- **Với box YOLO:** so với mốc va chạm, trung bình dự đoán **muộn hơn +0,40 s**. Sai số này có đuôi dài: trên 3 chuỗi phụ, trung bình là +0,289 s nhưng trung vị chỉ +0,084 s.
- **Luận điểm "H triệt tiêu" (§4.2) vẫn đúng:** trên 3 chuỗi phụ, scale-change có MAE 1,424 s (V2-M) và 1,438 s (V2-asis), khác nhau rất ít vì H chỉ tham gia ở điều kiện lọc tốc độ. Nhưng cách viết ở §4.2 và tóm tắt là chưa đủ: H không ảnh hưởng TTC, **nhưng chọn mốc GT thì có**.

## 5.5 Mô hình theo paper: chọn trên Val

**Tất cả các dòng** dùng cùng 3.002 vật. Hyperparameter chọn trên holdout. Fit trên Train-trừ-holdout (`outputs/20261030T100556Z_select_on_val`).

| Tên | Thay đổi | AbsRel YOLO [CI 95%] | Δ so với V2-M [CI] | AbsRel GT box |
|---|---|---|---|---|
| V2-asis | Đang chạy, mốc tâm | 0,1210 [0,1169; 0,1249] | +0,0378 | 0,0918 |
| **V2-M** | H fit theo mặt gần | **0,0831** [0,0800; 0,0866] | — | 0,0669 |
| G | `f·H/h + d` | 0,0842 [0,0810; 0,0877] | +0,0010 | 0,0674 |
| P0 | Đúng cấu hình paper: SVR, target Z, có vị trí | 0,0888 [0,0845; 0,0934] | +0,0056 | **0,0557** |
| P1 | P0 bỏ vị trí | 0,0818 [0,0788; 0,0853] | −0,0013 [−0,0024; −0,0002] | 0,0610 |
| **S1 (CAND)** | SVR học `log(Z/Z_G)`, 3 feature chuẩn hoá theo tiêu cự | 0,0821 [0,0790; 0,0854] | −0,0010 [−0,0020; −0,0001] | 0,0609 |
| S2 | S1 + lớp detector | 0,0836 [0,0803; 0,0871] | +0,0005 | 0,0597 |
| S3 | S2 + vị trí | 0,1453 [0,1387; 0,1522] | +0,0622 | 0,1100 |
| S1 fit box YOLO | Fit trên box YOLO | 0,0888 [0,0857; 0,0920] | +0,0057 | — |
| C | V2-M + siết box bằng contour của paper | 0,1239 [0,1177; 0,1303] | +0,0408 | — |
| B2 / B2e | DisNet 3 seed / ensemble, fit theo mặt gần | 0,0889 / 0,0861 | +0,0058 / +0,0030 | 0,0805 / 0,0789 |

![Ablation trên Val](../outputs/20261030T104634Z_v4_figures/fig_val_ablation.png){width=90%}

**Đọc bảng:**

- **CAND = S1** theo quy tắc chọn đã viết sẵn: P1 thấp nhất (0,08185), S1 (0,08211) nằm trong biên 0,0005 và ít feature hơn. Cả hai chỉ hơn V2-M ~0,001, thấp xa ngưỡng G2 là 0,005.
- **Feature vị trí kém bền:** S3 đạt 0,0450 trên holdout (cùng ngày với fit) nhưng 0,1453 trên Val (ngày khác). P0 có AbsRel GT box tốt nhất (0,0557) nhưng tụt còn 0,0888 với box YOLO.
- **Contour của paper làm xấu:** đổi 98,8% số box, thu chiều cao trung bình 4,3%, làm hỏng hiệu chỉnh.
- **Giả thuyết cơ chế bị bác:** kỳ vọng `w/h` giúp nhóm bị che và sai lớp, nhưng số đo ngược lại: bị che 0,110 (S1) so với 0,108 (V2-M); Van 0,197 so với 0,167; sai lớp 0,158 so với 0,136.
- **DisNet không còn đứng đầu** khi chấm theo mặt gần: ensemble 0,0861 so với V2-M 0,0831. Theo mốc tâm, ensemble vẫn tốt nhất (0,0780 so với V2 0,0822).

**Hạn chế về lưới hyperparameter:** với mốc mặt gần, mọi model đều chọn C = 100 (biên lưới), S1–S3 chọn ε = 0,01 (biên lưới), nên lưới có thể hẹp. Lưới không được nới vì plan đã chốt. S1 có 13.057 support vector, cho thấy model giữ lại phần lớn dữ liệu fit.

**Lặp lại của CAND:** ±1 px đổi Z 1,62% (V2-M 1,60%). Fit lại 5 lần trên 80% cụm: AbsRel 0,0822 ± 0,0003.

## 5.6 So sánh cuối: thay đổi kế hoạch trước khi chấm

**Plan ban đầu:** chấm chính trên các chuỗi KITTI Tracking độc lập với Object Train/Val.

**Phát hiện khi chạy `13_independence_tracking.py`:** chỉ 0018 và 0019 không trùng ảnh với Train/Val. Nhưng chúng dùng cùng calib với ngày Test D3, và **66% / 60% số frame gần trùng ảnh Test** (kiểm bằng hash đã lưu, không đọc ảnh hay nhãn Test). Chấm phương pháp học trên chúng tương đương mở Test lần 3, trái quyết định đã chốt.

**Amendment, ghi trong `protocols/protocol_v4.json` trước khi chấm phương pháp học** (commit `61a6402`):

| Cổng | Nguồn |
|---|---|
| G1, G2, G3 | **LODO** (chứng cứ chính): fit trên 2 ngày, chấm ngày còn lại, D1/D2/D4. G1, G2 dùng gộp 3 fold, bootstrap theo cụm ảnh gần trùng, n = 10.000 |
| G4, G5 | Chuỗi Tracking 0016, 0017, 0020 (7.311 vật đủ điều kiện, 5.185 vật sau ghép box YOLO): không trùng Train (0,000), không trùng D3 (0,000) |
| G6 | Đo latency trực tiếp |

0018 và 0019 **không được chấm** với phương pháp học; code có assert.

**Hạn chế:** cả 3 chuỗi phụ trùng ảnh với Val 73–91%, và Val từng dùng để chọn CAND. Fold D2, D4 của LODO cũng vậy. Do đó đây là bằng chứng về độ bền, **không phải một tập test sạch**. KITTI hiện không còn dữ liệu sạch hoàn toàn cho module này.

Kiểm tra dHash có năng lực phát hiện: ảnh làm mờ vẫn nằm trong ngưỡng 100%, cặp ngẫu nhiên chỉ 0,1%.

## 5.7 Kết quả theo cổng đã khoá

**LODO** (mốc mặt gần, box YOLO; `outputs/20261030T104002Z_lodo`):

| Fold | Fit trên | n | V2-asis* | **V2-M** | G | CAND | Δ CAND − V2-M [CI] |
|---|---|---:|---:|---:|---:|---:|---|
| D1 | D2 + D4 (1.053 frame) | 15.970 | 0,1478 | **0,0993** | 0,1012 | 0,1025 | +0,0033 [+0,0026; +0,0039] |
| D2 | D1 + D4 (6.039 frame) | 1.761 | 0,0987 | **0,0788** | 0,0792 | 0,0797 | +0,0009 [−0,0001; +0,0019] |
| D4 | D1 + D2 (6.500 frame) | 1.241 | 0,1525 | 0,0892 | 0,0904 | **0,0849** | −0,0043 [−0,0060; −0,0026] |
| **Gộp** | — | 18.972 | — | — | — | — | **+0,0026 [+0,0017; +0,0034]** |

\*V2-asis không fit lại; H_eff của nó fit từ D1 nên fold D1 của nó không phải đánh giá ngoài mẫu. Fold D1 bỏ 137 vật vì lớp không có trong D2 + D4.

![LODO](../outputs/20261030T104634Z_v4_figures/fig_lodo.png){width=90%}

**Cổng quyết định** (`outputs/20261030T104037Z_confirm`):

| Cổng | Điều kiện | Số đo | Kết quả |
|---|---|---|---|
| G1 Cải thiện | CI của Δ < 0 | [+0,0017; +0,0034] | **FAIL** |
| G2 Đủ lớn | Δ ≤ −0,005 | +0,0026 | **FAIL** |
| G3 Bền | Thắng ≥ 2/3 fold | 1/3 (chỉ D4) | **FAIL** |
| G4 Lặp lại | RC CAND ≤ 1,1 × RC V2-M | 0,1479 so với 1,1 × 0,1383 | PASS |
| G5 TTC | MAE dist-diff ≤ V2-M + 0,05 s, trên 2.277 frame chung | 1,493 so với 1,382 + 0,05 | **FAIL** |
| G6 Chi phí | p95 ≤ 1 ms/vật | 0,96 ms, 13.057 SV, 419 KB | PASS |

**Quyết định theo quy tắc: V2-M.** G cũng không thay được V2-M: G − V2-M gộp LODO = +0,0017 [+0,0015; +0,0020].

**Số phụ trên 3 chuỗi Tracking** (chỉ mô tả, bootstrap theo track, n = 5.185, 115 track):

| Phương pháp | Mặt gần: AbsRel [CI] | Bias | MAE (m) | Tâm: AbsRel [CI] |
|---|---|---|---|---|
| B1 | 0,0856 [0,0719; 0,1011] | +0,024 | 1,63 | 0,0979 [0,0808; 0,1149] |
| V2-asis | 0,1445 [0,1148; 0,1790] | +0,122 | 2,73 | 0,0866 [0,0657; 0,1123] |
| **V2-M** | 0,0886 [0,0718; 0,1092] | +0,035 | 1,66 | 0,0866 [0,0657; 0,1123] |
| G | 0,0897 [0,0741; 0,1086] | +0,034 | 1,66 | 0,0851 [0,0700; 0,1030] |
| CAND | 0,0899 [0,0715; 0,1119] | +0,038 | 1,69 | 0,0855 [0,0681; 0,1066] |

Δ V2-M − V2-asis (mặt gần) = **−0,0559 [−0,0742; −0,0387]**. Lưu ý B1 ngang V2-M (0,0856 so với 0,0886) vì chiều cao "sách giáo khoa" gần chiều cao thật; đây là thêm một dấu hiệu rằng lỗi cũ do mốc đo.

**Theo mốc tâm:** CAND tốt hơn V2 trên LODO (thắng 2/3 fold với box YOLO, 3/3 với box GT), G cũng tốt hơn nhờ mô tả đúng phần bù `d`. Mốc tâm không phải kết luận chính, và các so sánh này chỉ mang tính mô tả.

**Vì sao SVR không thắng (Speculation, chưa kiểm):** nguồn sai chính là chiều cao từng xe (§5.2), trong khi hình dạng box 2D có thể ít mang thông tin về chiều cao thật, nhất là khi box YOLO nhiễu, và `w/h` cũng đổi theo hướng xe. Hướng đáng thử: phân loại kiểu xe chi tiết hơn để chọn H.

## 5.8 Đổi camera (CARLA, chỉ mô tả)

Fit trên KITTI, chấm theo từng camera, GT `gt_nearest_m` (`outputs/20261030T104117Z_carla_exploratory`). Dữ liệu này đã dùng nhiều lần trong dự án cũ và là ảnh giả lập, nên **không phải bằng chứng xác nhận**.

![CARLA theo camera](../outputs/20261030T104634Z_v4_figures/fig_carla_cameras.png){width=95%}

- Không phương pháp nào thắng ở mọi camera.
- Tập `carla_rows_test`, box GT: V2-M thắng cả 4 camera (0,0614–0,0813), tốt hơn CAND (0,0895–0,1010).
- Tập `carla_rows_dev`, box YOLO: CAND thắng cả 4 camera (0,0864–0,0937 so với V2-M 0,1025–0,1129). Hai mẫu ngược chiều này nghĩa là chưa kết luận được SVR kém hay tốt khi đổi camera.
- Camera góc rộng `wide_b`, box YOLO: mọi phương pháp đều kém (V2-asis 0,1821, V2-M 0,1842, G 0,2076, CAND 0,2164).

**Không kết luận gì cho A73**: khoảng cách tuyệt đối trên A73 vẫn chưa được kiểm trên dữ liệu thật có GT.

## 5.9 Áp vào pipeline: đánh đổi cần bạn quyết định

Nhánh `exp/range-v4` trong `ADAS_Pipeline_v1` (commit `00f1f83`) chỉ đổi `range.priors_json`. **Chưa merge, chưa push; `master` vẫn ở `7ea810c`.** Detector D1 dùng lại cache track của E1; chấm lại với prior cũ khớp đúng E1 (TTC MAE 1,0746). Test của pipeline: `13 passed`. Kết quả ở `ADAS_Pipeline_v1/outputs/20261030T104806Z_e1near`.

**Khoảng cách và TTC** (D1, 16 chuỗi, bỏ 0018 và 0019; 14.313 dòng ghép được):

| Chỉ số | Prior cũ (H_eff) | Prior mới (V2-M) |
|---|---:|---:|
| AbsRel so với mặt gần | 0,153 | **0,089** |
| AbsRel so với tâm | **0,085** | 0,091 |
| Bias so với mặt gần | +0,133 (+2,51 m) | **+0,033 (+0,22 m)** |
| MAE so với mặt gần | 3,08 m | **1,81 m** |
| TTC MAE so với mặt gần | 0,932 s | 0,920 s |
| TTC trung vị sai số tuyệt đối | 0,265 s | 0,264 s |
| TTC sai số có dấu trung bình | +0,350 s | +0,337 s |

**FCW** (hành lang cố định mặc định, so với GT TTC tới mặt gần):

| Tập | Chỉ số | Prior cũ | Prior mới |
|---|---|---:|---:|
| 16 chuỗi | Precision / Recall | **0,706** / 0,713 | 0,659 / **0,750** |
| 16 chuỗi | Cảnh báo sai / phút | **3,73** | 4,89 |
| 18 chuỗi | Precision / Recall | **0,676** / 0,713 | 0,624 / **0,754** |
| 18 chuỗi | Cảnh báo sai / phút | **5,22** | 6,96 |

⇒ **Khoảng cách tốt hơn rõ, TTC gần như không đổi, nhưng FCW đổi theo hướng tăng recall và tăng cảnh báo sai.** TTC không đổi nên phần lớn khác biệt FCW được giả định đến từ `lateral_m = (u−cx)·Z/fx`: Z nhỏ hơn làm vị trí ngang thu lại, nên nhiều xe hơn lọt vào hành lang. Giả định này được kiểm ở §5.10.

## 5.10 Chỉnh hành lang với prior mới (E1c)

**Quyết định theo cổng khoá trước: L1, tức Z theo mặt gần cho khoảng cách và THW, còn vị trí ngang vẫn tính từ prior cũ theo tâm.** FCW trên hành lang cố định trở về đúng số của prior cũ, nên đánh đổi ở §5.9 biến mất. Protocol `protocols/protocol_e1c_corridor.json` commit `fbf1c46` trước khi chấm; kết quả ở `ADAS_Pipeline_v1/outputs/20261030T130504Z_e1c_corridor`.

D1, 16 chuỗi, bỏ 0018 và 0019, so với GT TTC tới mặt gần:

| Ứng viên | Vị trí ngang lấy Z từ | Bề rộng nửa (m) | Precision | Recall | Cảnh báo sai/phút | MAE ngang (m) |
|---|---|---:|---:|---:|---:|---:|
| L0 | Z mặt gần | 1,75 | 0,659 | 0,750 | 4,89 | **0,220** |
| **L1 (chọn)** | Prior cũ theo tâm | 1,75 | 0,706 | 0,713 | 3,73 | 0,232 |
| L2 | Z mặt gần + d theo lớp | 1,75 | 0,718 | 0,685 | 3,38 | 0,260 |
| W | Z mặt gần, chọn bề rộng leave-one-sequence-out | 1,25–1,55 | 0,722 | 0,602 | 2,91 | không đo |

- **Vì sao L1:** L2 không đạt 2/3 điều kiện (recall 0,685 thấp hơn L1 − 0,02; MAE ngang cao hơn L1). W giảm cảnh báo sai nhưng mất recall 0,111, nên không đạt.
- **Kiểm tra:** L1 khớp đúng prior cũ (TP 77, cảnh báo sai 32). Qua `RangeTTC` + `EgoCorridor` thật: 0/14.313 dòng lệch `in_path`.
- **Chưa phân giải được:** chỉ có 108 object-frame GT cảnh báo. L1 − L0 (hậu kiểm, ngoài protocol): recall [−0,054; 0,000], cảnh báo sai/phút [−3,02; 0,00], precision [−0,001; +0,088]. Không kết luận L1 tốt hơn L0 về thống kê.
- **Giả thuyết ban đầu chỉ đúng một phần:** Z gần làm nhiều xe lọt hành lang hơn (alert 109 → 123), nhưng X̂ của L0 không kém chính xác hơn; MAE ngang của L0 còn thấp nhất. Vì vậy L1 giữ FCW cũ, không phải làm X̂ chính xác hơn.
- **Hạn chế:** không có tập sạch riêng, mức bằng chứng Weak cho riêng so sánh này. Hành lang theo làn không phụ thuộc Z. Lead-only, cut-in, THW xem §5.11; app xem cuối §5.11.

**Logic khác đang dùng Z tuyệt đối:** chọn xe dẫn đầu, luật cut-in, THW (`z_m/v`, sẽ ngắn hơn) và overlay.

**Chưa chạy:** lane gate (cờ làn trong cache đã cũ với Z mới), chính sách lead-only và cut-in, THW, app Android (E2).

**Đề xuất:** dùng V2-M cho khoảng cách. **Chưa nên merge** vào pipeline trước khi chỉnh lại hành lang và chạy lại các phần trên.

## 5.11 Lead-only, cut-in và THW sau khi đổi prior (E1d)

**Lead-only và THW qua; cut-in không qua cổng số alert (117 → 124, ngưỡng tối đa 5%).** Cut-in mặc định đang tắt và không được chỉnh trên kết quả này. Protocol `ADAS_Pipeline_v1/protocols/protocol_e1d_policies.json` commit `f4977dc` trước khi chạy; kết quả ở `ADAS_Pipeline_v1/outputs/20261030T131526Z_e1b` và `20261030T131528Z_e1d`.

D1, 16 chuỗi, bỏ 0018 và 0019, định nghĩa giữ nguyên theo `protocol_e1b.json`:

| Chỉ số | Prior cũ | Prior mới + L1 |
|---|---:|---:|
| P0 precision / recall | 0,311 / 0,868 | 0,311 / 0,868 |
| P1 lead-only precision / recall | 0,504 / 0,868 | 0,492 / 0,868 |
| P1 cảnh báo sai/phút | 6,75 | 7,10 |
| Cut-in recall sự kiện | 0,677 (44/65) | 0,692 (45/65) |
| Cut-in số alert / precision | 117 / 0,350 | 124 / 0,339 |
| Cut-in lead time trung vị | 0,65 s | 0,60 s |

- **Kiểm tra:** P0 khớp đúng số cũ; `in_path` lệch 0 dòng so với E1.
- **P1 so với P0 (hậu kiểm 16 chuỗi):** precision P1 − P0 vẫn có CI dương, [+0,054; +0,294]; kết luận theo quy tắc E1b là P1 tốt hơn P0 trên tập này. Trên cả 18 chuỗi của E1b kết luận vẫn là "not shown". Đây là exploratory.
- **Cut-in:** 7 alert tăng thêm đều là Car (60 → 67, thêm 1 alert đúng). Điều kiện `Z_hat ≤ 40 m` vốn đặt theo Z cũ, nên Z gần hơn cho thêm xe xa lọt vào. Cổng fail nên giữ nguyên kết quả này, không đổi `max_z_m` sau khi đã thấy số.

**THW.** Bản KITTI ở đây không có `oxts` nên không có tốc độ xe; không chấm được THW tuyệt đối hay ngưỡng 2,5 s và 0,6 s. Với cùng v, sai số tương đối của THW bằng sai số tương đối của Z xe dẫn đầu:

| KITTI, 2.483 frame có xe dẫn đầu ghép được GT | Prior cũ | Prior mới |
|---|---:|---:|
| Sai số tuyệt đối tương đối | 0,1011 | **0,0550** |
| Bias | +0,0897 | −0,0077 |

Chênh mới − cũ = **−0,0461 [−0,0658; −0,0319]**, đạt cổng. Xe dẫn đầu giữ nguyên ở 99,9% frame. Con số giả định v đúng và chỉ tính detection ghép được GT.

**Phát lại A73** (752 frame có GPS, không có GT, chỉ mô tả; prior KITTI chưa hiệu chỉnh cho A73):

| | Prior cũ | Prior mới |
|---|---:|---:|
| THW trung vị | 3,79 s | 3,35 s |
| Frame THW < 2,5 s | 141 | 213 |
| Frame THW < 0,6 s | 1 | 3 |

Số này cho thấy THW trên điện thoại sẽ báo sớm hơn nếu đổi prior, chưa cho biết mức nào đúng.

**App Android.** `pipe_config.json` có thêm bảng `h_lateral`; app tính vị trí ngang từ bảng này, config không có khoá thì dùng `h_eff` như cũ. APK build thành công. **Chưa chạy trên A73** vì lúc làm không có điện thoại kết nối, nên code Kotlin mới chỉ được biên dịch. `scripts/23_check_l1_frames.py` kiểm log của lần chạy thật; trên log cũ nó báo 0 lỗi với 1.673 vật, và đối chứng âm (đổi sang bảng near) báo 1.665 lỗi.

## 5.12 Trả lời câu hỏi phản biện

| Câu hỏi của hội đồng | Trả lời |
|---|---|
| V2 sửa lỗi nào? | Lỗi lệch mốc giữa công thức và nhãn tâm xe. Bản trước giải thích sai là phối cảnh, nay đã đính chính (§3.3, §5.2) |
| Có ý nghĩa thống kê không? | V2-M − V2-asis (mặt gần): −0,0559 [−0,0742; −0,0387] trên 3 chuỗi phụ. CAND − V2-M: LODO +0,0026 [+0,0017; +0,0034], tức SVR xấu hơn |
| Failure phân nhóm thế nào? | Ngân sách lỗi: chiều cao theo xe +0,0527, box YOLO +0,0142, lớp +0,0017 (§5.2) |
| Có kết quả âm không? | Có: SVR, contour, feature vị trí, G đều không qua; giữ nguyên trong báo cáo |
| Khả thi không? | V2-M chỉ là 6 số, không thêm chi phí. CAND 0,96 ms/vật p95, 419 KB, 13.057 SV (i5-14400F) |
| Có rò rỉ Test không? | Không đọc nhãn hay ảnh D3. Phát hiện 0018, 0019 trùng ảnh D3 và loại trước khi chấm phương pháp học (§5.6) |

## 5.13 Hạn chế

1. **Không còn tập test sạch.** LODO và 3 chuỗi phụ đều dính ảnh đã dùng để chọn CAND. Mức bằng chứng tối đa là Moderate.
2. **Fold D1 fit trên ít dữ liệu** (1.053 frame) và chiếm phần lớn số gộp (15.970 / 18.972 vật), nên kết quả gộp phản ánh chủ yếu fold này.
3. **Lưới SVR chạm biên** (§5.5); chưa loại trừ được SVR tốt hơn ở lưới rộng hơn.
4. **Một ngày gắn với một calib**, nên R3 không tách được nguyên nhân. Van, Truck có rất ít mẫu ngoài D1.
5. **Z_near phụ thuộc nhãn `l, w, ry`**; sai số nhãn truyền sang, dù AbsRel oracle 0,0139 cho thấy mức này nhỏ.
6. **Vẫn chưa kiểm trên A73.** Đổi sang mốc mặt gần không giải quyết phụ thuộc camera.
7. Số Test 0,0781 (§3.5) đo **theo mốc tâm** và không tính lại theo mặt gần, vì tính lại là mở Test lần 3.
8. **Hành lang giữ FCW cũ, chưa làm FCW tốt hơn** (§5.10). THW tuyệt đối chưa chấm được vì không có tốc độ xe; L1 trên app đã build nhưng chưa chạy trên điện thoại (§5.11).

## 5.14 Tái lập

```bash
cd Distance_TTC_v2
PV=/d/adas_work/.venv_paper/Scripts/python.exe    # sklearn, không ultralytics
PT=/d/adas_work/.venv/Scripts/python.exe          # torch CUDA, không sklearn
$PT scripts/10_audit_repeatability.py
$PT scripts/11_audit_accuracy.py
$PT scripts/12b_disnet_reference.py
$PV scripts/12_select_on_val.py --lock-protocol
$PV scripts/13_independence_tracking.py
$PV scripts/15_lodo.py
$PV scripts/14_confirm.py     # cần protocol đã commit; chạy lại cần --rerun-reason
$PV scripts/16_carla_exploratory.py
$PT scripts/17_v4_figures.py
```

Protocol khoá ở commit `61a6402`, trước khi chấm phương pháp học trên Tracking và LODO. Bảng đầy đủ: `outputs/20261030T104634Z_v4_figures/tables_v4.md`.

---

# Chương VI — Ước lượng tiêu cự từ ảnh (2026-11-03)

**Vì sao cần.** Khoảng cách `Z = f·H/h` dùng tiêu cự `f` của đúng camera đang chạy. Sai số của `f` truyền 1:1 sang `Z`: `f` sai 3% thì `Z` sai 3%. KITTI có `f` từ calib, còn camera khác (điện thoại, dashcam) thường không có, hoặc có nhưng chưa kiểm. Chương này xây một module **tính `f` chỉ từ ảnh**, kiểm trên KITTI so với `P2[0,0]`.

**Luật chống "chiêu trò"** (khoá trong `protocols/protocol_v5_focal.json`):
- module `dtt.focal` không đọc file và không đọc calib (có test kiểm);
- không hằng số hiệu chỉnh, không thành phần học từ dữ liệu;
- khoảng tìm `f` là khoảng chung cho mọi camera có góc nhìn ngang 20–120°;
- calib chỉ được đọc ở script chấm.

## 6.1 Mô hình và các định lý

Pinhole, skew = 0, pixel vuông: `K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]`. KITTI thoả các giả định này: ảnh đã rectify, `P2[0,1] = 0` và `P2[0,0] = P2[1,1]` ở cả 4 ngày [Geiger 2013].

**Định lý 1 (điểm tụ và IAC) [Caprile & Torre 1990; Cipolla et al. 1999; Hartley & Zisserman §8.6–8.8].**
- Hướng 3D `d` có điểm tụ `v ~ K R d`. Đặt `ω = K⁻ᵀK⁻¹` (ảnh của conic tuyệt đối).
- Hai hướng vuông góc `d_i ⟂ d_j` cho `v_iᵀ ω v_j = 0`.
- *Chứng minh:* `v_iᵀ ω v_j = (K R d_i)ᵀ K⁻ᵀ K⁻¹ (K R d_j) = d_iᵀ Rᵀ R d_j = d_iᵀ d_j = 0`.
- Với skew 0 và pixel vuông, `ω ∝ [[1, 0, −cx], [0, 1, −cy], [−cx, −cy, cx² + cy² + f²]]`. Viết `ω = [[w1, 0, w2], [0, w1, w3], [w2, w3, w4]]` thì mỗi cặp vuông góc cho một phương trình **tuyến tính** theo `w`.
- Gộp nhiều ảnh cùng camera được hệ `A w = 0`. Từ nghiệm suy ra `cx = −w2/w1`, `cy = −w3/w1`, `f² = w4/w1 − cx² − cy²`.
- Điểm tụ ở vô cực là vector đồng nhất có thành phần thứ ba bằng 0, vẫn dùng được, không cần trường hợp riêng.
- Công thức không có tham số nào chọn theo đáp án, nên đúng cho mọi K thoả mô hình. Test `test_exact_recovery_random_cameras` kiểm 200 camera ngẫu nhiên (góc nhìn 20–120°, tâm lệch tới ±15% ảnh): sai lệch < 10⁻⁶.

**Định lý 2 (khi nào xác định được).**
- Ẩn `w` có 4 thành phần, sai khác tỉ lệ, nên cần `rank A = 3`.
- *Trường hợp suy biến:* một ảnh nhìn dọc theo trục của lưới vuông góc có điểm tụ `(c, ∞ₓ, ∞ᵧ)`. Mọi phương trình khi đó không chứa `w4`, nên `f` không xuất hiện và không xác định được. Module phải từ chối (test `test_single_frame_axis_aligned_is_degenerate`).
- Camera nằm ngang và chỉ xoay yaw: vẫn tách được `cy` nhờ điểm tụ dọc ở vô cực (test `test_only_yaw_on_level_camera_cannot_separate_cy`).

**Định lý 3 (độ nhạy).** Xét hai điểm tụ ngang trên đường chân trời, `u1 = cx + a` và `u2 = cx − f²/a`.
- Khi `cx` sai một lượng `δ`, `f` sai khoảng `df/f ≈ (δ/2)(a/f² − 1/a)`.
- Ví dụ: điểm tụ của đường đi gần tâm ảnh (`a = 20 px`), `δ = 11 px` (đúng bằng độ lệch tâm quang học so với tâm ảnh của KITTI) cho sai số khoảng 27%.
- Vì vậy phải ước lượng tâm quang học cùng lúc, không được giả định nó ở giữa ảnh.

**Định lý 4 (hai khung hình) [Huang & Faugeras 1989; Mendonça & Cipolla 1999].**
- Với ma trận cơ bản `F` giữa hai khung, `E = KᵀFK` là ma trận thiết yếu khi và chỉ khi có hai giá trị kỳ dị khác 0 bằng nhau.
- Hàm mất mát `C(K) = trung bình (σ1 − σ2)/(σ1 + σ2)` nhỏ nhất (bằng 0 khi không nhiễu) tại K đúng.

**Hệ quả (suy biến khi chỉ tịnh tiến) [Sturm 2001].**
- Nếu chỉ tịnh tiến thì `F = [e]×`, và với mọi K, `Kᵀ[e]×K = det(K)·[K⁻¹e]×` là ma trận phản xứng, luôn có hai giá trị kỳ dị bằng nhau.
- Khi đó mọi K đều cho `C = 0`, nên không xác định được `f`. Xe đi thẳng gần đúng là trường hợp này.
- Do đó chỉ dùng cặp khung có quay (góc quay ≥ 2°), không đủ cặp thì từ chối (test `test_pure_translation_is_refused`).

## 6.2 Module `dtt.focal`

| Thành phần | Việc | Nguồn |
|---|---|---|
| `lines.py` | Đoạn thẳng bằng LSD (OpenCV 5.0) | [Grompone von Gioi 2010] |
| `vp.py` | Tối đa 3 điểm tụ mỗi ảnh: RANSAC tuần tự theo góc, tinh chỉnh bình phương tối thiểu. Điểm tụ "dọc" là điểm có đoạn hỗ trợ gần phương thẳng đứng của ảnh (giả định camera đứng thẳng). Cặp vuông góc: (dọc, ngang) và (ngang 1, ngang 2) | [Košecká & Zhang 2002; Toldo & Fusiello 2008] |
| `iac.py` | `solve`: giải đại số bằng SVD, IRLS Huber, từ chối khi rank thấp. `solve_angular`: khớp theo góc với hàm Cauchy, nhiều điểm khởi tạo trên khoảng góc nhìn chung | Định lý 1–3 |
| `twoview.py` | SIFT, `F` bằng USAC-MAGSAC, chọn cặp có quay ≥ 2°, tìm chung `(f, cx, cy)` cực tiểu `C(K)`, bootstrap theo khối. Từ chối khi < 20 cặp có quay hoặc nửa độ rộng CI > 5% | Định lý 4 |
| `api.py` | `estimate_single`, `collect_pairs`/`estimate_pooled_from_pairs`, `video_pairs`/`estimate_video_from_pairs` | |

Mọi tham số nằm trong `config.yaml` mục `v5_focal` và được đặt trước khi xem kết quả KITTI nào. Test tổng hợp (`tests/test_focal_iac.py`, `tests/test_focal_twoview.py`) kiểm:
- khôi phục đúng K ngẫu nhiên, cả khi có điểm tụ ở vô cực;
- sai số giảm khi tăng số khung;
- chịu được 20–33% cặp không vuông góc;
- từ chối khi suy biến;
- đồng biến khi phóng ảnh;
- package không đọc file.

Kết quả: `56 passed` (`.venv_paper`).

## 6.3 Dev: điều gì khiến protocol đổi trước khi chấm

Chạy trên dev (`outputs/20261103T134508Z_focal_dev`: Object D1 có 6.057 ảnh, Tracking 0000–0002):

| | f ước lượng | Sai số | Ghi chú |
|---|---:|---:|---|
| Điểm tụ gộp, D1 | 607,4 (thật 721,54) | −15,8% | 1.000 / 3.000 / 6.057 ảnh: −14,7 / −17,7 / −15,8% ⇒ **lệch hệ thống, không phải nhiễu** |
| Điểm tụ ảnh đơn, D1 | — | trung vị 39,5% | Chỉ 4,2% ảnh có đủ 3 điểm tụ |
| Hai khung, 0000 | 693,8 | −3,85% | 137 cặp có quay |
| Hai khung, 0001 | 722,1 | **+0,08%** | 60 cặp có quay |
| Hai khung, 0002 | — | từ chối | 0 cặp có quay (đi thẳng) |

**Vì sao điểm tụ lệch.**
- Công thức không sai: chỉ giữ các cặp mà góc thật lệch 90° dưới 0,5° (chọn bằng K thật, chỉ để chẩn đoán) thì cùng bộ giải cho 718,4 (−0,4%).
- Lỗi nằm ở **giả định vuông góc trên ảnh KITTI**. Chỉ 6,8% cặp ngang–ngang vuông góc trong phạm vi 1°.
- Cặp dọc–ngang **khớp tại K sai nhiều hơn tại K thật**: trong phạm vi 0,5° có 1.985 cặp khớp tại K sai, so với 1.684 cặp tại K thật. Vạch đường trên dốc không phải đường nằm ngang 3D, và mặt nhà không luôn vuông góc với đường.
- Vì vậy không cách chọn cặp nào chỉ dựa vào ảnh sửa được lệch này. Thử thêm bộ ước lượng đồng thuận cực đại (giả thuyết K từ từng ảnh, đếm cặp khớp) vẫn ra −13%.
- **Quyết định ghi trong protocol trước khi chấm:** không gộp điểm tụ với hai khung (bootstrap của điểm tụ hẹp nhưng lệch, nên gộp theo nghịch đảo phương sai sẽ bị kéo theo độ lệch). G1 và G3 vẫn chấm như kế hoạch.

## 6.4 Kết quả test (chấm một lần, protocol commit `0614f72` trước khi chạy)

Nguồn: `outputs/20261103T141454Z_focal_eval`.

| Cổng | Kết quả | Số đo |
|---|---|---|
| G1 điểm tụ gộp theo ngày ≤ 1% | **FAIL** | D2: 647,0 (thật 707,05), sai −8,5%, CI [633,8; 660,5] (không chứa giá trị thật). D4: không ra nghiệm |
| G2 hai khung theo chuỗi, trung vị ≤ 2%, tệ nhất ≤ 5% | **FAIL** | Chỉ **1/15** chuỗi trả số: 0007 ra 696,8 (thật 721,54), sai −3,4%, CI [689,1; 704,4] (không chứa giá trị thật) |
| G3 ảnh đơn, phủ ≥ 30%, trung vị ≤ 5% | **FAIL** | Phủ 2,3%; trung vị sai 31,7% |
| G4 đồng biến | **FAIL (sát ngưỡng)** | Chỉ 0007 có ước lượng gốc. Phóng 0,6 / 0,8 / 1,25: `f̂(s)/(s·f̂(1))` lệch −0,75% / −0,75% / +0,05% (ngưỡng 0,5%). Cắt 60 px: f lệch −0,24%, cx dịch đúng lượng cắt, lệch 0,99 px (đạt, ngưỡng 2 px). `outputs/20261103T141455Z_focal_equivariance` |
| G5 test tổng hợp | **PASS** | `56 passed` |
| G6 phân biệt camera 707 và 721 | **Không chấm được** | Mỗi nhóm cần ≥ 2 chuỗi có số |

**Đọc G4:** module bám theo phép phóng và phép cắt: f thay đổi đúng tỉ lệ trong khoảng 0,75%, và cx dịch đúng lượng cắt. Như vậy nó không "ghi nhớ" một giá trị f. Phần lệch 0,75% đến từ việc lấy mẫu lại ảnh làm đổi điểm đặc trưng; con số này nhỏ hơn nhiều so với sai số −3,4% ở tỉ lệ gốc. Cổng vẫn FAIL vì ngưỡng 0,5% đã khoá trước, và chỉ kiểm được trên 1 chuỗi.

**Chuỗi bị từ chối:**
- 9 chuỗi gần như không quay (0–11 cặp có quay so với mức tối thiểu 20). Đây là suy biến tịnh tiến, đúng như Hệ quả của Định lý 4.
- 5 chuỗi có quay nhưng kết quả không ổn định. Trong đó 0006 cho 543,0 (−24,7%) và 0014 cho 661,1 (−6,5%) trước khi bị từ chối. **Cơ chế từ chối đã chặn đúng hai ước lượng xấu.**

**Phân tích sau khi chấm (không dùng để đổi cổng).** Chuỗi 0020 có 132 cặp có quay nhưng không ra số: mọi điểm khởi tạo hội tụ về f = 265,9, nằm ngoài khoảng tìm. Hàm `C(K)` tại f = 266 (0,0168) **nhỏ hơn** tại K thật (0,0194). Tức hàm mất mát đại số Mendonça–Cipolla thiên về f nhỏ khi `F` nhiễu và cặp gần suy biến. Đây là giới hạn của hàm mất mát, không phải lỗi code; cách sửa có nền tảng là ước lượng hợp lý cực đại (bundle adjustment tự hiệu chỉnh, mục 6.6).

**Ảnh hưởng lên khoảng cách** (`outputs/20261103T143416Z_focal_distance`, V2-M, Val, box YOLO, mốc mặt gần):

| Ngày | f dùng | AbsRel | Bias | Chênh so với f thật [CI 95%] |
|---|---|---:|---:|---|
| D2 (n = 1.761) | f thật 707,05 | 0,0790 | +0,020 | — |
| D2 | điểm tụ 647,0 (−8,5%) | 0,1044 | −0,067 | **+0,0254 [+0,0219; +0,0288]** |
| D4 (n = 1.241) | f thật 718,86 | 0,0890 | +0,004 | không có ước lượng |

Không có chuỗi video nào của cùng camera D2/D4 trả số, nên không đo được trường hợp "hiệu chỉnh bằng video rồi đo khoảng cách".

## 6.5 Kết luận

- **Toán đúng và kiểm được** (G5: khôi phục chính xác trên dữ liệu tổng hợp, từ chối đúng khi suy biến). Khi dữ liệu đủ thông tin, module ra gần đúng: dev 0001 +0,08%, dev 0000 −3,85%, test 0007 −3,4%.
- **Trên KITTI thật, module chưa đạt yêu cầu "gần bằng tiêu cự KITTI"**: G1, G2, G3 FAIL.
- **Nguyên nhân 1: dữ liệu thiếu thông tin.** Xe chủ yếu đi thẳng (9/15 chuỗi suy biến), và cảnh không đủ vuông góc.
- **Nguyên nhân 2: hàm mất mát đại số lệch.** Hàm này thiên về f nhỏ, nên kể cả khi trả số thì sai khoảng −3%, và CI không chứa giá trị thật.
- **Mức bằng chứng: Moderate** cho kết luận âm (protocol khoá trước, 15 chuỗi + 2 ngày, có đối chứng tổng hợp). So với mốc ngoài: Chawla et al. 2021 đạt sai f_x trung vị 1,67% trên KITTI raw bằng SfM tự hiệu chỉnh; dữ liệu khác nhau nên chỉ so định tính.
- **Hệ quả cho camera khác:** chưa nên dùng module này thay cho hiệu chỉnh bằng bàn cờ. Dùng được làm **kiểm tra chéo** khi có đoạn xe rẽ: nếu module trả số (không từ chối), sai khoảng ±4% trên các chuỗi đã thấy.

## 6.6 Việc tiếp theo có cơ sở

1. **Bundle adjustment tự hiệu chỉnh** trên cửa sổ dài chứa khúc rẽ (ước lượng hợp lý cực đại theo sai số chiếu lại). Hướng này loại được lệch của hàm mất mát đại số và là cách của Chawla 2021 và COLMAP. Bản thử nhanh trên cửa sổ 1 s không di chuyển được f vì cửa sổ quá ngắn, gần suy biến.
2. **Thêm cảm biến khi có:** GPS/IMU cho góc quay thật giữa khung, khi đó `f` xác định từ `Δu = f·tan Δψ`. Điện thoại có sẵn gyroscope.
3. **Trong app:** bàn cờ quay đúng chế độ ghi hình vẫn là nguồn chính (σ_f < 1%); module này làm nguồn dự phòng có từ chối (Plan giai đoạn sau).

## 6.7 Tài liệu tham khảo của chương

PDF truy cập mở ở `01_research/papers/` (danh sách và SHA-256 trong `SOURCES.md`).

- [Caprile & Torre 1990] B. Caprile, V. Torre. Using vanishing points for camera calibration. IJCV 4:127–139, 1990. doi:10.1007/BF00127813
- [Cipolla et al. 1999] R. Cipolla, T. Drummond, D. Robertson. Camera calibration from vanishing points in images of architectural scenes. BMVC 1999. doi:10.5244/C.13.38 (PDF đính kèm)
- [Hartley & Zisserman] R. Hartley, A. Zisserman. Multiple View Geometry in Computer Vision, 2nd ed. Cambridge University Press, 2004. §8.6, §8.8, §9.6, ch. 19
- [Huang & Faugeras 1989] T. S. Huang, O. D. Faugeras. Some properties of the E matrix in two-view motion estimation. IEEE TPAMI 11(12):1310–1312, 1989
- [Mendonça & Cipolla 1999] P. R. S. Mendonça, R. Cipolla. A simple technique for self-calibration. CVPR 1999. doi:10.1109/CVPR.1999.786984
- [Bougnoux 1998] S. Bougnoux. From projective to Euclidean space under any practical situation, a criticism of self-calibration. ICCV 1998. doi:10.1109/ICCV.1998.710808
- [Sturm 2001] P. Sturm. On focal length calibration from two views. CVPR 2001. doi:10.1109/CVPR.2001.990940 (bản mở: hal.inria.fr/inria-00525660; tải tự động bị chặn)
- [Stewénius et al. 2005] H. Stewénius, D. Nistér, F. Kahl, F. Schaffalitzky. A minimal solution for relative pose with unknown focal length. CVPR 2005 (PDF đính kèm)
- [Grompone von Gioi 2010] R. Grompone von Gioi, J. Jakubowicz, J.-M. Morel, G. Randall. LSD: a fast line segment detector with a false detection control. IEEE TPAMI 32(4):722–732, 2010. doi:10.1109/TPAMI.2008.300 (bản IPOL đính kèm)
- [Košecká & Zhang 2002] J. Košecká, W. Zhang. Video compass. ECCV 2002
- [Toldo & Fusiello 2008] R. Toldo, A. Fusiello. Robust multiple structures estimation with J-Linkage. ECCV 2008. doi:10.1007/978-3-540-88682-2_41
- [Geiger 2013] A. Geiger, P. Lenz, C. Stiller, R. Urtasun. Vision meets robotics: the KITTI dataset. IJRR 32(11), 2013. doi:10.1177/0278364913491297 (PDF đính kèm)
- [Chawla 2021] H. Chawla, M. Jukola, S. Marzban, E. Arani, B. Zonooz. Practical auto-calibration for spatial scene-understanding from crowdsourced dashcamera videos. VISAPP 2021. arXiv:2012.08375 (PDF đính kèm)

Tôi không tìm được paper bình duyệt nào đo sai số tiêu cự trên KITTI bằng điểm tụ (tìm 2026-11-03).

# Chương VII — Cue mặt đường tự hiệu chỉnh và model depth tải sẵn; xác nhận bằng lần mở Test thứ 3 (2026-11-05)

## 7.1 Kết luận

**Phương án mới FUc** gộp V2-M với khoảng cách từ mặt đường theo độ bất định. Cue mặt đường được **tự hiệu chỉnh theo từng camera mà không dùng nhãn**. Kết quả:
- **Qua cả 5 cổng khoá trước** trên Test D3 (lần mở thứ 3).
- **AbsRel mốc mặt gần, box YOLO: V2-M 0,0878 → FUc 0,0707**, chênh **−0,0172 [−0,0207; −0,0141]**, n = 1.247.

FUc chỉ dùng hình học: không train mạng, khoảng 0,002 ms/vật trên CPU.

| Điểm | Số đo | Nguồn |
|---|---|---|
| Val (chọn), box YOLO | V2-M 0,0831 → FUc 0,0733; Δ −0,0098 [−0,0127; −0,0069] | `outputs/20261105T073909Z_select_v6` |
| LODO (G3) | thắng 3/3 ngày: D1 −0,0116 [−0,0129; −0,0103]; D2 −0,0003 [−0,0045; +0,0041]; D4 −0,0234 [−0,0259; −0,0211] | `outputs/20261105T073927Z_lodo_v6` |
| **Test D3 lần 3**, box YOLO | **−0,0172 [−0,0207; −0,0141]**; bin 0–20 m: −0,0250 | `outputs/20261105T074034Z_test3_confirm` |
| Test D3, **box GT** | V2-M 0,0573, FUc 0,0579: Δ +0,0006 [−0,0020; +0,0034], **không có lợi** | như trên |
| Pipeline, detector D1, 16 chuỗi Tracking | 0,0894 → 0,0772; Δ −0,0122 [−0,0208; −0,0013] (bootstrap theo chuỗi) | `ADAS_Pipeline_v1/outputs/20261105T074328Z_e1e_fuc` |

**Đọc đúng mức:**
- Lợi ích trên D3 chủ yếu đến từ việc **bù lỗi box của detector**. Cue mặt đường chỉ dùng cạnh đáy box, còn V2-M dùng cả chiều cao box. Với box GT, D3 không có lợi, dù trên Val box GT có lợi (−0,0093).
- Vì vậy chưa thể nói FUc đã giải quyết lỗi lớn nhất (chiều cao từng xe, +0,053).
- **Model depth tải sẵn không giúp.**
  - Depth Anything V2 Metric Outdoor Small, lấy theo từng vật: Val 0,1438.
  - Đặt scale theo khung từ các vật khác: Val 0,1616.
  - Gộp ba cue F3c: Val 0,0788, Test 0,0710, ngang FUc nhưng tốn khoảng 100 ms/ảnh trên GPU.
- **Mức bằng chứng: Moderate.** Test đã mở 3 lần, và FUc được thêm vào danh sách **sau khi** thấy kết quả Val lần đầu (§7.4). Mạnh hơn kết quả Chương V vì có tập Test chấm một lần với danh sách mô hình khoá trước.

## 7.2 Câu hỏi và cơ sở

Ngân sách lỗi (§5.4) cho thấy lỗi lớn nhất của V2-M là **chiều cao từng xe lệch khỏi trung vị lớp** (+0,0527). Lỗi này gần như hằng số theo từng xe (ICC 0,81). Muốn giảm nó thì cần một nguồn thông tin **không phụ thuộc chiều cao xe**.

Research (2026-11-04, 3 hướng, đọc paper gốc khi được):
- **Cue mặt đường:** khoảng cách lấy từ điểm chạm đất `Z = f_y·H_cam/(y2 − c_y)`, không phụ thuộc chiều cao xe.
  - MonoGround (Qin & Li, CVPR 2022) bỏ được sự phụ thuộc vào chiều cao.
  - GPENet (arXiv 2211.01556, chưa xác minh venue): lỗi depth L1 1,362 → 0,991 m so với GUPNet.
  - Yếu điểm đã biết: pitch, dốc, đáy box bị cắt.
  - V3 cũ của nhóm (§3.4, trọng số cố định, mốc tâm) không giúp.
- **Gộp theo độ bất định thắng mọi cue đơn:** MonoFlex (Zhang et al., CVPR 2021); GUPNet (Lu et al., ICCV 2021) lan truyền σ của chiều cao qua phép chiếu.
- **Model depth nền tảng lấy theo từng vật kém hình học:** bảng của DistFormer (Panariello et al., CVIU 2025, arXiv 2401.03191) cho DAv2-B/L khoảng 0,27 AbsRel theo vật trên KITTI.
- **Rò rỉ:** split Eigen trùng 1.258 ảnh với KITTI-3D val (arXiv 2208.07137), nên chỉ dùng checkpoint chưa train trên KITTI thật. DAv2 Metric Outdoor fine-tune trên Virtual KITTI 2, theo model card.
- **Đặt scale model depth theo khung từ nhiều vật:** không tìm thấy paper. Đây là giả thuyết riêng của nhóm.

## 7.3 Phương pháp (mốc mặt gần, box YOLOv10s)

| Mã | Công thức |
|---|---|
| V2-M | `f_y·H_lớp/h` (đối chứng, không đổi) |
| GP | `f_y·1,65/(y2 − c_y)`; bỏ khi đáy box cách mép dưới ảnh ≤ 3 px |
| GPc | GP chia cho **độ lệch của camera** = trung vị `GP/V2-M` trên **mọi detection** của camera đó (không dùng nhãn) |
| FM / FMc | depth model: trung vị depth ở 40% dưới, 50% giữa của box (chọn trên holdout); bản `c` tự hiệu chỉnh như GPc |
| SS | `s·FM`, `s` = trung vị `V2-M/FM` của các vật **khác** cùng ảnh, cần ≥ 3 vật (chọn trên holdout) |
| FU, FUc, FF, FFc, F3, F3c, GS | gộp log theo nghịch đảo phương sai: `w = 1/σ²`, `σ(Z) = a + b·Z` |

Bias và σ(Z) của mỗi cue fit trên Train D1 trừ holdout (13.784 vật), box YOLO. Lỗi ngẫu nhiên log theo vật trên tập fit: V2-M khoảng 0,088; GP khoảng 0,062 + 0,0032·Z; FM khoảng 0,073 (`select_v6.json :: params.cue_params`).

**Vì sao cần tự hiệu chỉnh:** độ lệch `GP/V2-M` (log) theo camera là D1 −0,037, D2 +0,122, D4 +0,161. Đường chân trời hoặc độ cao camera thực tế khác nhau giữa các ngày, dù `c_y` theo calib. Độ lệch này ước lượng được từ vài nghìn detection mà không cần nhãn.

## 7.4 Diễn biến chọn mô hình (minh bạch)

1. **Holdout:** ROI `lower_p50` thắng (0,0957), SS cần ≥ 3 vật. Go/no-go cho model depth là GO (FM thô 0,1033 < 0,15).
2. **Val lần đầu:** GP 0,3625, FU 0,1041. Ứng viên tốt nhất FF 0,0908 vẫn kém V2-M 0,0831. Phân tích theo ngày cho thấy GP lệch +19% ở D2/D4, không phải lỗi code.
3. **Sửa đổi trước khi khoá:**
   - thêm các bản `c` tự hiệu chỉnh theo camera. **FUc** được chọn trên Val (0,0733);
   - đo thời gian cho G5: bản đầu đo cả overhead pandas khi gọi một dòng (1,38 ms). Sửa thành hàm numpy cho một vật, có kiểm khớp code chính (lệch tối đa 4,8·10⁻¹⁶): **0,0027 ms p95**.
4. **Review độc lập** (subagent) không tìm thấy lỗi tính toán hay rò rỉ Test. Hai chỗ hở được vá trước khi khoá: `56` phải kiểm đúng run chọn và run LODO ghi trong protocol, và toàn bộ config `v6:` được đóng băng.
5. **Khoá:** protocol commit `7bd82ec` (2026-11-05 07:39:30 UTC), rồi mở Test lúc 07:39:41 UTC (`outputs/TEST_OPENED_3rd.json`). SHA của `TEST_OPENED.json` và `TEST_OPENED_1st_prefix.json` không đổi.

Vì FUc được thêm sau khi thấy Val, số Val của FUc lạc quan. Bằng chứng chính là LODO và D3.

## 7.5 Kết quả Test D3 lần 3

**Kiểm tái lập:** V2 (H_eff), mốc tâm, box YOLO ra **0,0781**, n = 1.247, khớp Test lần 2.

| Mốc mặt gần, box YOLO (n = 1.247) | AbsRel [CI 95%] | Bias | Δ so với V2-M [CI 95%] |
|---|---|---|---|
| V2 (H_eff, giữ nguyên) | 0,1266 [0,1158; 0,1372] | +0,106 | +0,0387 [+0,0322; +0,0457] |
| B1 (H sách giáo khoa) | 0,0992 [0,0931; 0,1060] | +0,039 | +0,0113 [+0,0101; +0,0125] |
| V2-M | 0,0878 [0,0819; 0,0944] | +0,040 | — |
| **FUc (CAND)** | **0,0707 [0,0659; 0,0762]** | +0,028 | **−0,0172 [−0,0207; −0,0141]** |
| F3c (phụ) | 0,0710 [0,0656; 0,0771] | +0,025 | −0,0168 [−0,0213; −0,0123] |
| FFc (phụ) | 0,0872 | | −0,0007 [−0,0049; +0,0038] |
| FMc / SS / GPc (phụ) | 0,1103 / 0,1324 / 0,1434 | | đều xấu hơn |

CI bootstrap ghép cặp theo cụm dHash của ảnh Test, 10.000 lần.

| Cổng | Điều kiện | Kết quả |
|---|---|---|
| G1 | CI của Δ < 0 | PASS |
| G2 | Δ ≤ −0,005 | PASS (−0,0172) |
| G3 | LODO ≥ 2/3 ngày | PASS (3/3) |
| G4 | bin 0–20 m không xấu hơn +0,005 | PASS (−0,0250) |
| G5 | < 1 ms/vật CPU | PASS (0,0027 ms p95) |

**Theo khoảng cách (box YOLO):**

| Bin | n | V2-M | FUc |
|---|---:|---:|---:|
| 0–20 m | 764 | 0,0948 | 0,0698 |
| 20–40 m | 439 | 0,0761 | 0,0725 |
| 40–60 m | 44 | 0,0838 | 0,0668 |

**Theo lớp:**

| Lớp | n | V2-M | FUc |
|---|---:|---:|---:|
| Car | 552 | 0,0834 | 0,0620 |
| Pedestrian | 669 | 0,0885 | 0,0737 |
| Truck | 24 | 0,1497 | 0,1774 (xấu hơn, ít mẫu) |

## 7.6 Trong pipeline (`ADAS_Pipeline_v1`, nhánh `exp/range-v6`, chưa merge, chưa push)

- **Cách tích hợp:** `adas.range_fusion.GroundFusion`, bật bằng `range.fusion_gp.enabled` (mặc định **tắt**). Độ lệch camera là trung vị chạy trên 2.000 detection gần nhất; trước 50 detection đầu thì dùng V2-M.
- **TTC và FCW không đổi:** mức cảnh báo tính trước khi gộp, và vị trí ngang vẫn theo L1.
- **Kết quả E1e** (protocol `cc9319f` commit trước khi chấm), detector D1, 16 chuỗi Tracking, bỏ 0018 và 0019:
  - AbsRel mặt gần 0,0894 → 0,0772, Δ −0,0122 [−0,0208; −0,0013];
  - bin 0–20 m: 0,0994 → 0,0854;
  - sai số tương đối THW của xe dẫn đầu 0,0550 → 0,0523, chênh [−0,0144; +0,0114], **chưa phân giải được**.
- **Test pipeline:** `15 passed`.

## 7.7 Hạn chế

1. **Test D3 đã mở 3 lần,** và FUc được thêm sau khi thấy Val. Khoảng tin cậy chưa tính tới việc chọn trong 12 ứng viên.
2. **Cue mặt đường giả định đường phẳng,** camera ít đổi pitch, và biết chiều cao camera (KITTI 1,65 m). Độ lệch tự hiệu chỉnh bù được sai lệch cố định của camera, nhưng không bù được dốc hay phanh gấp trong từng khung.
3. **Trên A73 chưa đo chiều cao camera và chưa có GT**, nên không suy ra được cho điện thoại. App chưa có FUc.
4. Truck và Cyclist ít mẫu; Truck xấu hơn trên D3.
5. Tự hiệu chỉnh cần một số detection trước khi dùng được (50 trong pipeline). Ở đầu chuyến đi hệ thống chạy V2-M.

## 7.8 Việc tiếp theo có cơ sở

1. Đo chiều cao camera trên xe có A73, và thu một ít GT khoảng cách (thước laser) để kiểm FUc trên điện thoại.
2. Ước lượng pitch theo khung (IMU của điện thoại, hoặc điểm tụ làn đường) để giảm lỗi của cue mặt đường khi phanh hay qua gờ.
3. Lỗi chiều cao từng xe vẫn chưa được giải quyết với box GT. Hướng có bằng chứng là đầu dự đoán kích thước/σ (GUPNet, MonoRCNN), nhưng cần train; lần này đã loại theo lựa chọn.

## 7.9 Tài liệu tham khảo của chương

| # | Tài liệu | Nơi đăng | URL |
|---|---|---|---|
| 1 | Qin & Li, MonoGround: Detecting Monocular 3D Objects From the Ground | CVPR 2022 | openaccess.thecvf.com/content/CVPR2022/html/Qin_MonoGround_Detecting_Monocular_3D_Objects_From_the_Ground_CVPR_2022_paper.html |
| 2 | Ground Plane Matters (GPENet) | arXiv 2211.01556 (venue chưa xác minh) | arxiv.org/abs/2211.01556 |
| 3 | Zhang, Lu, Zhou, MonoFlex: Objects are Different | CVPR 2021 (venue theo trí nhớ, chưa xác minh) | arxiv.org/abs/2104.02323 |
| 4 | Lu et al., GUPNet: Geometry Uncertainty Projection Network | ICCV 2021 (venue theo trí nhớ) | arxiv.org/abs/2107.13774 |
| 5 | Shi et al., MonoRCNN | ICCV 2021 (venue theo trí nhớ) | arxiv.org/abs/2104.03775 |
| 6 | Panariello et al., DistFormer | CVIU 2025, DOI 10.1016/j.cviu.2025.104303 | arxiv.org/abs/2401.03191 |
| 7 | Yang et al., Depth Anything V2 | arXiv 2406.09414 | huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf |
| 8 | Rò rỉ Eigen ↔ KITTI-3D val | arXiv 2208.07137 | arxiv.org/abs/2208.07137 |
| 9 | Geiger, Lenz, Stiller, Urtasun, Vision meets robotics: KITTI | IJRR 2013 | cvlibs.net/publications/Geiger2013IJRR.pdf (chiều cao camera 1,65 m) |
| 10 | Mobileye, US 9,223,013 B2 (ước lượng kích thước vật qua cue mặt đường, chân trời gộp nhiều nguồn) | Patent | patents.google.com/patent/US9223013B2/en |


# Bảng tự đánh giá Task 2

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Bảng thống kê nguồn dữ liệu | Xong | §1.1; `outputs/20261028T054013Z_data_stats/data_stats.json` |
| Quy trình làm sạch và gán nhãn | Xong (nhãn gốc KITTI, không Kappa) | §1.2; `fig_cleaning_funnel.png` |
| Phân tích mất cân bằng (định lượng) | Xong | §1.4 (52,5:1; >60 m 2,6%) |
| Xử lý mất cân bằng, biểu đồ trước/sau | Xong (chỉ cho DisNet, trên Train) | §1.5; `fig_weights_before_after.png` |
| Baseline 1 chạy xong | Xong | §2.2; `outputs/*_ablation_*/ablation.md` |
| Baseline 2 chạy xong | Xong (3 seed) | §2.2 |
| Bảng Paper vs Thực nghiệm | Xong (B1 không có số paper cùng giao thức) | §2.2 |
| Gap Analysis | Xong | §2.3 |
| Proposed V1 chạy xong | Xong (không cải thiện — đã phân tích) | §3.1–3.2 |
| Failure case analysis | Xong (phân nhóm định lượng, ví dụ ngẫu nhiên) | §3.2, §3.6; `outputs/20261028T060237Z_failure_cases/` |
| V2 (và các bản tiếp theo) | Xong: V3 thử và loại; V2 đính chính thành V2-M; SVR thử và loại | §3.3–3.4, Chương V |
| Bảng ablation tổng hợp | Xong (Val + Test lần 2, CI; Test lần 1 để đối chiếu) | §3.5 |
| Đánh giá latency/model size | Xong (RTX 5060 Ti + CPU) | §4.5; `latency.json` |
| Slide 18–25 trang | Chưa làm | — |
| (RAG) Docker, microservices, CI/CD | Không áp dụng | — |
| Paper Springer 6–8 trang | Chưa làm | — |

**Khó khăn nhất:** (1) dữ liệu KITTI chỉ có 4 ngày ghi ⇒ Test nhỏ; (2) đánh giá cảnh báo đúng nghĩa FCW cần lọc làn đường và tình huống nguy hiểm thật, KITTI gần như không có.

---

# Tái lập

```bash
cd Distance_TTC_v2
PY=/d/adas_work/.venv/Scripts/python.exe
$PY -m pytest -q tests                                     # kiểm thử
$PY scripts/01_make_split.py                               # chia theo ngày + dHash
$PY scripts/00_data_stats.py                               # Chương I
$PY scripts/03_run_distance.py --eval-split val --boxes both   # B1, B2, V1, V2, V3 + ablation (Val)
$PY scripts/06_failure_cases.py                            # failure groups + ảnh
$PY scripts/07b_detector_quality.py                         # P/R/AP detector
$PY scripts/04_run_ttc.py --boxes gt   --priors <priors_eff.json>
$PY scripts/04_run_ttc.py --boxes yolo --priors <priors_eff.json>
$PY scripts/05_latency.py                                  # latency
$PY scripts/07_demo_video.py                               # video demo
# Test đã mở 3 lần (outputs/TEST_OPENED_1st_prefix.json, outputs/TEST_OPENED.json, outputs/TEST_OPENED_3rd.json); lệnh đã dùng:
# $PY scripts/03_run_distance.py --eval-split test --boxes both --open-test
# v6 (Chương VII): 50_fm_cache.py -> 52_select_v6.py --lock-protocol -> 53_lodo_v6.py -> commit -> 56_test3_confirm.py --open-test-3rd
```

Mọi đường dẫn, seed, ngưỡng nằm trong `config.yaml`; mỗi file kết quả có `_meta` (lệnh, seed, SHA-256 của config, thời điểm UTC).

# Tài liệu tham khảo

1. G. P. Stein, O. Mano, A. Shashua. Vision-based ACC with a single camera: bounds on range and range rate accuracy. IEEE IV, 2003.
2. E. Dagan, O. Mano, G. P. Stein, A. Shashua. Forward collision warning with a single camera. IEEE IV, 2004.
3. M. A. Haseeb et al. DisNet: a novel method for distance estimation from monocular camera. IROS PPNIV Workshop, 2018.
4. J. Zhu, Y. Fang. Learning object-specific distance from a monocular image. ICCV, 2019.
5. M. Vajgl, P. Hurtik, T. Nejezchleba. Dist-YOLO: fast object detection with distance estimation. Applied Sciences 12(3):1354, 2022.
6. N. Panariello et al. Monocular per-object distance estimation with masked object modeling (DistFormer). arXiv:2401.03191 / CVIU, 2025.
7. A. Badki, O. Gallo, J. Kautz, P. Sen. Binary TTC: a temporal geofence for autonomous navigation. CVPR, 2021.
8. A. Geiger, P. Lenz, R. Urtasun. Are we ready for autonomous driving? The KITTI vision benchmark suite. CVPR, 2012.
9. A. Geiger, P. Lenz, C. Stiller, R. Urtasun. Vision meets robotics: the KITTI dataset. IJRR, 2013.
10. Euro NCAP. AEB Car-to-Car test protocol (định nghĩa TTC).
