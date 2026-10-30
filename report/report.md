---
title: "Ước lượng khoảng cách, TTC và cảnh báo va chạm bằng camera đơn trên KITTI"
subtitle: "Báo cáo Task 2 — Review lần 2 (module Khoảng cách + TTC)"
date: "2026-10-28"
---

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

**Lịch sử mở Test (minh bạch):** Test đã mở **2 lần**.

| Lần | Thời điểm (UTC) | Code | Lý do | Kết quả lưu ở |
|---|---|---|---|---|
| 1 | 2026-10-28 05:48:59 | trước khi sửa lỗi review | đánh giá cuối sau khi chọn V2 trên Val | `outputs/TEST_OPENED_1st_prefix.json`, `outputs/20261028T054925Z_ablation_test` |
| 2 | 2026-10-28 06:07:54 | sau khi sửa 3 lỗi review (§4.6) | lỗi ở **cách đánh giá** (ghép box, holdout DisNet), không phải chọn phương pháp | `outputs/TEST_OPENED.json`, `outputs/20261028T060818Z_ablation_test` |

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

- Thay `H` "sách giáo khoa" bằng **median `dimensions.h` của từng lớp trên Train** (Car 1,50, Van 2,13, Truck 3,29, Tram 3,59, Pedestrian 1,74, Cyclist 1,75 m).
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

**Lỗi X → giả thuyết → thay đổi Y → kết quả:**

- **Lỗi X:** V1 đoán gần hơn thực tế ~10% với Car, có hệ thống.
- **Giả thuyết nguyên nhân:** box 2D bao **cả khối hộp 3D** của xe nhìn từ trên cao (camera cao 1,65 m) — cạnh đáy phía gần chiếu thấp hơn, nóc phía xa chiếu lên ⇒ chiều cao box `h` **lớn hơn** `f·H/Z`. Dùng `H` = chiều cao thật của xe ⇒ `Z = f·H/h` bị nhỏ đi. Đây là lỗi của **mô hình**, không phải của nhãn.
- **Thay đổi Y:** không dùng chiều cao thật mà dùng **chiều cao hiệu dụng** đo thẳng từ dữ liệu Train: `H_eff = median( Z_gt · h_box / f )` theo từng lớp. Vẫn là công thức tam giác đồng dạng, chỉ đổi 6 con số:

| Lớp | H thật (median dims.h) | **H_eff** (V2) | Tăng |
|---|---|---|---|
| Car | 1,500 | **1,712** | +14,1% |
| Van | 2,130 | **2,313** | +8,6% |
| Truck | 3,290 | **3,385** | +2,9% |
| Tram | 3,590 | **4,196** | +16,9% |
| Pedestrian | 1,740 | **1,762** | +1,3% |
| Cyclist | 1,750 | **1,824** | +4,2% |

(H thật lấy từ lần fit trước; H_eff từ `outputs/20261028T060235Z_distance_val_yolo/priors_eff.json`.)

  Kiểm chứng giả thuyết: người (gần như "phẳng", không có chiều sâu) chỉ cần +1,3%; xe (hộp dài) cần +7…+18% — đúng như hiệu ứng phối cảnh dự đoán.
- **Kết quả (Val, YOLO box):** AbsRel 0,1019 → **0,0822**, Δ = **−0,0197 [−0,0225; −0,0169]**; bias −0,071 → +0,007. Nhóm lỗi "xa" giảm 22 → 0, "khác" 90 → 27.

## 3.4 V3 — thử thêm cue mặt đường (ground-plane)

- **Lỗi còn lại của V2:** 50% lỗi lớn là vật **bị che** ⇒ box thiếu phần trên/dưới ⇒ `h` sai.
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
9. **Test đã mở 2 lần** (§2.1). Không có quyết định chọn phương pháp nào dựa trên Test, nhưng từ nay mọi thay đổi phương pháp (Task 3) cần một tập test mới.

## 4.7 Kế hoạch Task 3

| Việc | Sửa lỗi nào | Cách đo |
|---|---|---|
| Lọc hành lang trước xe (|X| < 1,8 m) | 4.3: cảnh báo xe bên đường | precision cảnh báo, số báo nhầm / phút |
| Làm mượt `h` theo track (Kalman 1D) | 4.2: YOLO TTC MAE 1,17 s | TTC MAE YOLO, mục tiêu < 0,6 s |
| Fine-tune YOLO có lớp Van, box Cyclist kiểu KITTI | 3.6: 33% lỗi do sai lớp | AbsRel Van, recall Cyclist |
| Xử lý vật bị che (giữ Z theo track) | 3.6: 50% lỗi lớn | AbsRel nhóm occluded |
| Đo latency trên thiết bị nhúng | 4.5 | ms/frame |

---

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
| V2 (và các bản tiếp theo) | Xong: V2 giữ, V3 thử và loại | §3.3–3.4 |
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
$PY scripts/07_detector_quality.py                         # P/R/AP detector
$PY scripts/04_run_ttc.py --boxes gt   --priors <priors_eff.json>
$PY scripts/04_run_ttc.py --boxes yolo --priors <priors_eff.json>
$PY scripts/05_latency.py                                  # latency
$PY scripts/07_demo_video.py                               # video demo
# Test đã mở 2 lần (outputs/TEST_OPENED_1st_prefix.json, outputs/TEST_OPENED.json); lệnh đã dùng:
# $PY scripts/03_run_distance.py --eval-split test --boxes both --open-test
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
