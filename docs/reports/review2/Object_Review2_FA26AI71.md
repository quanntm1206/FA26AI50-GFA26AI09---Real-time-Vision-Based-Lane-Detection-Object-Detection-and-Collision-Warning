# FA26AI71 — Phần Object Detection: chuẩn bị Review 2

Phạm vi: nhận diện vật thể (BDD100K → A73/dashcam Việt Nam). Mọi số liệu dưới đây đều có file nguồn ghi ở cột "Nguồn"
hoặc ngay cuối mục. Biểu đồ được vẽ bằng script trong `docs/reports/review2/charts/` (charts-as-code).
Ngày chốt số: 2026-10-23. Các mục ghi **[đang chạy]** sẽ được điền khi job xong.

---

## Giai đoạn 1 — Dữ liệu

### 1.1 Nguồn dữ liệu

| Bộ dữ liệu | Online/Offline | Số mẫu | Định dạng | Dung lượng | Trường dữ liệu |
|---|---|---|---|---|---|
| BDD100K det pack v2 (bdd-data.berkeley.edu) | Online (public) | 69 863 ảnh train + 10 000 ảnh val; 1 472 397 box | JPG 1280×720 + YOLO txt | 4.72 GB (zip, sha `ac06bdd9…`) | 10 lớp BDD, bbox |
| A73 dashcam nhóm tự quay (Galaxy A73, 04/10/2026, TP.HCM) | **Offline** (tự thu) | 15 session; eval 400 · pool 6 585 · embargo 749 frame | JPG 1920×1080 | (frame trích từ video, xem `DATA_LOCATIONS.md`) | bbox người duyệt, session, video_ms |
| Dashcam VN (video nhóm thu thêm) | Offline | eval 197 · pool 335 · embargo 101 frame (84 video) | JPG 1920×1080 | — | như trên |
| KITTI Tracking training (cvlibs.net) | Online | 21 sequence; dùng để đo recall theo khoảng cách 3D | PNG 1242×375 + label_02 | — | bbox 2D, vị trí 3D |
| CARLA 0.9.16 capture_v4 (Town04) | Mô phỏng | 12 800 frame, khoảng cách xe trước thật | JPG 1280×720 | — | gt_gap_m, tốc độ |

Tách split A73/dashcam (`objects_v2/object_frames.jsonl`): **eval 597** (gán nhãn người, chia 2 fold theo session),
**pool 6 920** (nguồn silver label), **embargo 850** (niêm phong, chưa ai xem — dành cho test cuối).

### 1.2 Làm sạch và gán nhãn

Quy trình (mỗi bước có cổng kiểm tra; ảnh không qua cổng thì bị loại):
1. **Kiểm pack BDD**: pack v1 bị loại vì thiếu box pedestrian/motorcycle/bicycle (registry ghi INVALID); pack v2 kiểm
   SHA-256 trước khi train (`setup_pack.py`), 0 ảnh rỗng.
2. **Trích frame A73/dashcam** theo lưới 2 s + frame ưu tiên; lọc session/VID; tách eval/pool/embargo theo thời gian.
3. **Gán nhãn eval (597 frame) — duyệt gộp 5 model**: box của 5 detector (v1, ft960, D1, D3, D3b; conf ≥ 0.25) được gom
   cụm class-agnostic (IoU 0.5) → 6 493 cụm; người duyệt chọn verdict cho từng cụm: correct / wrong_class:c /
   false_positive / duplicate, đánh dấu xe 9–16 chỗ, đếm vật bị sót. Kết quả: 5 026 correct, 453 wrong_class,
   1 120 false_positive, 244 duplicate.
4. **Vật bị sót**: 127 vật đếm được nhưng chưa có box → sinh đề xuất từ 5 model + TTA, người duyệt xác nhận 212 box và
   **tự vẽ thêm 17 box** bằng công cụ vẽ trên trang review.
5. **Dedup cùng vật**: các cụm trùng một vật (IoU ≥ 0.5) gộp còn 1 (341 nhóm được gộp) → 1 vật = tối đa 1 TP.
6. **Box "unjudged"** (D4 tìm ra vật không có trong pool): người duyệt 201 box → **167 vật thật** được cộng vào ground
   truth cho **mọi** model (kể cả D1) để chấm công bằng.
7. **Làm mờ mặt + biển số** (Nghị định 13/2023) trước khi gửi dữ liệu sang máy thứ hai: EgoBlur Gen1 ∪ Gen2 (Meta,
   Apache-2.0), 597 + 6 064 frame, 4 301 mặt, 13 110 biển số; audit 50 frame + 24 crop lớn nhất: PASS.
8. **Silver label cho pool** (teacher = D1 + ft960, fusion WBF): luật VN cố định trước (pedestrian ≥ 50 % nằm trong xe
   hai bánh → rider: 1 885 box), box conf 0.10–ngưỡng → vùng **ignore**, ngưỡng theo lớp (người/xe máy 0.3, ô tô/tải/buýt
   0.4, khác 0.5). Silver v3: 6 064 frame, 46 859 nhãn, 79 837 vùng ignore (diện tích trung vị 1.6 % ảnh).

Ai gán nhãn: 2 thành viên duyệt **2 nửa không trùng nhau** của trang review → **không tính được Cohen's κ** cho object
(hạn chế, xem Q&A). κ đã báo cáo trước đây là LLM–người và chỉ cho lane.

Nguồn: `d4/human_pack_v1/summary.json`, `eval_review_v1/eval_union.jsonl`, `anon_audit_v1.json`, `silver_v3/summary.json`.

### 1.3 Thống kê và mất cân bằng (định lượng)

**BDD100K (train + val, theo box)** — car 815 717 (55.4 %), traffic sign 274 594 (18.6 %), traffic light 213 002
(14.5 %), pedestrian 104 611 (7.1 %), truck 34 216 (2.3 %), bus 13 269 (0.90 %), bicycle 8 217 (0.56 %), rider 5 166
(0.35 %), motorcycle 3 454 (0.23 %), train 151 (0.010 %).
Imbalance ratio (lớp nhiều nhất / ít nhất) **car:train = 5 402:1**; bỏ lớp train: **car:motorcycle = 236:1**,
car:rider = 158:1. *(Báo cáo cũ ghi "5 244×" — sai số học, cần sửa thành 5 402×.)*

**A73/dashcam nhãn người (597 frame, 5 123 box)** — car 1 983, traffic sign 1 039, rider 932, motorcycle 746, truck 171,
pedestrian 103, traffic light 71, bicycle 48, bus 30. IR **car:bus = 66:1**, car:bicycle = 41:1. Đặc thù VN:
xe máy + rider = 1 678 box (33 %) so với BDD chỉ 0.58 % → **dịch chuyển phân bố (domain shift)** là vấn đề chính.

| Split (A73/dashcam) | Frame | A73 / dashcam | Dùng để |
|---|---|---|---|
| Fold A (eval) | 298 | 191 / 107 | train ở run fold A, test ở run fold B |
| Fold B (eval) | 299 | 209 / 90 | train ở run fold B, test ở run fold A |
| Pool (silver) | 6 920 → 6 064 dùng | 6 585 / 335 | chỉ train |
| Embargo (niêm phong) | 850 | 749 / 101 | test cuối, chưa mở |

Hình: `charts/a73_class_dist.png` (phân bố lớp theo fold); BDD: Hình 5 báo cáo cũ.

### 1.4 Xử lý mất cân bằng (chỉ trên tập Train)

- **BDD — Repeat-Factor Sampling** (Gupta et al. 2019, LVIS), ngưỡng t = 0.2, trần 4: hệ số lặp motorcycle ×2.47,
  rider ×1.97, bicycle ×1.79, bus ×1.25 → 69 863 ảnh thành 78 904 dòng train (+12.9 %). Val giữ nguyên.
  *(Báo cáo cũ ghi rider ×2.15 — sai so với `rfs_info.json` 1.974.)*
- **A73 — oversample nhãn người ×10, silver ×2** trong danh sách train của từng run; fold test giữ nguyên phân bố gốc.
  Kiểm chéo: danh sách train của run fold B trên máy bạn có đúng **90 706 dòng** = 78 904 + 299×10 + 4 406×2.
- **Ignore-mask** (vùng teacher không chắc → tô màu trung bình ảnh): tránh dạy "vật thật = nền". Ablation ở 3.3 cho thấy
  đây là thành phần quan trọng nhất (+0.072 AP).
- Lý do chọn: lớp hiếm ở BDD là đúng các lớp quan trọng ở VN (xe máy, rider) → cần tăng tần suất lớp hiếm (RFS) thay
  vì cân bằng toàn cục; ở A73 dữ liệu người ít (597 frame) nên oversample có kiểm soát + silver có ignore-mask.

**Chống rò rỉ dữ liệu**: fold chia theo **33 nhóm session** (A73 theo session 20 phút, dashcam gộp VID cách nhau ≤ 5);
silver loại frame trong 60 s quanh frame eval/embargo (626 frame), loại VID/session kề fold test (4 280 frame không được
dùng cho run test fold đó), **bỏ hẳn 856 frame gần embargo**. Kiểm ảnh gần trùng bằng dHash 64-bit: BDD val↔train
565/10 000 cặp ≤ 4 bit, A73 eval↔silver 44/597 — **xem tận mắt 8 cặp: 0 cặp trùng thật** (hash 9×8 không phân biệt
được ảnh dashcam có mui xe cố định) → kết luận rò rỉ dựa trên thiết kế split, chưa có kiểm bằng embedding (hạn chế).
Nguồn: `charts/near_duplicates.json`, `silver_v3/summary.json`.

---

## Giai đoạn 2 — Baseline

### 2.1 Cấu hình (giống nhau cho mọi model)

| Mục | Giá trị |
|---|---|
| Phần cứng train | RTX 5060 Ti 16 GB (máy Quân); máy bạn (fold B D4) cũng RTX 5060 Ti |
| Framework | ultralytics 8.4.171, torch 2.11.0+cu128 |
| Khởi tạo | COCO-pretrained (yolov10s.pt / yolo11s.pt / yolov8s.pt) |
| Optimizer / lr | SGD, lr0 0.01, lrf 0.01, momentum 0.937, weight decay 5e-4, warmup 3 |
| Epochs / batch / imgsz | 50 (patience 10) / 16 / 640 |
| Augmentation | mosaic 1.0 (tắt 10 epoch cuối), HSV, translate 0.1, scale 0.5, fliplr 0.5 |
| Seed | 17, deterministic; YOLOv8s thêm seed 29 & 43: **0.2989 ± 0.0012** (n = 3) |
| Protocol | `object_rv2/common/protocol.json` (khoá, sha `79bcf993…`) |

Công bằng khi tune: cả 3 baseline dùng **cùng một recipe mặc định, không tune riêng model nào**; proposed method (D4)
cũng chỉ dùng recipe fine-tune cố định (lr0 0.002, 12 epoch) chốt từ trước, không quét siêu tham số trên tập test.

### 2.2 Paper và Thực nghiệm

| Model | Paper (COCO val2017, mAP50-95, 640) | Nhóm (BDD100K val, mAP50-95, 640) | Chênh |
|---|---|---|---|
| YOLOv10-N (Baseline 1) | 38.5 (Wang et al. 2024) | 24.6 | −13.9 điểm |
| YOLOv10s | 46.3 (paper) / 46.7 (Ultralytics docs) | 29.7 | −16.6 / −17.0 |
| YOLO11s | 47.0 (Ultralytics docs) | 29.6 | −17.4 |
| **YOLOv8s** (Baseline 2, được chọn) | 44.9 (Ultralytics docs) | **29.9 ± 0.1** (3 seed) | −15.0 |

### 2.3 Gap analysis (phân loại nguyên nhân)

| Nguyên nhân | Có bằng chứng? | Bằng chứng |
|---|---|---|
| (a) Domain gap: BDD khác COCO (vật nhỏ, cảnh đêm, mờ chuyển động, đông đúc) | **Có, gián tiếp** | Cả 3 họ model đều thấp hơn paper 15–17 điểm như nhau → nguyên nhân chung theo dữ liệu, không theo kiến trúc. Lớp hiếm (rider/motorcycle/bicycle) có AP thấp nhất (Hình 16 báo cáo cũ) |
| (b) Siêu tham số: 50 epoch so với 500 epoch của Ultralytics | Một phần | Recipe khoá; chưa thử train dài hơn (không đủ compute) — **suy đoán có cơ sở** |
| (c) Tiền xử lý / độ phân giải: ảnh 1280×720 thu về 640 làm vật nhỏ mất chi tiết | **Có, trực tiếp** | Cùng trọng số YOLOv8s, đánh giá ở 960 thay vì 640: 0.300 → 0.320 (+2.0 điểm) |
| (d) Pretrain / dữ liệu lớn hơn | Không phải nguyên nhân | Cả paper và nhóm đều khởi tạo từ COCO; nhóm không dùng thêm dữ liệu ngoài |

Kết quả thấp hơn paper nên không có dấu hiệu rò rỉ. Trường hợp kết quả **cao** bất thường duy nhất (BDD val của D1 ghi
0.2999 nhưng D4 đạt 0.333) đã được truy ra: 0.2999 là số của checkpoint khác đo ở imgsz 640 bị chép nhầm; đo lại D1 cùng
thiết lập = **0.3332** (khớp D4).

---

## Giai đoạn 3 — Proposed method (V1 → Vn)

### 3.1 Chuỗi phiên bản (lỗi quan sát → giả thuyết → thay đổi → kết quả)

| Ver | Lỗi quan sát ở bản trước | Giả thuyết | Thay đổi | Kết quả (đo ở đâu) |
|---|---|---|---|---|
| V1 | — | baseline | YOLOv8s @640 | BDD val 0.300 |
| V2 | vật nhỏ bị sót (rider/motorcycle AP thấp) | độ phân giải quá thấp cho vật nhỏ | suy luận @960 (cùng trọng số) | BDD 0.320 (+0.020) |
| V3 | train @640 nhưng chạy @960 | lệch tỉ lệ train/test | fine-tune @960 | BDD 0.331 |
| V4 = **D1** | lớp hiếm (rider, motorcycle) ít mẫu | mất cân bằng lớp | + RFS | BDD 0.332; A73 fold B AP 0.647 (0.660 + remap) |
| V5/V6 (D3/D3b) | ở VN: pedestrian precision 0.16–0.21, xe máy bị gọi bicycle | thiếu dữ liệu VN | fine-tune silver A73 (tự động) | **thất bại**: pedestrian sụp 121 → 10 dự đoán, sót vật (vật bị sót trong silver bị học thành nền) |
| Remap | 6/7 lỗi pedestrian là rider | rider bị gọi pedestrian khi ngồi trên xe | luật hậu xử lý (không train) | D1 AP +0.013, VRU recall 0.635 → 0.659 |
| V7 = **D4** | V5/V6: nhãn silver thiếu + sai lớp | cần nhãn người + vùng ignore cho box không chắc | nhãn người 597 frame + silver có ignore-mask, 2 fold theo session, 3 seed | **A73 fold B AP 0.694 ± 0.006**; − (D1+remap) = +0.035, CI [0.018, 0.051] |
| V7.1 = D4.1 | bicycle recall tụt 15/37 → 4/37 | luật silver bicycle→motorcycle xoá bicycle | silver bỏ luật đó (bicycle → ignore) | 0.695 ± 0.004; − D4 = +0.001, CI [−0.007, 0.008] → **giả thuyết sai** (kết quả âm) |
| D4.2 policy | sót ô tô nhỏ ở xa (< 25 px) | D4 vẫn thấy nhưng conf thấp hơn | ngưỡng car 0.15 (khác 0.25), áp cả D1 | fold B 0.715 vs D1.2 0.676 (tham khảo); **fold A (quyết định) −0.066, CI [−0.092, −0.039] → bác** |

Đề xuất V8 (Task 3, không train lại): tracker 2 tầng (box conf 0.10–0.25 chỉ nối track đã có, theo ByteTrack) —
hiện bị chặn vì protocol tracking truyền conf 0.25 vào `model.track`.

### 3.1b Kết luận 2 fold (luật quyết định chốt trước khi chạy)

Luật: chấp nhận D4 nếu mask-on − (D1 + remap) có CI 95 % > 0 ở **cả hai** fold test và BDD val ≥ D1 − 0.005.

| | Test fold A (6 run train fold B, máy thứ 2) | Test fold B (6 run train fold A, máy Quân) |
|---|---|---|
| D4 mask-on − (D1 + remap) | +0.001, CI [−0.023, 0.025] | +0.034, CI [0.016, 0.052] |
| D4 mask-on − D1 raw | +0.012, CI [−0.013, 0.037] | +0.047, CI [0.025, 0.068] |
| mask-on − mask-off | +0.061, CI [0.050, 0.072] | +0.072, CI [0.060, 0.084] |
| BDD guard | PASS (0.331–0.333 vs 0.3332) | PASS |
| Vật thêm từ duyệt unjudged | 123 | 167 |

**Kết luận: giả thuyết H-D4 bị bác theo luật** (fold A không có ý nghĩa thống kê). Lý do theo lớp (fold A, remap on):
rider 0.487 → 0.683, motorcycle 0.566 → 0.636, pedestrian 0.224 → 0.318 (VRU vẫn tăng ở cả 2 fold) nhưng
**car 0.838 → 0.764**; fold A có tỉ lệ car cao hơn (42 % so với 36 % số vật) và chỉ 248 xe máy (fold B 498) nên phần
lợi VRU không bù được phần mất ở car. Ignore-mask có lợi ở cả 2 fold (kết luận mạnh nhất). Hướng tiếp theo: sửa riêng lỗi
car (ngưỡng car / tracker 2 tầng) rồi quyết định lại — không train lại toàn bộ.

**D4.2 (ngưỡng car 0.15, lớp khác 0.25, áp cho cả D4 và D1; luật chốt trước: quyết theo fold A)**: duyệt thêm 299 box
conf thấp (146 frame; người duyệt xác nhận gần như toàn bộ là vật thật, 1 box ở rất xa không xác định được → loại khỏi
phép chấm) → fold A có thêm 421 vật trong ground truth. Kết quả: D1.2 0.683, D4.2 0.617 (3 seed),
**D4.2 − D1.2 = −0.066, CI [−0.092, −0.039] → bác**. D1 tìm được nhiều xe nhỏ ở xa (conf 0.15–0.25) mà D4 bỏ sót.
Quyết định: runtime giữ **D1 + remap**; kiến thức D4 (ignore-mask, cải thiện xe hai bánh/người) chuyển sang Task 3 với
điều kiện giữ được recall car. Nguồn: `charts/d42_compare_A.json`, `D:\FA26AI71_d4\eval_d42_A_final\scores`.
Nguồn: `D:\FA26AI71_d4\d4_decision_2fold_v1.json`, `eval_d4_final_A\scores`, `eval_d4_final_B\scores`.

### 3.2 Bảng so sánh Baseline 1 / Baseline 2 / Proposed

| Model | BDD val mAP50-95 (960) | A73 fold B AP | Ghi chú |
|---|---|---|---|
| Baseline 1 YOLOv10-N | — (0.246 @640) | — | không fine-tune VN |
| Baseline 2 YOLOv8s (V1) | 0.320 | — | |
| D1 (V4) | 0.3332 | 0.647 / 0.660 (remap) | |
| **D4.1 mask-on (V7.1)** | **0.3321 ± 0.0005** (3 seed) | **0.695 ± 0.004** | guard BDD ≥ D1 − 0.005: PASS |

### 3.3 Ablation (fold B test, trung bình 3 seed, paired bootstrap 2 000 lần theo frame)

| Thành phần | AP | Δ | 95 % CI |
|---|---|---|---|
| D1 | 0.647 | — | — |
| + remap (không train) | 0.660 | +0.013 | — |
| + dữ liệu VN, **không** ignore-mask | 0.622 | −0.038 so với D1+remap | [−0.062, −0.016] |
| + ignore-mask (= D4) | 0.694 | **+0.072 so với không mask** | [0.060, 0.084] |
| + bicycle policy (= D4.1) | 0.695 | +0.001 so với D4 | [−0.007, 0.008] |
| + ngưỡng car 0.15 | 0.714 | +0.019 | (chưa bootstrap) |
| Chỉ nhãn người (H-only, bỏ silver, 3 seed) | 0.694 | +0.0005 so với D4 | [−0.010, 0.011] → silver **không** đóng góp thêm; lợi ích đến từ nhãn người |

Hình: `charts/a73_versions_ci.png` (AP từng biến thể, thanh sai số = std giữa seed).

### 3.4 Theo lớp và theo nguồn (AP định nghĩa đúng: recall trên tổng số vật thật của lớp)

| Lớp | D1 + remap | D4.1 | | Nguồn | D1 + remap | D4.1 |
|---|---|---|---|---|---|---|
| rider | 0.529 | **0.725** | | A73 | 0.685 | 0.713 |
| motorcycle | 0.545 | **0.659** | | dashcam | 0.554 | 0.616 |
| pedestrian | 0.218 | 0.275 | | | | |
| car | **0.854** | 0.788 | | | | |
| truck | 0.625 | 0.602 | | | | |
| bicycle | 0.022 | 0.085 | | | | |

Ma trận nhầm lẫn: `charts/cm_D1.png`, `charts/cm_D41_s17.png` (D4.1 s29/s43 cùng thư mục).
Đường cong loss/metric: `results.csv` từng run (`runs_foldA*/<job>/results.csv`) + Hình 17 báo cáo cũ (BDD).

### 3.5 Failure cases — phân nhóm (fold B, conf ≥ 0.25, toàn bộ box, không chọn tay)

| Nhóm lỗi | D1 | D4.1 (3 seed) |
|---|---|---|
| FP: sai lớp | 39 % (288) | 24–25 % |
| FP: nền (không có vật) | 33 % | 34–35 % |
| FP: box trùng một vật | 22 % | 28–30 % |
| FP: box lệch (IoU 0.1–0.5) | 6 % | 13 % |
| FN: lớp car | 20 % | 31–33 % |
| FN: rider / motorcycle | 27 % / 23 % | 16–17 % / 12–14 % |
| FN: box < 25 px | 17 % | 35–37 % |

Diễn giải: D4 giảm mạnh lỗi **sai lớp ở xe hai bánh** (đúng mục tiêu), đổi lại **sót ô tô nhỏ ở xa** (phần lớn vẫn được
phát hiện ở conf 0.10–0.25: recall < 25 px 0.70 → 0.91 khi hạ ngưỡng) và gọi khoảng một nửa xe đạp là xe máy (VN:
xe máy : xe đạp ≈ 14:1). Ghi chú: ground truth ở bảng này là pool người duyệt (chưa gồm 167 vật thêm từ D4) nên hơi có
lợi cho D1. Nguồn: `charts/object_failures.json`, `confusion_b.py`.

### 3.6 Hai nghiên cứu phụ (quyết định thiết kế)

- **E1 — xe tải và container gộp hay tách?** Chỉ "khoảng cách theo kích thước" phụ thuộc lớp. nuScenes: xe tải thùng
  cao 2.80 m, rơ-moóc/container 3.85 m; dùng prior gộp làm khoảng cách container lệch +33 %, tách còn +4 %. CARLA:
  tách theo nhãn đúng giảm sai số ở cả 2 nhóm (container 0.31 → 0.16), nhưng head phân loại xe tải hiện chỉ đúng
  31–50 % nên tách thực tế làm xe thùng tệ hơn → **giữ gộp**; TTC theo scale không bị ảnh hưởng.
- **E2 — đánh đổi của D4 có rơi vào tầm cảnh báo không?** Theo TT 38/2024 (tốc độ tối đa, khoảng cách an toàn):
  cần thấy xe đứng yên từ ~56 m ở 60 km/h và ~86–102 m ở 80–90 km/h (= ô tô 19–22 px trên A73, fy 1278).
  KITTI (khoảng cách 3D thật): D4.1 = D1 ở mọi khoảng cách tới 80 m (chênh ±0.01). CARLA: như nhau ≤ 60 m.
  → **không train D4.2**; xử lý xe xa bằng ngưỡng/tracker. Hình: `charts/range_recall_kitti.png`, `charts/carconf_tradeoff.png`.

### 3.7 Đánh giá khả thi

| Chỉ số | Giá trị | Phần cứng / ghi chú |
|---|---|---|
| Kiến trúc | YOLOv8s (D4 = cùng đồ thị, chỉ khác trọng số) | 11.14 M tham số, 22.5 MB (.pt) |
| Latency @960 TensorRT FP16 | 6.3 / 7.7 ms (p50/p95) | RTX 4060 laptop, đạt cổng 12 ms |
| Latency @960 PyTorch | 8.7 / 17.2 ms | RTX 4060 laptop, không đạt |
| Toàn pipeline 1080p | 17.9 fps (4060 TRT, FAIL 30 fps) / 29.2 fps (5060 Ti TRT) | lane + object + depth |
| Phone (int8 @320) | 11.5 MB, BDD mAP50-95 0.142 | Galaxy A73 |
| Train D4 1 run | 3.9–4.4 h | RTX 5060 Ti |

Đo lại với trọng số D4.1 trên RTX 5060 Ti @960: TensorRT FP16 **3.8 / 5.8 ms** (p50/p95), PyTorch 5.9 / 6.5 ms; mAP50-95 engine 0.3330 so với .pt 0.3328 (Δ +0.0002). Nguồn: `D:\FA26AI71_d4\latency_d41\trt_report.json`.

---

## Câu hỏi phản biện dự kiến — trả lời

**GĐ1**
- *Bao nhiêu mẫu offline?* 8 367 frame tự thu (A73 7 734 + dashcam 633); gán nhãn người 597 frame / 5 123 box;
  niêm phong 850 frame. Public: BDD100K 79 863 ảnh.
- *Mất cân bằng định lượng?* BDD car:train 5 402:1, car:motorcycle 236:1; A73 car:bus 66:1, car:bicycle 41:1.
- *Chia trước hay sau oversampling?* **Chia trước** (fold theo session), RFS và oversample chỉ áp dụng trên danh sách
  train của từng run; BDD val và fold test giữ nguyên phân bố gốc.
- *Kiểm trùng lặp?* Có kiểm dHash, nhưng phương pháp quá thô với ảnh dashcam (8/8 cặp nghi vấn là cảnh khác); rò rỉ được
  chặn bằng thiết kế (session-disjoint, guard 60 s, loại VID kề fold test, bỏ 856 frame gần embargo).
- *Ai gán nhãn, κ?* 2 thành viên duyệt 2 nửa khác nhau → **chưa có κ** cho object. Sẽ làm ở Task 3: cả 2 người duyệt mù
  cùng 100 frame và tính Cohen's κ trên verdict.
- *Vì sao RFS / ignore-mask?* Lớp hiếm ở BDD là đúng lớp phổ biến ở VN; ignore-mask vì teacher không chắc ở vật nhỏ/xa —
  ablation chứng minh: bỏ mask mất 0.072 AP.

**GĐ2**
- *Thấp hơn paper bao nhiêu?* 14.9–17.4 điểm mAP50-95 (BDD so với COCO).
- *Nguyên nhân?* (a) domain — đồng đều 3 họ model; (c) độ phân giải — có thí nghiệm +2.0 điểm; (b) epoch — suy đoán;
  (d) không phải nguyên nhân.
- *Mấy seed?* Baseline YOLOv8s 3 seed: 0.2989 ± 0.0012. D4: 3 seed (17/29/43),
  std AP A73 0.004–0.007, std BDD 0.0005.
- *Tune công bằng?* Cùng 1 recipe cho mọi baseline, không tune trên test.
- *Cao hơn paper?* Không. Trường hợp D4 BDD 0.333 > D1 0.300 đã được kiểm và hoá ra do số D1 cũ chép nhầm.

**GĐ3**
- *V1 có cải thiện?* Có ở fold B (+0.034, CI [0.016, 0.052]) nhưng **không** ở fold A (+0.001, CI [−0.023, 0.025]) →
  theo luật chốt trước, D4 **chưa được chấp nhận**. Cải thiện ổn định ở xe hai bánh/người (cả 2 fold) và ignore-mask
  (+0.06/+0.07, cả 2 fold); car giảm 0.07 là nguyên nhân chính. Nhóm báo cáo trung thực đây là kết quả âm một phần.
- *V2 sửa lỗi nào?* Mỗi bản trong bảng 3.1 có lỗi → giả thuyết → thay đổi → kết quả; D4.1 là giả thuyết **sai**
  (ghi nhận kết quả âm).
- *Ablation?* Bảng 3.3: ignore-mask quan trọng nhất (+0.072); bicycle policy ~0; remap +0.013 cho D1, ~0 cho D4.
- *Failure case ngẫu nhiên hay chọn?* Thống kê trên **toàn bộ** box fold B (bảng 3.5), không chọn tay.
- *Khả thi dựa trên gì?* Latency đo thực tế trên RTX 4060 (TRT 6.3/7.7 ms), model 22.5 MB; phone int8 11.5 MB.

**Hạng mục khó nhất**: cải thiện D4 không lặp lại ở fold A (car bị giảm); κ giữa 2 người cho object;
toàn pipeline 1080p chưa đạt 30 fps trên 4060.

---

## Bảng tự đánh giá Task 2 (phần Object)

| Hạng mục | Tình trạng | Bằng chứng |
|---|---|---|
| Bảng thống kê nguồn dữ liệu | Xong | mục 1.1 |
| Quy trình làm sạch và gán nhãn | Xong (thiếu κ) | mục 1.2, `human_pack_v1/summary.json` |
| Phân tích mất cân bằng (định lượng) | Xong | mục 1.3, `charts/a73_class_dist.png` |
| Xử lý mất cân bằng, biểu đồ trước/sau | Xong | mục 1.4, Hình 7a báo cáo cũ (RFS) |
| Baseline 1 chạy xong | Xong | YOLOv10-N 0.246 |
| Baseline 2 chạy xong | Xong (3 seed) | YOLOv8s 0.2989 ± 0.0012; `results_seeds/` |
| Bảng Paper vs Thực nghiệm | Xong | mục 2.2 |
| Gap Analysis | Xong | mục 2.3 |
| Proposed V1 chạy xong | Xong | D4, `eval_d4_final_B/d4_decision_v1.json` |
| Failure case analysis | Xong | mục 3.5, `charts/object_failures.json` |
| V2 (và các bản tiếp theo) | Xong (D4.1, policy) | mục 3.1 |
| Bảng ablation tổng hợp | Xong | mục 3.3, `charts/r9_compare_B.json` |
| Đánh giá latency/model size | Xong | mục 3.7, `latency_d41/trt_report.json` |
| Kết luận 2 fold | Xong — H-D4 bị bác (fold A không ý nghĩa) | mục 3.1b, `d4_decision_2fold_v1.json` |

## Cần sửa trong báo cáo chung (Task2_Report_FA26AI71.docx)
1. Imbalance BDD "5 244×" → **5 402×** (815 717 / 151).
2. RFS rider ×2.15 → **×1.97** (`rfs_info.json`).
3. PC vs phone mAP: văn bản −58 %, chú thích Hình 29 "~55 %" → thống nhất (0.337 → 0.142 = −57.9 %).
4. Bảng 22: 0.6032 là mAP50, không phải mAP50-95 — ghi rõ.
5. BDD val vừa chọn vừa báo cáo (N19): bổ sung kết quả A73 fold test độc lập + kế hoạch test embargo.
6. Thêm mục đạo đức/riêng tư (M13): làm mờ EgoBlur trước khi chia sẻ, giấy phép BDD, NĐ 13/2023.
