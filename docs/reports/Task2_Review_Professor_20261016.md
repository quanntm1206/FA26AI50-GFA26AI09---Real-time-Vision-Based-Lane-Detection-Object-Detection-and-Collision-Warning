# Phản biện báo cáo Task 2 (vai giáo sư ML, mức rất gắt) — 16/10/2026

Báo cáo được review: `Task2_Report_FA26AI71.pdf`, 35 trang, commit 89eb0be.
Reviewer: subagent đóng vai giáo sư ML/CV, dùng skill `ml-cpv-research`, chấm theo chuẩn hội đồng đồ án ĐH.
Kiểm chứng: Claude tự đối chiếu mọi lỗi Critical/Major với JSON, protocol và summary gốc. Cột "Kiểm chứng" ghi kết quả.

## 1. Verdict

**Đạt có điều kiện — 5,0/10.**

| Tiêu chí | Điểm |
|---|---|
| Phương pháp thực nghiệm | 4,5 |
| Baseline & so sánh | 5,0 |
| Claim & kết luận | 4,0 |
| Trình bày | 6,0 |

Dữ liệu và kỹ thuật đủ cho capstone. Nhiều kết luận chính vượt quá bằng chứng.
Phải sửa các mục Critical trước khi bảo vệ.

## 2. Lỗi đã kiểm chứng

| ID | Mức | Mục | Vấn đề | Kiểm chứng | Sửa |
|---|---|---|---|---|---|
| C1 | Critical | §5.6, Bảng 24–25 | Protocol lane events ghi `one_shot: test evaluated once`, nhưng test bị chấm 3 lần (trước sửa → sau relabel → final), cộng thêm test_v2. Chỉ nhãn **bất đồng** với detector được duyệt lại, nhãn đồng thuận chỉ kiểm 3 window. Kiểu sửa này chỉ làm điểm tăng (G3 0,94 FAIL → PASS). Recall đo trên tập ứng viên có chứa event của detector. | ✅ Xác nhận (`lane_events_protocol_v1.json`, `summary.md`) | Văn bản: con số chính phải là lần chấm khoá trước (G3 0,94 → FAIL theo protocol); các lần sau ghi "post-hoc". Thí nghiệm: tập test A73 mới, người gán mù, không lấy ứng viên từ detector. |
| C3 | Critical | Tên đề tài, Tóm tắt, §3.5, §4.1 | "Collision Warning" nhưng không có số nào về TTC/FCW (lỗi TTC, tỉ lệ cảnh báo đúng/sai, lead-time). Fusion làm khoảng cách **kém** hơn size cue một mình (AbsRel 0,140 so với 0,105), nhưng vẫn được deploy. | ✅ Xác nhận (bảng Kết quả chính in fused 0,140 / size 0,105) | Văn bản: đổi cách nói thành "khung cảnh báo, chưa kiểm định"; giải thích vì sao fusion kém hơn, hoặc tắt ground cue. Thí nghiệm: đánh giá TTC/FCW có GT trên CARLA hoặc KITTI. |
| C4 | Critical | Tóm tắt, §4.1 | Câu "Real-time 10 FPS trên KITTI" đứng đầu, nhưng KITTI vốn chỉ 10 Hz. Ở 30 fps trên máy FINAL, INT-01 FAIL (17,9 fps); điện thoại chạy 2,6 fps. | ✅ Xác nhận | Văn bản: Tóm tắt nói thẳng "chưa đạt real-time 30 fps trên máy đích và trên phone; chỉ theo kịp 10 Hz (PROVISIONAL)". |
| C2→M | Major (hạ từ Critical) | Tóm tắt, Hình 12, §4.1 | "6/7 map" gộp 3 phiên bản model crossing (FT1r2, FT1r3a, FT1r4). Town07 = 0,821 (FT1r3a) chưa được chấm lại bằng model cuối. | ⚠️ Xác nhận một phần. Subagent nói "model cuối chỉ chấm Town13" là **sai**: FT1r4 đạt ≥0,90 trên cả 5/5 map nó được chấm (Town15 0,982 · Town12 0,945 · Town11 0,989 · Town13 0,979 · Town13x 0,962). C7/C13 là model marking, không phải crossing. | Văn bản: ghi "model cuối FT1r4: 5/5 map chưa thấy ≥0,90; Town03/07 là dev của các vòng trước". Tuỳ chọn: chấm FT1r4 trên Town07 và Town03. |
| M1 | Major | §3.1 H3b | Ý tưởng đổi τ có sau khi thấy test thiếu 0,004. Cận dưới CI 0,947 < 0,95; P(≥0,95) = 0,83. Protocol H3 nói "không đạt thì giữ C14", nhưng app vẫn dùng C16. | ✅ Xác nhận (`decision_h3b_v1.json`, `protocol_note` trong `decision_h3_v1.json`) | Văn bản: H3b ghi là phân tích độ nhạy post-hoc, không phải GO. Ghi rõ việc lệch protocol khi deploy C16. |
| M2 | Major | §3.1 H3 v2 | Chỉ chấm trên 340/597 ảnh có hình học ego (survivor bias). CI bootstrap theo biên, bỏ qua tương quan giữa các frame. Lớp mixed n = 1 và sai. | ✅ Xác nhận (`lane_path_coverage 340/597`, `mixed n 1 acc 0`) | Văn bản: báo coverage trên 597 ảnh; bootstrap theo clip. Thí nghiệm: gán nhãn mù một tập con. |
| M3 | Major | §3.3, Hình 22 | Test KITTI được chấm 2 cấu hình (≥24 px và ≥48 px). Cùng tập test có `b_pixel_ens` AbsRel **0,0558**, tốt hơn B-shape 0,0709, nhưng bị bỏ khỏi báo cáo. Vì vậy caption "B-shape tốt nhất" sai. | ✅ Xác nhận (`eval_p_day_final_test`) | Văn bản: báo mọi phương pháp đã chấm trên test và lý do loại b_pixel; ghi số lần mở test. Cần Khang xác nhận. |
| M4 | Major | Bảng 17/19 | RT-01 đo ở @640, trong khi hệ thống deploy @960. Engine @960 trên 4060 chưa có parity mAP và chưa đo latency đơn lẻ. | ✅ Xác nhận | Thí nghiệm: RT-01 @960 trên 4060 cùng parity (sửa đường dẫn subset của trt_export). Nếu chưa làm thì ghi "chưa đo cho cấu hình deploy". |
| M5 | Major | Hình 19, Bảng 5 | "100% motorcycle" không có GT. Model D3 không bao giờ xuất bicycle (0) và pedestrian giảm 121 → 10: đây là sụp lớp, nguy hiểm cho người đi bộ. | ✅ Xác nhận (`vn_proxy_eval_v2.json`) | Văn bản: đổi tên thành "tỉ lệ dự đoán" và báo số pedestrian/bicycle. Đánh giá thật cần nhãn A73 (đang chờ JSON cuối tuần). |
| M6 | Major | Hình 30, Bảng 23 | "Độ chính xác gần như giữ nguyên" vì đem int8 phone so với int8 PC. Detector trên phone chỉ đạt mAP50-95 **0,142** (PC deploy 0,320), recall 0,40 ở conf 0,3. | ✅ Xác nhận (`int8_accuracy_parity.json`) | Văn bản: so với cấu hình PC deploy thật; ghi "phone mất ~55% mAP50-95". |
| M7 | Major | Bảng 27 | Tỉ số ×1,58 tính trong lúc fp32 tự trôi 84 → 133 ms giữa hai lần đo. CPU x86 không phải proxy tốt cho ARM. | ✅ Xác nhận (chính báo cáo đã ghi chú) | Thí nghiệm: đo xen kẽ fp32/int8 nhiều lượt trong cùng phiên, có CI; đo thật trên A73. |
| M8 | Major | Bảng 7 | Chọn YOLOv8s hơn v10s/11s nhờ chênh 0,003 mAP với 1 seed. Tracker chọn nhờ 0,873 so với 0,861. Không có kiểm định nào. | Subagent đối chiếu số, khớp | Văn bản: ghi "không phân biệt được với 1 seed". Thí nghiệm: bootstrap theo ảnh trên kết quả val đã có (rẻ). |
| M9 | Major | Bảng 4 | Rater A trong κ là Claude (LLM), không phải người. Không có κ người–người. | ✅ Xác nhận | Văn bản: đổi tên thành "đồng thuận LLM–người". Thí nghiệm nhỏ: 2 thành viên gán mù ≥100 mẫu. |
| M10 | Major | §5.3–5.4 | Ngưỡng gate do nhóm tự đặt, không dẫn chuẩn (ISO 17361 LDW, ISO 15623 FCW). Báo động sai ≈32/h nhưng vẫn PASS. | Subagent đối chiếu | Văn bản: biện minh ngưỡng; đưa tỉ lệ báo động sai/giờ thành chỉ số chính. |
| M11 | Major | §4.1 | "Tái lập sát paper ±1 điểm" thật ra chỉ 4/5 model có paper (LSTR −14,3). Object so COCO với BDD. | Subagent đối chiếu Bảng 9 | Văn bản: ghi "4/5". |
| M12 | Major | Hình 13 | Độ đúng màu vạch 0,772 không được báo. Mixed n = 1. | Subagent đối chiếu | Văn bản: báo độ đúng màu, hoặc rút màu khỏi scope. |
| M13 | Major | thiếu | Không có mục đạo đức/riêng tư: biển số, mặt người, ảnh gửi LLM gán nhãn, license BDD. | Đúng: báo cáo không có mục này | Văn bản: thêm mục Ethics/Privacy. |

**Lỗi Minor** (đều sửa văn bản; đã xác nhận m1, m2):
- m1: Bảng 25 ghi dòng "test_v2" là G4 0,986, nhưng test_v2 thật là 1,000.
- m2: báo cáo nói "11 phiên test" nhưng `per_session` chỉ có 10.
- m3: số tham số lẫn fused và unfused (7,22 so với 8,07 M).
- m4: hai số DisNet thuộc hai split khác nhau mà không ghi chú.
- m5: TRT 5,9 → 3,8 ms là đo trên 5060 Ti @960; cần ghi rõ máy và imgsz.
- m6: dấu thập phân "," và "." lẫn lộn; câu trộn Việt–Anh.
- m7: Chương IV (kết luận) đứng trước Chương V (kết quả).
- m8: Hình 15/29 chữ quá nhỏ; Hình 14 không ghi seed.
- m9: thiếu trích dẫn Metric3D v2, ONNX Runtime, TensorRT, ISO.
- m10: kế hoạch Task 3 không có owner, mốc thời gian, tiêu chí nghiệm thu.
- m11: classifier chỉ có số trên val.

## 3. Câu hỏi hội đồng dễ hỏi

Subagent đưa 15 câu. Ba câu nặng nhất:
1. "Test chấm một lần" mà thực tế chấm 4 lần: con số trước khi sửa là bao nhiêu?
2. Hệ thống tên "Collision Warning" thì lỗi TTC là bao nhiêu, và vì sao fusion kém hơn size cue?
3. `b_pixel_ens` tốt hơn B-shape trên test, sao lại bị bỏ?

Các câu còn lại xoay quanh: H3b đổi τ, κ với LLM, sụp lớp motorcycle, RT-01 @640, int8 proxy, 1 seed, báo động sai/giờ, đóng góp mới là gì, quyền riêng tư.

## 4. Điểm mạnh (theo reviewer)

- Mọi số liệu truy vết được về file nguồn: 20/23 nhóm số khớp JSON, 3 nhóm lệch (m1, m2, m3).
- Tái lập 6 baseline lane bằng evaluator chính thức.
- Công khai cả kết quả âm (H3 NO-GO, int8 sụp, INT-01 FAIL).
- Depth chia train/test theo ngày; int8 chọn trên val rồi mới chấm test.
- Prototype chạy end-to-end trên cả PC và điện thoại.

## 5. Kế hoạch sửa đề xuất (chờ duyệt)

| Ưu tiên | Việc | Lỗi | Loại | Công sức |
|---|---|---|---|---|
| P0 | Viết lại Tóm tắt và §4.1: bỏ overclaim real-time/collision warning/6-of-7; nêu rõ FAIL/PROVISIONAL | C3, C4, C2, M11 | văn bản | ~1 h |
| P0 | Lane events: con số chính lấy lần chấm khoá trước (G3 FAIL), các lần sau ghi post-hoc; sửa m1, m2 | C1, m1, m2 | văn bản | ~45 ph |
| P0 | Đổi H3b thành phân tích post-hoc; báo coverage H3 v2 trên 597 ảnh; ghi lệch protocol khi deploy C16 | M1, M2 | văn bản | ~45 ph |
| P0 | Depth: báo đủ các phương pháp đã chấm trên test và số lần mở test (hỏi Khang lý do loại b_pixel) | M3 | văn bản + Khang | ~30 ph |
| P0 | Đổi "% motorcycle" thành "tỉ lệ dự đoán", báo pedestrian/bicycle; ghi phone mất 55% mAP; κ đổi thành LLM–người | M5, M6, M9 | văn bản | ~45 ph |
| P0 | Thêm mục Ethics/Privacy và mục Hạn chế tổng hợp; biện minh ngưỡng gate, báo false-alarm/giờ | M13, M10 | văn bản | ~1 h |
| P1 | Bootstrap theo ảnh cho chọn detector (dùng prediction val đã có) và bootstrap theo clip cho H3 v2 | M8, M2 | thí nghiệm rẻ | ~1–2 h |
| P1 | RT-01 @960 trên 4060 + parity (sửa path subset của trt_export) | M4 | thí nghiệm | ~1 h |
| P1 | Đo int8 xen kẽ cùng phiên có CI; chấm FT1r4 trên Town07/Town03 | M7, C2 | thí nghiệm | ~2 h |
| P2 | Sửa Minor m3–m11, cấu trúc chương, hình, trích dẫn | m3–m11 | văn bản | ~2 h |
| P2 (Task 3) | Đánh giá TTC/FCW có GT; tập A73 gán mù cho lane events; κ người–người; đo trên A73 | C3, C1, M9, M7 | thí nghiệm lớn | Task 3 |
