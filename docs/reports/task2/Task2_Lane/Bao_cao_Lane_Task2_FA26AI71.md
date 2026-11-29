# Báo cáo Task 2 — Phần Lane (phát hiện làn, loại vạch, cán/đổi làn)

Đề tài: FA26AI71 — Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance

Phần: Lane — người thực hiện: Nguyễn Trần Minh Quân

Ngày chốt số liệu: 25/10/2026 (test CULane của UFLD seed 29/43 chấm ngày 25/10). Báo cáo trả lời lần lượt checklist "Kiểm tra khối lượng Task 2 trước Review lần 2" (giai đoạn 1–3, câu hỏi phản biện ở Phụ lục A, bảng tự đánh giá ở Phụ lục B).

Mọi số liệu lấy từ file kết quả (nguồn ghi dưới mỗi bảng/hình, danh sách đầy đủ ở Phụ lục C). Biểu đồ vẽ bằng script từ dữ liệu, nằm trong thư mục lane_charts/ đi kèm (file .png + script .py + dữ liệu .json).

## Tóm tắt

Phần Lane gồm 3 bài toán nối tiếp nhau trong pipeline cảnh báo:

1. **Phát hiện biên làn** trên ảnh (CULane): chọn CLRNet-R18.
2. **Phân loại loại vạch** của 2 biên làn ego (liền / đứt, đơn / đôi): mô hình C16 do nhóm xây dựng.
3. **Phát hiện cán vạch và đổi làn**: chiếu biên làn xuống mặt đường bằng camera profile, theo dõi biên theo thời gian, báo LANE_CHANGE (qua vạch đứt) hoặc VIOLATION_SOLID (qua vạch liền).

Kết quả chính:

| Hạng mục | Kết quả | Trạng thái |
|---|---|---|
| Baseline 1 UFLD-R18, CULane test | F1 69.44 ± 0.10 (3 seed; paper 68.40) | tái lập (+1.04) |
| Baseline 2 LaneATT-R18, CULane test | F1 74.95 ± 0.39 (3 seed; paper 75.13) | tái lập (−0.18) |
| V1 CLRNet-R18, CULane test | F1 79.14 ± 0.23 (3 seed; paper 79.58) | chọn (tốt nhất, 8.5 ms) |
| Loại vạch C16, BDD100K test khoá (7.209 biên trên 3.637 ảnh có hình học làn ego) | độ đúng liền/đứt trên biên được phủ 0.946, coverage 0.979; tính cả UNKNOWN là lỗi: 0.927 | NO-GO (gate 0.95, thiếu 0.004) |
| Loại vạch C16b, tập mới A73 (1 tuyến quốc lộ, nhãn người duyệt) | 640/646 biên được phủ = 0.991 (CI95 theo frame 0.983–0.997, theo 10 phiên 0.983–1.000); 100 biên ẩn gợi ý: 99/100. Chỉ tính trên 340/597 frame có làn ego: coverage cả chuỗi 0.54 biên | GO có điều kiện (frame có làn ego), theo gate khoá trước khi chấm trong h3v2_protocol_v1.json: độ đúng ≥ 0.95 trên ≥ 600 biên chấm được, coverage ≥ 0.90. Theo nguồn: điện thoại ban ngày n = 531 biên, 0.994; dashcam ban đêm n = 110, 0.973; hoàng hôn n = 8 (quá ít) |
| Cán vạch CARLA: 3 map chưa thấy (Town12, Town11, Town13) + route mới trên Town13 (Town13x); Town15 đã dùng khi thiết kế nên không tính là unseen | F1 0.945–0.989 (ngưỡng 0.90) | F1 theo frame PASS theo điểm ước lượng (Town12 CI95 0.834–0.993 chứa ngưỡng). **Theo sự kiện: Town13 0.727 và Town13x 0.881 dưới ngưỡng** (báo thừa khi áp sát vạch). Town07 (map cũ) 0.817 FAIL |
| Đổi làn A73, 11 phiên test (nhãn silver) | lần chấm theo protocol: G3 0.94 FAIL; sau 3 thay đổi post-hoc: recall 0.986 (63/70 sự kiện chỉ có trong window do detector đề xuất; recall độc lập 7/7, CI95 0.65–1.00), precision 0.852 (CI95 0.76–0.91, chứa ngưỡng 0.80) | Post-hoc, chưa chứng minh |
| Parity điện thoại ↔ PC (G5) | loại vạch 0.991/0.992, event 1.00 | PASS sau sửa lỗi 76a4993 |
| Khả thi PC (RTX 5060 Ti / RTX 4060) | lane + loại vạch: tổng p95 stage 53.35 ms bản tối ưu (bản tham chiếu 80.53 ms FAIL); trên RTX 4060 cả pipeline 14–18 fps | đạt gate 66 ms của nhóm trên 5060 Ti; **chưa real-time trên máy đích 4060** (INT-01 FAIL) |
| Khả thi điện thoại (A73) | CLRNet fp32 p50 378–423 ms (~2.4–2.6 fps); int8 đo được p50 273 ms (~3.7 fps) | chưa real-time |

Kết luận ngắn: phát hiện làn tái lập đúng paper (3 seed trên test: chênh −0.44 đến +1.04 điểm). Loại vạch đạt trên tập A73 (1 tuyến quốc lộ) nhưng chưa đạt gate trên BDD. Cán vạch đạt trên mô phỏng theo F1 frame (trừ Town07), nhưng tính theo sự kiện thì Town13/Town13x dưới ngưỡng do báo thừa khi xe áp sát vạch. Đổi làn trên đường thật mới có nhãn silver và kết quả PASS là post-hoc, cần tập test mới gán nhãn mù để khẳng định. Phần khó nhất hiện nay là ground truth đổi làn trên đường thật và tốc độ trên điện thoại.

## 1. Dữ liệu (Giai đoạn 1)

### 1.1 Nguồn dữ liệu

Bảng 1. Nguồn dữ liệu của phần Lane (online + offline).

| Nguồn | Loại | Số mẫu dùng | Định dạng | Dung lượng | Trường dữ liệu | Giấy phép |
|---|---|---|---|---|---|---|
| CULane (xingangpan.github.io/projects/CULane.html) | Online | 133.235 ảnh: train 88.880 / val 9.675 / test 34.680 | JPG 1640×590 + .lines.txt | ~44.5 GB | toạ độ điểm của tối đa 4 làn; nhãn scenario (9 nhóm) cho test | nghiên cứu phi thương mại |
| BDD100K (bdd-data.berkeley.edu) | Online | 69.863 ảnh (file train của BDD) có nhãn lane, chia theo chỉ số ảnh: calibration 1–1.500; train 1.501–60.000 (58.500 ảnh); test khoá 60.001–69.863 (9.863 ảnh, trong đó 3.637 ảnh dựng được làn ego → 7.209 biên) | JPG 1280×720 + JSON polyline | ~5.3 GB ảnh | polyline lane + thuộc tính: loại (solid/dashed), số vạch (single/double), màu | BDD100K License Agreement, chỉ nghiên cứu phi thương mại (doc.bdd100k.com/license.html) |
| CARLA 0.9.16 (carla.org) | Online (tự sinh) | 8 map; route train + 7 map test one-shot | render RGB + semantic + OpenDRIVE | — | oracle cán vạch, loại vạch từ OpenDRIVE | code MIT, assets CC-BY (carla.readthedocs.io, mục License) |
| A73 + dashcam (tự thu, 04/10/2026) | **Offline** | điện thoại 15 clip / 259 phút; dashcam 201 clip / 161 phút. Lane dùng: 597 frame (H3 v2) + 15 phiên (tổng 259 phút, trung bình ~17 phút/phiên) ở 10 fps (đổi làn) | MP4 1920×1080 ~30 fps + GPS/IMU CSV | 33.5 + 29.0 GB | video, GPS (tốc độ, hướng), IMU, camera profile từng phiên | dữ liệu riêng của nhóm, không công bố |

Nguồn số liệu: integrity_v1.json, a73_clips_v1.json, train_20001_60000_f800.npz.meta.json, test_60001_69863_f800.npz.meta.json.

Dữ liệu offline: ngày 04/10/2026 nhóm gắn Samsung Galaxy A73 sau kính lái và một dashcam, chạy tuyến TP.HCM – Vũng Tàu khứ hồi, cả ngày lẫn đêm (lane_charts/t2_f_a73.png). Dữ liệu offline **không dùng để train** bất kỳ model lane nào; chỉ dùng để kiểm tra (test) trên miền Việt Nam.

### 1.2 Làm sạch và gán nhãn

Quy trình làm sạch (lane_charts/t2_b_flow.png):

1. Đối chiếu list ↔ ảnh ↔ nhãn của CULane: thiếu 0/133.235 (integrity_v1.json).
2. BDD: chỉ giữ biên có thể dựng hình học làn ego (cổng lọc, có đếm từng bước).
   - Phần train mới lấy thêm (ảnh 20.001–60.000, 40.000 ảnh): 14.650 ảnh có hình học hợp lệ, 15.965 ảnh không dựng được làn ego, 9.385 ảnh không có nhãn lane; 251 biên "đứt đôi" bị loại vì quá hiếm và không có lớp tương ứng trên đường Việt Nam. Phần train 1.501–20.000 dùng lại tập của C14, lọc cùng quy tắc.
   - Test khoá (9.863 ảnh): còn 3.637 ảnh hợp lệ → 7.209 biên (65 biên "đứt đôi" bị loại).
   - Hệ quả: tập test BDD chỉ đại diện cho ảnh **mà hình học làn ego dựng được**. Đây là đúng điều kiện bộ phân loại hoạt động trong pipeline (không có làn ego thì không phân loại), nhưng không phải toàn bộ ảnh đường thực tế.
3. Kiểm trùng lặp giữa các split: xem mục 1.2.1.
4. Chuẩn hoá: cắt dải ảnh dọc biên làn (strip 101 dòng), chuẩn hoá theo chiều sâu f = 800·W/1280.

Công cụ và tiêu chí gán nhãn:

| Dữ liệu | Ai gán | Công cụ | Tiêu chí |
|---|---|---|---|
| CULane, BDD | nhãn chính thức của dataset | — | theo tài liệu dataset |
| CARLA | tự động (oracle) | code chiếu đa camera xuống mặt đường + OpenDRIVE | cán vạch: stay/left/right/UNKNOWN; loại vạch từ OpenDRIVE |
| A73 loại vạch (H3 v2) | 1 người (Quân), có gợi ý gán trước của LLM (Claude) | trang review HTML tự viết (review_h3v2.html), không hiện output model | mỗi biên: solid/broken/mixed × single/double, hoặc "không chắc/không có vạch" |
| A73 đổi làn (silver) | LLM (Claude) duyệt 216 window; người kiểm mù 20 window | trang review HTML, 5 khung hình/window | trái/phải/không/không chắc; thời điểm ±0.5 s; loại vạch bị cắt |

Độ tin cậy nhãn: checklist yêu cầu Kappa khi có nhiều người gán. Phần Lane **chỉ có 1 người gán**, nên nhóm không có κ người–người. Nhóm đo thay bằng κ giữa nhãn gán trước của LLM và nhãn người:

| Dữ liệu | Số mẫu | Đồng ý | κ (CI95) |
|---|---|---|---|
| Loại vạch A73, ẩn gợi ý | 102 biên (51 frame × 2; độ đúng model ở mục dưới tính trên 100 biên còn lại sau khi bỏ biên không có loại vạch hoặc model không trả lời) | 0.863 | 0.758 (0.63–0.89) |
| Loại vạch A73, có gợi ý | 578 biên | 0.917 | 0.853 (0.81–0.89) |
| Đổi làn A73, người kiểm mù | 20 window | 0.950 (19/20; window còn lại Claude để "không chắc") | 0.877 (0.63–1.00) |

Nguồn: kappa_v1.json, user_spotcheck.json. Đây là đồng thuận LLM–người, không phải κ giữa hai người. CI theo frame; bootstrap theo cụm phiên cho H3 v2 nằm ở h3v2_bootstrap_by_clip_v1.json. Ngoài ra nhãn cán vạch CARLA khớp oracle 0.9979 (coverage 0.9924).

Gợi ý của LLM có làm lệch kết quả không: độ đúng của C16b trên 100 biên **ẩn gợi ý** là 99/100 = 0.99 (Wilson CI95 0.946–0.998), bằng phần có gợi ý (541/546 = 0.991). Độ đúng của model không khác giữa hai phần. Đồng thuận LLM–người tổng cao hơn khi có gợi ý (0.917 so với 0.863), nhưng phần chênh nằm ở các nhãn "không chắc / không có vạch / ngoài vạch". Trên các biên cả hai cùng gán liền/đứt, đồng thuận là 87/87 = 1.00 khi ẩn gợi ý và 0.990 khi có gợi ý (kappa_v1.json), nên không thấy dấu hiệu gợi ý kéo nhãn liền/đứt. Mẫu ẩn gợi ý chỉ 100 biên, 1 tuyến, 1 người gán, CI rộng, nên chưa loại trừ được ảnh hưởng của gợi ý.

#### 1.2.1 Kiểm trùng lặp giữa các split

CULane chia split theo video (thư mục driver_xx/*.MP4).

- **Theo video:** kiểm toàn bộ 133.235 ảnh, **0 thư mục video** dùng chung giữa train và val/test.
- **Theo nội dung ảnh, bước 1 (dHash 64-bit trên toàn bộ ảnh val/test so với toàn bộ 88.880 ảnh train, Hamming ≤ 3):** 1.816 ảnh val (18.8%) và 726 ảnh test (2.1%) giống một ảnh train.
- **Bước 2 (dHash 256-bit):** Kiểm lại toàn bộ cặp bị đánh dấu bằng dHash 256-bit (17×16). **Test: 0/726 cặp còn giống** (khoảng cách ≤ 20/256: 0), tức trùng ở bước 1 chỉ là giả, do cảnh đường cao tốc trông giống nhau. **Val: 2 ảnh gần như trùng** (khoảng cách 2 và 5) và 43 ảnh giống ở mức ≤ 20. Nguyên nhân: video val 05170838_0718 quay nối tiếp ngay sau video train 05170835_0717 của cùng tài xế (driver_23). Đây là 1/54 video val. Test không dùng chung tài xế nào với train (0/419 video). Khoảng cách nhỏ nhất của 726 ảnh test là 27/256, lớn hơn 20, nên không ảnh test nào rơi vào vùng phải xem tận mắt. Quy tắc dùng chung cho CULane và BDD: ≤ 5/256 là trùng thật, 6–20 phải xem tận mắt, > 20 là khác (BDD có 1 cặp 19/256, đã xem: hai cảnh khác nhau). Ảnh hưởng: val chỉ dùng để chọn checkpoint, và 2/9.675 ảnh không thể đổi thứ hạng model; số báo cáo chính đo trên test. Hạn chế: bước 2 chỉ kiểm các cặp đã lọt bước 1 (ảnh trùng mà bước 1 bỏ sót thì không được kiểm); ngưỡng 20/256 chọn theo phân bố, không hiệu chỉnh trên tập có nhãn trùng; trong 43 ảnh val ≤ 20 mới xem tận mắt 6 cặp gần nhất. Vì vậy kết luận đúng là "không phát hiện trùng lặp ở test với phương pháp này", không phải "chứng minh không trùng".

Nguồn: culane_near_dup.json, culane_near_dup_verify.json (script culane_near_dup.py, culane_near_dup_verify.py).

Các nguồn khác:
- **BDD:** split lane chia theo khoảng chỉ số ảnh (calibration 1–1.500, train 1.501–60.000, test khoá 60.001–69.863), nên không có ảnh nào nằm ở hai split. Theo paper BDD100K (Yu et al., CVPR 2020, arXiv:1805.04687), mỗi ảnh là keyframe (giây thứ 10) của một video 40 giây riêng. Kiểm hash cùng phương pháp với CULane (lane_charts/bdd_near_dup.py → bdd_near_dup.json): bước 1 so toàn bộ 9.863 ảnh test với 60.000 ảnh calibration + train (dHash 64-bit, Hamming ≤ 3) đánh dấu 294 ảnh; bước 2 (dHash 256-bit) cho khoảng cách nhỏ nhất 19/256, không cặp nào ≤ 5 (cặp trùng thật ở CULane có khoảng cách 2 và 5). Cặp gần nhất (19/256) được xem tận mắt: hai cảnh đêm khác nhau, giống hash chỉ vì ảnh tối (ghi trong bdd_near_dup.json, trường visual_check). Kết luận: không phát hiện ảnh trùng giữa test BDD và train/calibration với phương pháp này (cùng giới hạn như CULane: chỉ kiểm cặp lọt bước 1).
- **A73:** chia theo phiên ghi (mỗi phiên tối đa 20 phút). Dev = 4 phiên đầu (082052–092055), test = 11 phiên sau. Phiên dev cuối nối liền phiên test đầu về thời gian. Không model nào train trên A73. Riêng lỗi voter 76a4993 được **phát hiện trên chính 2 phiên test** khi chạy parity G5 (mục 3.4): đây là lệch so với quy tắc "dev để sửa lỗi", được ghi lại trong bảng trước/sau.

### 1.3 Thống kê và mất cân bằng

Bảng 2. Split và phân bố lớp (định lượng).

| Dữ liệu | Split | Số mẫu | Phân bố |
|---|---|---|---|
| CULane | train / val / test | 88.880 / 9.675 / 34.680 (66.7 / 7.3 / 26.0%) | 42.5% ảnh train có 3 làn, 11.8% không có làn |
| CULane test theo scenario | test | 34.680 | normal 9.621 (27.7%), crowd 8.113 (23.4%), night 7.029 (20.3%), no-line 4.067 (11.7%), crossroad 3.122 (9.0%), shadow 930 (2.7%), arrow 890 (2.6%), dazzle 486 (1.4%), curve 422 (1.2%) → normal : curve = 22.8 : 1 |
| Loại vạch, strip train (BDD 1.501–60.000 + route CARLA của C13; artifact chỉ lưu tổng, không tách BDD/CARLA nên chưa biết lớp hỗn hợp và liền-đôi đến từ nguồn nào) | train | 58.980 strip | liền-đơn 23.004 (39.0%), đứt-đơn 28.554 (48.4%), liền-đôi 6.465 (11.0%), hỗn hợp 957 (1.6%) → imbalance ratio đứt-đơn : hỗn hợp = **29.8 : 1** |
| Loại vạch, BDD test khoá | test | 7.209 biên | đứt-đơn 3.625 (50.3%), liền-đơn 2.831 (39.3%), liền-đôi 753 (10.4%), hỗn hợp 0 |
| Loại vạch, A73 H3 v2 | test | 680 biên được người duyệt (340 frame × 2); 649 biên có nhãn loại (31 biên "không có vạch / không chắc" bị loại khỏi chấm); 646 biên model có trả lời | trong 649: đứt 383 (59.0%), liền 265 (40.8%), hỗn hợp 1 |
| Đổi làn, A73 | test (216 window: event detector ∪ IMU/GPS ∪ 40 window ngẫu nhiên) | 70 lần đổi làn | không 135, trái 35, phải 35, không chắc 11; trong 40 window ngẫu nhiên có 38 window "không đổi làn" |

Nguồn: report_manifest_v7.json, imbalance_ablation_v1.json, test_C16_metrics.json, decision_h3v2_v1.json, silver_labels.json.

Biểu đồ: lane_charts/t2_c_culane.png (CULane), lane_charts/lane_imbalance_before_after.png (loại vạch, trước/sau).

Nhận xét định lượng:
- Ở mức loại vạch (liền / đứt), hai lớp gần cân: 50.0% / 48.4%.
- Mất cân bằng nặng nằm ở lớp hỗn hợp (1.6%, ratio 29.8 : 1) và ở các scenario hiếm của CULane test (curve 1.2%, dazzle 1.4%). Tập train CULane không có nhãn scenario, nên không biết phân bố scenario lúc train.
- Lớp hỗn hợp gần như không có trên tập test (0 trên BDD test, 1 trên A73), nên không đo được độ chính xác của lớp này.
- F1 thấp nhất không nằm ở scenario hiếm nhất mà ở no-line (11.7% test, F1 0.515) và curve (0.682), tiếp theo là dazzle (1.4% test, F1 0.728) và night (20.3% test, F1 0.746). crossroad không tính F1 vì không có làn GT (chỉ có FP).

### 1.4 Xử lý mất cân bằng (chỉ trên tập train)

- **Kỹ thuật:** oversampling theo 1/tần suất lớp. Mỗi epoch rút strip có hoàn lại, áp dụng **chỉ trên tập train** (BDD 1.501–60.000 + CARLA). Calibration và test giữ nguyên phân bố gốc. Thứ tự là chia split trước (theo chỉ số ảnh), oversampling sau, nên không có rò rỉ.
- **Lý do chọn:**
  - Strip nhỏ (101 dòng), nhân bản rẻ.
  - Không đổi loss nên so sánh được với bản không oversample.
  - Không dùng augmentation tổng hợp vì vạch hỗn hợp có hình dạng đặc thù, sinh giả dễ sai.
- **Ablation 3 seed trên calibration** (1.077 frame), cùng kiến trúc, chỉ khác sampler:

| Biến thể | Coverage (mean ± std 3 seed) | Độ đúng loại vạch | Macro recall | Ensemble 3 seed: cov / đúng / macro recall |
|---|---|---|---|---|
| C16, có oversampling | 0.984 ± 0.006 | 0.944 ± 0.008 | 0.929 ± 0.007 | 0.976 / 0.953 / 0.930 |
| C16U, lấy mẫu tự nhiên | 0.995 ± 0.002 | 0.950 ± 0.002 | 0.945 ± 0.003 | 0.994 / 0.953 / 0.947 |

Nguồn: imbalance_ablation_v1.json. Biểu đồ trước/sau: lane_charts/lane_imbalance_before_after.png ("sau" là tỉ lệ rút kỳ vọng của sampler, mỗi lớp khác rỗng 25%).

Lưu ý: calibration (1.077 frame) cũng là tập đã dùng để chọn τ, epoch và kiến trúc của C15/C16, nên ablation này không độc lập với quá trình chọn; kết quả cần xác nhận trên tập khác.

Kết luận: trên calibration, oversampling **không giúp liền/đứt**. Macro recall thấp hơn 1.6 điểm (Welch t ≈ 3.5, 3 seed mỗi bên) và coverage thấp hơn 1.1 điểm.
- Lý do: sau khi gộp đơn/đôi, hai lớp chính đã gần cân (50.0% / 48.4%).
- Lớp mà oversampling nhắm tới (hỗn hợp) **không đo được** vì calibration và test không có mẫu hỗn hợp. Vì vậy chưa kết luận được oversampling có giúp lớp hỗn hợp hay không. Câu "lặp lại làm model nhớ mẫu" chỉ là giả thuyết, chưa kiểm.
- **Kiểm thêm trên tập A73 H3 v2** (post-hoc, sau khi C16b đã được chấm trên tập này; không mở lại test BDD): C16U τ 0.5 đúng 0.989 (coverage 1.000, CI95 theo frame 0.980–0.997), bằng C16 (0.989) và tương đương C16b (0.991 trên biên được phủ, 0.986 khi tính UNKNOWN là sai). Kiểm định ghép cặp McNemar chính xác trên cùng 649 biên: C16U so với C16 khác nhau 1 : 1 biên (p = 1.00); so với C16b 3 : 1 (p = 0.62). Ban đêm (dashcam, 110 biên): C16U 0.964, C16b 0.973. Kết luận: trên dữ liệu Việt Nam, oversampling hay không **không tạo khác biệt đo được**; ưu thế 1.6 điểm macro recall của C16U trên calibration không lặp lại ở đây (tập A73 gần như không có lỗi để phân biệt). Kiểm tra pipeline: bản .pt của C16 tái tạo đúng 100% dự đoán đã lưu của C16 và C16b (chênh xác suất so với ONNX ≤ 3·10⁻⁷). Nguồn: hc_h3v2_c16u_posthoc_20261025/c16u_h3v2_posthoc_v1.json.
- Vì sao bài vẫn nộp C16 chứ không phải C16U: ablation chạy **sau** khi C16 đã khoá và chấm test BDD. Đổi sang C16U lúc này nghĩa là chọn model sau khi đã thấy test, và phải mở test thêm lần nữa. Chênh macro recall 1.6 điểm (t ≈ 3.5, n = 3) có ý nghĩa ở mức tham khảo, nhưng đo trên calibration. Lần train sau (Task 3) sẽ dùng lấy mẫu tự nhiên và chấm trên tập mới.
- CULane (phát hiện làn) **không xử lý mất cân bằng**. Tập train CULane không có nhãn scenario để cân, và nhóm giữ nguyên recipe của tác giả để so được với paper.

## 2. Baseline (Giai đoạn 2)

### 2.1 Cấu hình

Bảng 3. Cấu hình huấn luyện 3 model phát hiện làn.

| Hạng mục | UFLD-R18 (Baseline 1) | LaneATT-R18 (Baseline 2) | CLRNet-R18 (V1) |
|---|---|---|---|
| Phần cứng | RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 | như trái | như trái |
| Seed | 17, 29, 43 | 17, 29, 43 | 17, 29, 43 |
| Optimizer / LR | SGD 0.1, momentum 0.9 | Adam 3e-4 | AdamW 6e-4 |
| Lịch LR | multi-step (25, 38), warmup 695 iter | Cosine | Cosine |
| Epoch / batch | 50 / 32 | 15 / 8 | 15 / 16 (paper 24; giảm vì thiếu RAM WSL khi nạp dữ liệu) |
| Input | 288×800 | 360×640 | 320×800 |
| Chọn checkpoint | epoch cuối (50) | epoch cuối (15) | epoch cuối (15) |

Nguồn: cfg.txt (UFLD), laneatt_culane_resnet18.yml, CLRNet config.py trong log, lane_confirmation_runs.csv.

Về chọn checkpoint: cả 3 model lấy **epoch cuối** theo recipe, không chọn giữa các epoch. Val dùng để chấm và **khoá** checkpoint đó (freeze_quan_lane_checkpoint.py ghi SHA-256 vào validation/checkpoint_selection.json) trước khi mở test. Vì vậy "chốt trên val" ở Bảng 6 nghĩa là khoá trước khi xem test, không phải tối ưu trên val.

Về "cấu hình đồng nhất": ba model có kiến trúc và loss khác nhau, nên nhóm **giữ đúng recipe chính thức của từng paper**. Đây là recipe tác giả đã tune cho chính model đó. Phần đồng nhất là phần cứng, dữ liệu, seed, quy tắc chọn checkpoint (epoch cuối, khoá trên val trước khi mở test) và evaluator (official CULane).

Không model nào được nhóm tune thêm, kể cả CLRNet (V1). "Công bằng" ở đây theo nghĩa mỗi model được dùng recipe tốt nhất của tác giả. Số epoch, input, optimizer, batch khác nhau giữa 3 model, nên so sánh là giữa **ba hệ thống hoàn chỉnh**, không cô lập được riêng đóng góp của kiến trúc. Khác biệt duy nhất so với paper là batch 16 của CLRNet.

### 2.2 Paper và thực nghiệm

Bảng 4. F1@IoU0.5 (%) trên CULane, 3 seed (mean ± std). Test = 34.680 ảnh, evaluator chính thức; test chỉ dùng để báo cáo, không dùng để chọn.

<!--SEEDS:BEGIN-->
| Model | Paper (test) | Val seed 17 / 29 / 43 | Val mean ± std | Test seed 17 / 29 / 43 | Test mean ± std | Chênh test so với paper |
|---|---|---|---|---|---|---|
| UFLD-R18 (B1) | 68.40 | 73.99 / 74.11 / 74.75 | 74.28 ± 0.41 (n=3) | 69.35 / 69.44 / 69.54 | **69.44 ± 0.10 (n=3)** | +1.04 |
| LaneATT-R18 (B2) | 75.13 | 75.96 / 76.90 / 77.49 | 76.78 ± 0.77 (n=3) | 74.91 / 75.36 / 74.58 | **74.95 ± 0.39 (n=3)** | -0.18 |
| CLRNet-R18 (V1) | 79.58 | 80.38 / 79.55 / 79.75 | 79.89 ± 0.43 (n=3) | 79.29 / 78.87 / 79.26 | **79.14 ± 0.23 (n=3)** | -0.44 |

std = độ lệch chuẩn mẫu (n − 1). Val = 9.675 ảnh, dùng để chọn checkpoint; test = 34.680 ảnh, evaluator chính thức, chỉ dùng để báo cáo. CLRNet dùng 3 run confirm (seed 17/29/43) cho cả val và test, nên val và test cùng checkpoint; run screen seed 17 trước đó cho test 79.06 (tham khảo). Nguồn: validation/checkpoint_selection.json và finalization/test_evaluation_report.json của từng run (lane_charts/lane_seed_results.json).
<!--SEEDS:END-->

Precision / Recall trên CULane test (cùng 9 run của Bảng 4, evaluator chính thức, mean ± std 3 seed; F1 xem Bảng 4):

| Model | Precision | Recall |
|---|---|---|
| UFLD-R18 (B1) | 70.70 ± 0.33 | 68.23 ± 0.34 |
| LaneATT-R18 (B2) | 82.32 ± 0.31 | 68.79 ± 0.62 |
| CLRNet-R18 (V1) | 86.68 ± 1.04 | 72.81 ± 0.44 |

Cả 3 model có precision cao hơn recall. CLRNet hơn LaneATT 4.4 điểm precision và 4.0 điểm recall. Nguồn: official_culane.aggregate trong test_evaluation_report.json từng run.

Hình: lane_charts/t2_h_lane_paper.png (F1 so với paper), lane_charts/t2_j_lane_scen.png (F1 theo scenario), lane_charts/t2_i_lane_acclat.png (độ chính xác – tốc độ).

Ngoài 3 model chính, nhóm chạy thêm 3 baseline 1 seed để có bức tranh rộng hơn:

| Model | Test F1 | Số tham chiếu |
|---|---|---|
| RESA-R50 | 75.48 | 75.30 (paper RESA, arXiv 2008.13719) |
| LSTR | 49.74 | 64.00 — **không phải số của paper**: paper LSTR chỉ báo TuSimple; 64.00 lấy từ README nhánh CULane chính thức của LSTR (paper_values_v1.json), không có bảng/phương pháp đánh giá đi kèm nên chỉ tham khảo |
| Canny-ROI-Hough (cổ điển, không học) | 11.92 | — |

Nguồn: test_evaluation_report.json, paper_values_v1.json. Số tham chiếu UFLD 68.40, RESA-R50 75.30, CLRNet 79.58 lấy từ **Table 1 của paper CLRNet**; LaneATT-R18 75.13 là số của paper LaneATT (Tabelini et al., CVPR 2021) và README repo LaneATT (Zheng et al., CVPR 2022, arXiv:2203.10350), bảng tổng hợp CULane test cùng evaluator. Đã đối chiếu thêm với README của repo gốc (github.com/cfzd/Ultra-Fast-Lane-Detection, github.com/lucastabelini/LaneATT, github.com/Turoad/CLRNet).

Val → test (trung bình 3 seed): CLRNet giảm 0.75 điểm, LaneATT 1.83, còn UFLD giảm 4.84 (74.28 → 69.44). Mức giảm của UFLD lặp lại ở cả 3 seed, nên đây là đặc tính của model chứ không phải dao động. Giả thuyết: val CULane chỉ gồm 54 video và gần với train hơn test (1 video val nối tiếp train, mục 1.2.1), nên model khái quát kém như UFLD (dạng phân loại ô lưới) bị chênh val–test lớn hơn. Nhóm chưa kiểm giả thuyết này.

### 2.3 Gap analysis

Bảng 5. Chênh lệch với paper và nguyên nhân (phân loại theo checklist: a domain, b hyperparameter, c tiền xử lý, d pretrained / dữ liệu lớn hơn).

| Model | Chênh | Nguyên nhân | Bằng chứng hay suy đoán |
|---|---|---|---|
| UFLD-R18 | +1.04 ± 0.10 (3 seed) | **nhiều khả năng không phải dao động seed** (std 0.10 nhỏ hơn 10 lần mức chênh; nhưng độ không tất định cùng seed chưa đo cho UFLD, với CLRNet là 0.23 điểm). Có thể do (b)/(c): khác phiên bản PyTorch/CUDA và cách lấy checkpoint (nhóm lấy epoch cuối, paper không ghi) | bằng chứng: 3 seed cùng cao hơn paper 0.95–1.14; nguyên nhân cụ thể chưa tách được |
| LaneATT-R18 | −0.18 ± 0.39 (3 seed) | dao động seed | bằng chứng: chênh nhỏ hơn std test 3 seed (0.39); paper nằm trong khoảng 3 seed (74.58–75.36) |
| CLRNet-R18 | −0.44 ± 0.23 (3 seed) | **chưa đủ kết luận**; ứng viên (b) batch 16 thay vì 24 với cùng LR | suy đoán: cả 3 seed thấp hơn paper (78.87–79.29), nhưng t một mẫu ≈ 3.3 với df = 2 cho p ≈ 0.08, chưa đủ loại trừ dao động seed; paper cũng chỉ báo 1 số. Batch là khác biệt duy nhất trong config, chưa chạy batch 24 (thiếu RAM WSL) nên chưa kiểm. Thêm nữa: hai run cùng seed 17 (screen 79.06, confirm 79.29) lệch 0.23 điểm, bằng std giữa 3 seed, tức train không tất định; mức chênh −0.44 nằm trong khoảng dao động đó |
| LSTR | −14.26 so với README | (b) checkpoint dừng ở 83k iteration, chưa hội tụ; đã loại khỏi danh sách chọn | bằng chứng: log train; số tham chiếu từ README, không phải paper |
| Canny-Hough | — | phương pháp cổ điển không học, thất bại ở đông xe / đêm / không vạch | bằng chứng: F1 theo scenario |

Theo scenario (lane_charts/t2_j_lane_scen.png), cả 6 model đều yếu ở no-line, night, dazzle và curve. no-line và night không hiếm (11.7% và 20.3% test); chúng khó vì vạch không nhìn thấy. dazzle và curve vừa hiếm vừa khó. Vì cả 6 model cùng yếu ở các nhóm này, đây nhiều khả năng là độ khó của dữ liệu chứ không phải lỗi cài đặt riêng của nhóm, nhưng nhóm chưa có thí nghiệm kiểm trực tiếp.

UFLD cao hơn paper. Checklist yêu cầu kiểm rò rỉ trong trường hợp này. Kết quả kiểm:
- 0 video dùng chung giữa train và test.
- Kiểm nội dung ảnh ở mục 1.2.1.
- Test chưa bao giờ dùng để chọn checkpoint (freeze record ghi test_used_for_selection = false).
- Mức cao hơn (+1.04 ± 0.10) không phải dao động seed; 3 kiểm tra trên không phát hiện rò rỉ, nên nguyên nhân nhiều khả năng là khác biệt cài đặt (phiên bản thư viện, cách chọn checkpoint), nhưng chưa tách được.

Các kiểm tra đã làm không phát hiện rò rỉ giữa train và test (giới hạn của phương pháp kiểm: mục 1.2.1).

## 3. Phương pháp đề xuất (Giai đoạn 3: V1 → Vn)

### 3.1 Kiến trúc

Hình: lane_charts/t2_k_lane_method.png. Pipeline gồm 3 khối:
- **Biên làn:** CLRNet-R18.
- **Loại vạch:**
  - cắt dải ảnh dọc 2 biên làn ego;
  - luật đếm vạch C4 kết hợp CNN 3 seed (C16);
  - bộ bỏ phiếu 5 frame mỗi bên.
- **Cán vạch / đổi làn:**
  - chiếu biên xuống mặt đường bằng camera profile;
  - fit độ lệch ngang tại 5 m;
  - máy trạng thái có UNKNOWN (fail-closed);
  - event khi độ lệch của biên đổi dấu và giữ 0.5 s.

Cấu hình huấn luyện CNN loại vạch C15/C16 (h3_protocol_v1.json):
- CNN nhỏ (0.37 M params cho 3 seed), input strip chuẩn hoá, augment;
- 12 epoch, AdamW lr 1e-3, lấy mẫu cân bằng lớp, seed 0/1/2;
- ensemble trung bình 3 seed; τ và epoch tốt nhất của từng seed chọn trên calibration;
- train CPU khoảng 30 phút/seed.

Checkpoint và SHA-256 nằm trong h3_selection_v1.json.

Nguyên tắc chung: khoá protocol (SHA-256) trước khi chạy, chọn trên val/calibration, chấm test một lần. Nguyên tắc này **đã bị vi phạm ở một số chỗ**, liệt kê đủ trong Bảng 6.

Bảng 6. Nhật ký số lần mở tập test.

| Tập test | Lần mở | Mục đích | Có đổi gì sau khi xem không |
|---|---|---|---|
| CULane test | 1 lần cho mỗi checkpoint đã chốt trên val (seed 17 tháng 9; seed 29, 43 của UFLD ngày 25/10, của LaneATT/CLRNet tháng 9–10) | báo cáo | không: checkpoint chốt trên val trước khi chấm |
| CULane test, bản CLRNet int8 (ONNX, 15/10) | 1 | báo cáo độ chính xác sau lượng tử hoá (F1 0.7927 so với fp32 ONNX 0.7934) | không: ngưỡng chấp nhận (≥ 0.7806) khoá trước trong decision_int8_v1.json |
| BDD test khoá (7.209 biên) | 2: lần 1 chấm C16 (H3, theo protocol) cùng lúc với C14 đối chứng; lần 2 chấm C16b (H3b, 15/10) | H3 chấm theo protocol; H3b là lần 2 | có: τ 0.54 nghĩ ra sau khi biết lần 1 thiếu 0.004 → H3b chỉ là phân tích độ nhạy, gate giữ NO-GO |
| A73 H3 v2 (597 frame) | 1 | báo cáo | không: nhãn khoá SHA trước khi chạy model |
| A73 đổi làn (11 phiên) | 4 (Bảng 11) | lần 1 theo protocol | có: sửa 4 nhãn, sửa scorer, sửa voter → lần 2–4 là post-hoc |
| CARLA map one-shot | 1 mỗi map | báo cáo | không; nhưng Town15 được dùng để thiết kế luật C2 sau khi chấm |

### 3.2 Chuỗi phiên bản (lỗi quan sát → giả thuyết → thay đổi → kết quả)

Bảng 7. Tiến trình phiên bản. Mỗi dòng trả lời "V(k) sửa lỗi nào của V(k−1)".

| Phiên bản | Lỗi quan sát ở bản trước | Giả thuyết | Thay đổi | Kết quả |
|---|---|---|---|---|
| B1 UFLD-R18 | — | — | baseline | CULane test F1 69.44 ± 0.10 (3 seed) |
| B2 LaneATT-R18 | UFLD yếu ở cong / đông xe (F1 theo scenario) | anchor theo đường thẳng + attention tốt hơn | đổi kiến trúc | 74.95 ± 0.39 |
| V1 CLRNet-R18 | LaneATT vẫn yếu ở night / no-line | refine nhiều tầng (cross-layer refinement) | đổi kiến trúc | 79.14 ± 0.23, 8.5 ms |
| V2 crossing FT1r2 (Town03) | chưa có cán vạch | chiếu xuống mặt đường + máy trạng thái | khối cán vạch | crossing F1 0.916 PASS |
| V3 FT1r3a (Town07) | cua hẹp vạch vàng đôi | detector không ra làn ở miền nông thôn | thêm route khó | crossing F1 0.821 FAIL |
| V4 FT1r4 (Town15) | Town15 đếm mép vỉa hè thành vạch thứ hai | cần lọc vỉa hè | luật C2 (thiết kế khi xem lỗi Town15) | Town15 0.982 (không còn là map chưa thấy); map chưa thấy: Town12 0.945, Town11 0.989, Town13 0.979; Town13x 0.962 (route mới trên cùng map Town13). Ngưỡng PASS: crossing F1 ≥ 0.90 |
| Loại vạch C13 | — | CARLA đủ cho loại vạch | CNN train trên CARLA | BDD val 0.737 |
| C14 | C13 sai nhiều trên ảnh thật (0.737) | domain gap mô phỏng → thật | thêm ảnh thật BDD vào train | BDD val 0.9201 (7.182 biên, +18.3 điểm); BDD test khoá: 0.9198 với coverage 0.915 (7.209 biên). Hai tập khác nhau, số gần trùng là ngẫu nhiên (val_f800_C14_metrics.json, test_C14_metrics.json) |
| C15 | C14 dao động, recall vạch liền thấp | thiếu dữ liệu, 1 seed | train lớn hơn (BDD 1.501–60.000) + 3 seed ensemble + veto tỉ lệ sơn | calibration macro recall 0.865 |
| C16 | veto tỉ lệ sơn loại nhầm vạch mờ (recall thấp) | veto quá chặt với sơn mòn | bỏ veto | calibration 0.953 / macro recall 0.930; **test khoá 0.946 NO-GO** |
| C16b (post-hoc) | thiếu 0.004 so với gate | các strip không chắc kéo độ đúng xuống | ngưỡng tin cậy τ 0.5 → 0.54. Ý tưởng đổi τ là post-hoc, nhưng giá trị τ chọn theo quy tắc khoá trước trong h3b_protocol_v1.json (độ đúng calibration cao nhất trong các τ có coverage ≥ 0.94; chênh ≤ 0.002 thì lấy coverage cao hơn), khoá SHA lúc 13:09, trước khi chấm test lúc 13:10 ngày 15/10. τ này cố định trước khi có nhãn A73 H3 v2 | test 0.952, CI95 0.947–0.957 (chứa 0.95 → không tính là đạt). Cái giá: coverage 0.979 → 0.958, recall vạch liền (UNKNOWN tính là sai) 0.924 → 0.904, macro recall 0.927 → 0.913. Tính UNKNOWN là sai thì C16b **kém hơn** C16: 0.913 so với 0.927. Gate "độ đúng trên biên được phủ" thưởng cho việc từ chối trả lời, nên C16b không phải là cải thiện. |
| C16b trên A73 (H3 v2) | cần tập test mới, sạch | — | 597 frame (1 tuyến quốc lộ), nhãn người, khoá trước | 0.991, CI95 0.983–0.997 GO trên 340/597 frame có làn ego; 100 biên ẩn gợi ý: 0.99 |
| Đổi làn A73 v1 | — | áp toàn pipeline lên video thật | protocol lane_events_v1 | xem mục 3.4 |

Đọc bảng: B1, B2, V1 là ba model chọn sẵn từ paper ngay từ đầu, chạy song song; cột "lỗi quan sát" của 3 dòng này là nhận xét sau khi có kết quả, không phải vòng sửa lỗi thật. Chuỗi sửa lỗi thật (lỗi bản trước → sửa) bắt đầu từ V2 (cán vạch) và C13 (loại vạch). V4 sửa lỗi phát hiện ở Town15, không sửa lỗi Town07 của V3, nên Town07 vẫn FAIL.

Nguồn: decision_v1.json (từng map), val_f800_C13/C14_metrics.json, decision_h3_v1.json, decision_h3b_v1.json, decision_h3v2_v1.json.

Hình: lane_charts/t2_l_carla.png (CARLA one-shot), lane_charts/t2_m_marking_real.png (tiến trình loại vạch, confusion matrix, theo điều kiện).

Bảng 8. Cán vạch theo map one-shot (model FT1r4; CI95 bootstrap theo episode, 2.000 lần, seed 17).

| Map | Episode | Frame có nhãn | TP / FP / FN (frame) | F1 | CI95 F1 | So với ngưỡng 0.90 |
|---|---|---|---|---|---|---|
| Town12 | 36 (12 có cán vạch) | 2.822 | 482 / 6 / 50 | 0.945 | 0.834–0.993 | **chứa 0.90** |
| Town11 | 36 (12 có cán vạch) | 2.856 | 560 / 10 / 2 | 0.989 | 0.983–0.995 | trên 0.90 |
| Town13 | 36 (12 có cán vạch) | 2.856 | 672 / 29 / 0 | 0.979 | 0.949–0.993 | trên 0.90 |
| Town13x | 72 (26 có cán vạch) | 5.652 | 1278 / 89 / 12 | 0.962 | 0.930–0.983 | trên 0.90 |

Nguồn: <map>_metrics_FT1r4_v1.json, <map>_ci_v1.json trong thư mục one-shot từng map; tổng hợp bằng lane_charts/carla_map_ci.py → carla_map_ci.json.

Đọc bảng: mỗi map chỉ có 12 episode cán vạch (Town13x: 26), nên CI rộng. **Town12 có cận dưới CI 0.834 < 0.90**: PASS chỉ theo điểm ước lượng, chưa được chứng minh; yếu ở biên trái (F1 0.890). Town11, Town13, Town13x có cả CI trên ngưỡng.

Bảng 9. Cán vạch theo **sự kiện** (cùng model FT1r4, cùng nhãn và dự đoán đã lưu; một sự kiện = một chuỗi frame "cán" liên tục, gộp khoảng hở ≤ 0.5 s; khớp khi chồng lên sự kiện thật nới ±0.5 s; CI95 bootstrap theo episode).

| Map | Sự kiện thật | TP / FP / FN | F1 sự kiện | CI95 | FP ở episode "áp sát vạch" |
|---|---|---|---|---|---|
| Town12 | 12 | 11 / 1 / 1 | 0.917 | 0.800–1.000 | 0 |
| Town11 | 12 | 12 / 0 / 0 | 1.000 | 1.000–1.000 | 0 |
| Town13 | 12 | 12 / 9 / 0 | 0.727 | 0.519–0.889 | 9 |
| Town13x | 26 | 26 / 7 / 0 | 0.881 | 0.783–0.962 | 7 |

Nguồn: lane_charts/carla_event_f1.py → carla_event_f1.json (không chạy lại model, chỉ đếm lại từ predictions đã lưu).

Đọc bảng: theo sự kiện, model gần như không bỏ sót lần cán nào (1 FN trên 62), và báo sớm hoặc đúng lúc (trung vị độ trễ 0 đến −0.15 s). Nhưng **Town13 chỉ đạt 0.727 (CI95 0.52–0.89), FAIL ngưỡng 0.90; Town13x 0.881 cũng dưới ngưỡng**. Toàn bộ 16 báo sai ở Town13/13x nằm trong các episode xe áp sát vạch mà không cán: bánh xe cách vạch 4–14 cm theo nhãn, mỗi lần báo kéo dài 1–21 frame. F1 theo frame (Bảng 8) che lỗi này vì các báo sai ngắn chỉ chiếm ít frame. Đây là kiểu lỗi người lái sẽ thấy như cảnh báo thừa khi đi sát vạch. Chưa sửa, vì đổi ngưỡng/thời gian giữ sau khi xem kết quả là post-hoc; ghi vào hướng sửa cho V tiếp theo.

Lưu ý trung thực:
- H3b (C16b) là lần chấm thứ 2 của tập test BDD đã mở. Ý tưởng đổi τ nảy ra sau khi biết lần 1 thiếu 0.004, nên **gate BDD giữ NO-GO**. H3b chỉ là phân tích độ nhạy.
- Model cuối FT1r4 chấm lại các map cũ: Town03 0.975 (CI95 0.93–0.99), **Town07 0.817 (CI95 0.64–0.92) vẫn FAIL**. Phía trái chỉ 0.665, và 3.5% frame giữ làn bị báo cán vạch nhầm.
- Map thực sự chưa thấy khi chấm chỉ có 3 (Town12, Town11, Town13). Town15 đã được dùng để thiết kế luật C2, Town13x dùng chung map với Town13. Các map đều PASS ngưỡng 0.90 theo điểm ước lượng; theo CI (Bảng 8), Town12 chưa chứng minh được PASS.
- Cán vạch: cả 4 map one-shot ở Bảng 8 đều chấm bằng cùng model FT1r4 (file <map>_metrics_FT1r4_v1.json). Phần loại vạch trên CARLA thì chấm bằng model loại vạch của vòng tương ứng (marking v5 cho Town12/Town11, v6 cho Town13/Town13x), không phải C16.

### 3.3 So sánh Baseline 1 / Baseline 2 / V1 và ý nghĩa thống kê

Bảng 10. Ba model phát hiện làn trên cùng dữ liệu, cùng evaluator, 3 seed.

<!--CMP:BEGIN-->
| Model | Val mean ± std (3 seed) | Test mean ± std (3 seed) | Latency p50 (5060 Ti) | Params |
|---|---|---|---|---|
| UFLD-R18 (B1) | 74.28 ± 0.41 (n=3) | **69.44 ± 0.10 (n=3)** | 8.0 ms | 44.5 M |
| LaneATT-R18 (B2) | 76.78 ± 0.77 (n=3) | **74.95 ± 0.39 (n=3)** | 6.5 ms | — |
| CLRNet-R18 (V1) | 79.89 ± 0.43 (n=3) | **79.14 ± 0.23 (n=3)** | 8.5 ms | 11.8 M |
<!--CMP:END-->

Ý nghĩa thống kê (phát hiện làn):
- V1 hơn B2 3.11 điểm F1 trên val (3 seed mỗi bên). Sai số chuẩn của hiệu 0.51 điểm, Welch t = 6.1 (bậc tự do ≈ 3.1, p ≈ 0.008). Mức chênh gấp 4–7 lần std giữa các seed, nên **khó** giải thích bằng dao động seed. Với n = 3 mỗi bên, kiểm định này có độ tin cậy hạn chế.
- Trên **test** (3 seed mỗi bên): V1 79.14 ± 0.23 so với B2 74.95 ± 0.39, hơn 4.19 điểm, sai số chuẩn 0.26, Welch t ≈ 16 (df ≈ 3.2, p < 0.001). V1 so với B1 69.44 ± 0.10: hơn 9.70 điểm, t ≈ 67 (tính từ std đã làm tròn).
- Thứ hạng B1 < B2 < V1 giữ nguyên ở cả val và test, ở từng seed.

Loại vạch, C16 so với C14 trên cùng 7.209 biên test BDD (cùng tập, khác coverage):
- Độ đúng trên biên được phủ: C16 0.946 (coverage 0.979), C14 0.920 (coverage 0.915). Hai số này không so trực tiếp được vì coverage khác nhau.
- So công bằng là **tính UNKNOWN là sai** (độ đúng trên toàn bộ biên): C16 6.680/7.209 = 0.927; C14 không lưu số đếm, ước bằng độ đúng × coverage = 0.920 × 0.915 = 0.842 (macro recall của C14 trong decision_h3_v1.json là 0.841, cùng mức). Chênh khoảng 8.5 điểm.
- Khoảng tin cậy nhị thức 95% là ±0.6 điểm (C16) và ±0.8 điểm (C14). Nếu nhân √2 cho tương quan giữa 2 biên cùng ảnh thì là ±0.9 / ±1.2 điểm, vẫn nhỏ hơn nhiều so với 8.5 điểm. Chưa làm kiểm định ghép cặp (McNemar) vì artifact chỉ lưu metric tổng của C14, không lưu dự đoán từng biên; muốn làm phải chạy lại C14 trên test, tức mở test thêm một lần. Vì vậy so sánh này chỉ là ước lượng không ghép cặp, xem như bằng chứng mạnh nhưng chưa phải kiểm định chính thức.
- **So sánh ghép cặp trên A73 H3 v2** (post-hoc, 649 biên có nhãn người, không mở lại test BDD; hd_h3v2_c14_posthoc_20261027/c14_h3v2_posthoc_v1.json): C14 đúng 0.986, C16 0.989, C16b 0.986 (UNKNOWN tính là sai; C14 và C16 đều phủ 100% biên). McNemar chính xác C16 so với C14: 4 : 2 biên, p = 0.69; CI95 bootstrap theo frame của hiệu −0.5 đến +1.1 điểm. Ban đêm (dashcam, 110 biên) C16 0.973 so với C14 0.945 (3 so với 6 lỗi), mẫu quá nhỏ để kết luận. Kết luận: mức hơn 8.5 điểm của C16 so với C14 chỉ thấy trên BDD (so không ghép cặp); trên đường cao tốc Việt Nam cả hai đã gần trần (98.6–98.9%) nên **không phân biệt được**. Kiểm tra pipeline trước khi chấm: hàm C14 dùng ở đây tái tạo đúng engine gốc trên toàn bộ 7.182 biên BDD val (0 biên lệch, độ đúng 0.9201, coverage 0.9151 bằng số đã lưu).
- Mức vượt 0.95 của C16b (+0.002) nằm trong CI, nên **không** kết luận được.

### 3.4 Đổi làn trên đường thật A73

Protocol lane_events_v1 khoá ngày 14/10 (b208b0f, amendment_1 4cf22e3 trước khi có nhãn). Ground truth silver gồm 216 window ứng viên, lấy từ 3 nguồn: event của detector, IMU/GPS, và 40 window ngẫu nhiên. Claude duyệt từng window qua 5 khung hình; người kiểm mù 20 window.

Bảng 11. Gate trên 11 phiên test (1 phiên không có sự kiện đổi làn nào, nên per_session trong metrics.json chỉ liệt kê 10). Theo protocol, **kết quả chính thức là lần chấm 1**.

| Lần chấm | G1 recall | G2 precision | G3 đúng hướng | G4 đúng loại vạch bị cắt |
|---|---|---|---|---|
| 1. Theo protocol | 0.90 | 0.85 | **0.94 FAIL** | 1.0 |
| 2. Sửa 4 nhãn đọc nhầm hướng (post-hoc) | 0.957 | 0.905 | 1.0 | 1.0 |
| 3. + scorer tính cả VIOLATION/UNKNOWN (post-hoc) | 0.986 | 0.852 | 0.986 | 0.986 |
| 4. Sau sửa lỗi voter 76a4993 (post-hoc) | 69/70 = 0.986 | 69/81 = 0.852 | 0.986 | 69/69 = 1.000 |
| Wilson CI95 của lần 4 | 0.923–0.997 | **0.759–0.913** | 0.923–0.997 | 0.947–1.000 |
| Ngưỡng | ≥ 0.80 | ≥ 0.80 | ≥ 0.95 | ≥ 0.85 |

Lần 3 và lần 4 khác nhau duy nhất ở G4 (68/69 → 69/69): một event trước đó bị gán "không rõ loại vạch" do chính lỗi voter. Các file summary.md ghi cả hai lần.

Nguồn: score_test_v2/metrics.json, silver_relabel_log.json, summary.md.

Hình: lane_charts/gates_g1_g4.png, lane_charts/per_session_counts.png.

Các điểm phải đọc cùng bảng:
- **Nhãn:** nhãn là silver do LLM duyệt; người kiểm mù 20/216 window (9%), khớp 19/19 window so sánh được. Nhóm chấp nhận nhãn silver cho Task 2 và ghi đây là hạn chế lớn nhất của phần đổi làn: các số G1–G4 là **ước lượng trên nhãn silver**, không phải nhãn người. Recall lạc quan bao nhiêu: trong 70 lần đổi làn có nhãn, **63 lần chỉ nằm trong window do chính detector đề xuất**; chỉ 7 lần được nguồn độc lập tìm thấy (IMU/GPS 6, window ngẫu nhiên 1). Detector bắt đúng cả 7 (7/7, Wilson CI95 0.65–1.00). Vì vậy recall 0.986 chủ yếu đo việc detector tự xác nhận event của nó; recall độc lập chỉ dựa trên 7 sự kiện, cận dưới 0.65. Đổi làn mà cả detector lẫn IMU/GPS đều bỏ qua thì không được tính.
- **Các thay đổi post-hoc chỉ có thể làm điểm tăng:** chỉ những nhãn bất đồng với detector được duyệt lại (nhãn đồng thuận chỉ kiểm mẫu 3 window). Vì vậy các con số PASS là post-hoc.
- **G2 chưa được chứng minh:** CI95 của G2 (0.759–0.913) chứa ngưỡng 0.80, CI của G3 có cận dưới 0.923 < 0.95. Kể cả theo các số post-hoc, chỉ G1 và G4 đạt với cận dưới CI trên ngưỡng.
- **Độ nhạy của G2:** mẫu số 81 đã loại 13 event nằm trong 11 window "không chắc". Nếu tính cả 13 event đó là báo sai thì G2 = 69/94 = **0.734 (FAIL)**.
- **Báo động sai, hai cách ước lượng:**
  - Trên toàn bộ 11 phiên test (106.134 frame ở 10 fps = 2.95 giờ): 12 event báo sai, tức ≈ **4.1/giờ**. Đây là cận dưới, vì báo sai ngoài các window ứng viên không được duyệt.
  - Riêng 38 window ngẫu nhiên (3.8 phút): 2 lần, tức ≈ 32/giờ (CI95 Poisson 4–114/giờ). Mẫu quá nhỏ, CI chồng lên ước lượng trên.
- **Lỗi voter được phát hiện trên chính phiên test** (khi chạy parity G5), không phải trên dev. Bản sửa chỉ làm PC khớp điện thoại (protocol lấy điện thoại làm chuẩn), không đổi ngưỡng hay event, nhưng vẫn là một lần xem test trước khi sửa.

Lưu ý về tốc độ: G1–G4 được chấm **offline** trên khung hình trích từ video ở 10 fps, không phải chạy trực tiếp trên điện thoại. Điện thoại hiện chỉ chạy ~2.4–3.7 fps (mục 3.8), nên kết quả đổi làn chưa đại diện cho ứng dụng điện thoại chạy thời gian thực.

Parity điện thoại ↔ PC (G5, 2 phiên × 3 phút, cùng ảnh JPEG, xử lý offline từng frame, không giới hạn thời gian):
- Lần đầu FAIL: loại vạch 0.942 / 0.846. Bộ bỏ phiếu phía PC xử lý khác điện thoại trên frame không có hình học làn ego.
- Sau sửa 76a4993: PASS, loại vạch 0.991 / 0.992, event 1.00 / 1.00, state 0.999 / 0.998 (lane_charts/g5_parity_before_after.png).

### 3.5 Ablation từng thành phần

Bảng 12. Đóng góp từng thành phần. Lưu ý: không phải dòng nào cũng cô lập được một yếu tố. C13 → C14 và C14 → C15 đổi nhiều thứ cùng lúc (dữ liệu, số seed, veto). Các dòng đo trên các tập khác nhau (val, calibration, test), nên chỉ so trong cùng một dòng. Chỉ các dòng oversampling và detector có 3 seed.

| Thành phần | Trước → sau | Metric | Dữ liệu |
|---|---|---|---|
| Detector UFLD → LaneATT → CLRNet | test 69.44 ± 0.10 → 74.95 ± 0.39 → 79.14 ± 0.23; val 74.28 ± 0.41 → 76.78 ± 0.77 → 79.89 ± 0.43 | F1 | CULane test + val (3 seed) |
| + ảnh thật BDD vào train loại vạch (C13 → C14) | 0.737 → 0.920 | độ đúng loại vạch | BDD val |
| + 3 seed ensemble, train lớn hơn, veto sơn (C14 → C15) | so trên calibration: macro recall 0.865 | macro recall | calibration |
| − veto tỉ lệ sơn (C15 → C16) | 0.865 → 0.930 | macro recall | calibration |
| ± oversampling (C16 ↔ C16U) | 0.929 ± 0.007 ↔ 0.945 ± 0.003 | macro recall (mean ± std từng seed) | calibration, 3 seed |
| − veto tỉ lệ sơn (C14 ↔ C16), kiểm ngoài | 0.986 ↔ 0.989 (McNemar p = 0.69) | độ đúng loại vạch (UNKNOWN = sai) | A73 H3 v2, 649 biên (post-hoc) |
| ± oversampling (C16 ↔ C16U), kiểm ngoài | 0.989 ↔ 0.989 (McNemar p = 1.00) | độ đúng loại vạch | A73 H3 v2, 649 biên (post-hoc) |
| τ 0.5 → 0.54 (post-hoc) | 0.946 → 0.952; coverage 0.979 → 0.958; recall liền 0.924 → 0.904 | độ đúng / coverage / recall | BDD test (lần 2) |
| Augment mưa / đêm (C17) | 0.865 → 0.853 | macro recall | calibration (bỏ) |
| Voter PC giống phone (76a4993) | marking parity 0.846 → 0.992 | parity | A73 bench |
| Chỉ số làn ego theo frame hiện tại (f4332e7) | demo: 1 VIOLATION sai → 0 | event đúng | clip 094055 |

Nguồn: imbalance_ablation_v1.json, decision_h3_v1.json, decision_h3b_v1.json, parity_*.json, summary.md.

Các dòng đo trên calibration (veto, oversampling, C17) dùng chính tập đã chọn τ/epoch, nên là ước lượng lạc quan, chưa kiểm trên tập độc lập.

### 3.6 Trực quan hoá: confusion matrix và đường loss / metric

- **Confusion matrix loại vạch** (BDD test, 7.209 biên): lane_charts/t2_m_marking_real.png. Ô lớn nhất ngoài đường chéo:
  - "liền đôi vàng → liền đơn": 73;
  - "đứt đơn trắng → liền đơn": 180.
- **Đường loss của 3 model phát hiện làn** (cả 3 seed): lane_charts/lane_loss_curves.png.
  - UFLD giảm theo bậc ở epoch 25 và 38 (lịch LR multi-step).
  - LaneATT dao động mạnh vì log từng batch, nên lấy trung vị.
  - CLRNet chỉ có loss epoch 0–9: các epoch 10–14 chạy qua các lần resume không ghi dòng loss, nhưng checkpoint epoch 14 vẫn được chấm.
  - Trong phần đã ghi log, các seed chồng lên nhau, không có seed phân kỳ. Với CLRNet, nhận xét này chỉ đúng cho epoch 0–9. Kết quả val cuối của 3 seed lệch nhau 0.83 điểm, phù hợp với nhận xét này.
- **Đường metric theo epoch của CNN loại vạch** (3 seed, calibration): lane_charts/t2_n_marking_curves.png.
- **Grad-CAM:** không áp dụng. CNN loại vạch nhận dải ảnh 1 chiều theo biên (strip 101 dòng), nên vùng chú ý chính là dải vạch.

### 3.7 Phân tích lỗi (toàn bộ lỗi, không chọn tay)

Hình: lane_charts/lane_failure_groups.png. Nguồn: lane_failure_groups.json.

**Phát hiện làn, CLRNet (run confirm seed 17, cùng checkpoint với Bảng 4) trên CULane test** (39.621 lỗi FP + FN; đủ 9 scenario chính thức):

| Scenario | FP | FN | % lỗi | % làn GT | F1 |
|---|---|---|---|---|---|
| crowd | 3.086 | 8.145 | 28.3% | 26.7% | 0.780 |
| no_line | 1.705 | 8.571 | 25.9% | 13.4% | 0.515 |
| night | 2.213 | 7.202 | 23.8% | 20.1% | 0.746 |
| normal | 1.724 | 2.692 | 11.1% | 31.3% | 0.932 |
| shadow | 292 | 836 | 2.8% | 2.7% | 0.783 |
| crossroad | 1.052 | 0 | 2.7% | 0.0% | 0.000 |
| highlight (dazzle) | 209 | 602 | 2.0% | 1.6% | 0.728 |
| curve | 106 | 579 | 1.7% | 1.3% | 0.682 |
| arrow | 180 | 427 | 1.5% | 3.0% | 0.901 |

Đọc bảng:
- Lỗi tập trung ở no-line (25.9% lỗi so với 13.4% làn GT) và night: nơi vạch không nhìn thấy. Normal ít lỗi hơn hẳn tỉ lệ dữ liệu.
- crossroad không có làn GT (evaluator chấm FP ở ngã tư), nên toàn bộ lỗi ở đó là FP.
- Thang so sánh: % lỗi đặt cạnh % làn GT để biết nhóm nào lỗi nhiều hơn tỉ lệ dữ liệu của nó.

Ca lỗi cụ thể (lane_charts/lane_failure_examples.png): mỗi scenario lấy 1 ảnh, là ảnh lỗi đầu tiên sau khi xáo ngẫu nhiên danh sách chính thức của scenario đó (seed 17), nên không chọn tay. Số TP/FP/FN từng ảnh tính bằng bộ chấm nhóm viết lại theo luật CULane (vạch rộng 30 px, IoU > 0.5); trên 400 ảnh normal ngẫu nhiên, bộ chấm này cho F1 0.942 so với 0.932 của evaluator chính thức, nên chỉ dùng để minh hoạ.

| Scenario | TP / FP / FN | Quan sát trên ảnh | Nhóm nguyên nhân |
|---|---|---|---|
| normal | 3 / 1 / 1 | dự đoán một làn theo mép hàng rào bên trái, bỏ làn thật cạnh đó | nhầm cạnh thẳng (hàng rào, lề) thành vạch |
| crowd | 2 / 0 / 1 | làn phải bị xe con che gần hết | che khuất |
| night | 0 / 0 / 3 | không ra làn nào; mặt đường tối, chỉ có ánh đèn biển hiệu | thiếu sáng |
| no line | 2 / 0 / 2 | bỏ hai làn mà người gán vẽ ở vùng không có sơn | GT là vạch ảo, không thấy trên ảnh |
| shadow | 2 / 0 / 1 | làn trái nằm dưới bóng cây và sau xe phía trước | bóng đổ + che khuất |
| arrow | 0 / 0 / 4 | không ra làn nào; vạch qua đường và người đi bộ chiếm khung | vạch kẻ khác loại lấn át vạch làn |
| dazzle | 1 / 0 / 2 | ngược nắng trên đường dốc cong, chỉ ra 1 làn | loá sáng + đường cong |
| curve | 2 / 1 / 1 | làn trái dự đoán gần thẳng, lệch khỏi làn cong thật | cong gắt (anchor dạng đường thẳng) |
| crossroad | 0 / 3 / 0 | ra 3 làn trong giao lộ không có nhãn làn | báo thừa ở giao lộ (evaluator tính mọi dự đoán là FP) |

Các nguyên nhân này khớp với phân nhóm định lượng ở bảng trên: no-line, night và crowd chiếm 78% số lỗi; ở ảnh night và arrow, lỗi là bỏ sót toàn bộ chứ không phải đặt sai vị trí.

**Loại vạch C16 trên BDD test** (676 lỗi kể cả UNKNOWN, trên 7.209 biên):

| Loại lỗi | Số biên | % lỗi |
|---|---|---|
| đứt → liền (cảnh báo thừa) | 197 | 29% |
| liền → đứt (nguy hiểm: bỏ sót vi phạm) | 184 | 27% |
| không chắc (UNKNOWN, fail-closed) | 148 | 22% |
| đôi → đơn | 101 | 15% |
| đơn → đôi | 46 | 7% |

Định nghĩa metric:
- "Độ đúng loại vạch 0.946" (gate) = số biên đúng liền/đứt chia cho số biên model có trả lời (7.061, bỏ 148 UNKNOWN), và không xét đơn/đôi.
- Tính cả UNKNOWN là sai thì độ đúng liền/đứt là 6.680/7.209 = 0.927.
- Đúng hoàn toàn cả liền/đứt lẫn đơn/đôi: 6.533/7.209 = 0.906.

Lỗi nguy hiểm (liền → đứt) là 184 biên: 2.6% tổng số biên, nhưng **5.1% số biên liền** (184/3.584; đây mới là tỉ lệ bỏ sót vi phạm đúng nghĩa). Recall vạch liền 0.924 có mẫu số là toàn bộ 3.584 biên liền, **tính UNKNOWN là sai**: 7.6% biên liền không được báo đúng, gồm 5.1% bị đọc thành đứt (nguy hiểm) và phần còn lại là UNKNOWN (fail-closed, hệ thống không cảnh báo nhưng cũng không khẳng định là đứt). Theo điều kiện (bảng nhóm con bên dưới), ban ngày đúng 0.937, ban đêm 0.955. Nguyên nhân ban ngày kém hơn **chưa được kiểm**: giả thuyết là vạch mòn và bóng đổ, nhưng nhóm chưa đếm mẫu lỗi theo nguyên nhân. Nhiễu nhãn của BDD test cũng chưa đo, trong khi gate chỉ thiếu 0.004 (khoảng 29 biên).

Theo nhóm con (BDD test, C16; n = số biên; CI95 Wilson trên số biên được phủ, coi biên độc lập nên CI hơi hẹp):

| Nhóm | n biên | Coverage | Độ đúng liền/đứt (CI95) | Recall liền (UNKNOWN = sai) |
|---|---|---|---|---|
| ban ngày | 3.795 | 0.978 | 0.937 (0.929–0.944) | 0.910 |
| ban đêm | 2.867 | 0.981 | 0.955 (0.947–0.962) | 0.939 |
| bình minh / hoàng hôn | 531 | 0.979 | 0.962 (0.941–0.975) | 0.937 |
| trời quang | 4.162 | 0.982 | 0.951 (0.944–0.957) | 0.930 |
| u ám | 1.031 | 0.988 | 0.939 (0.923–0.952) | 0.937 |
| ít mây | 542 | 0.982 | 0.944 (0.921–0.960) | 0.908 |
| mưa | 422 | 0.950 | 0.930 (0.901–0.951) | 0.882 |
| tuyết | 373 | 0.971 | 0.928 (0.897–0.951) | 0.896 |
| sương mù | 12 | 0.833 | 1.000 (0.722–1.000) | 0.800 |
| biên trái | 3.587 | 0.976 | 0.947 (0.940–0.954) | 0.923 |
| biên phải | 3.622 | 0.983 | 0.945 (0.937–0.952) | 0.924 |

Bảng bỏ các nhóm không có nhãn thời tiết/giờ (thời tiết "undefined" 667 biên, giờ "undefined" 16 biên), nên tổng theo từng thuộc tính cộng cả nhóm này mới bằng 7.209. Nhóm yếu nhất là mưa (0.930, coverage 0.950, recall liền 0.882) và tuyết (0.928); sương mù chỉ 12 biên, không kết luận được. Hai biên trái/phải tương đương. Nguồn: test_C16_metrics.json (strata).

**Đổi làn A73** (13 event lỗi = 12 báo sai + 1 bỏ sót; nguyên nhân lấy từ ghi chú nhãn của window gần nhất):

| Nguyên nhân | Số event |
|---|---|
| xe trôi lên vạch đứt rồi quay lại (không hoàn tất đổi làn) | 5 |
| giao lộ / vạch qua đường (không có vạch làn) | 3 |
| công trường / không vạch / vạch mờ | 3 |
| đúng thời điểm nhưng sai hướng / loại event | 2 |

Hướng sửa cho V tiếp theo:
1. Thêm điều kiện "hoàn tất": xe phải ở làn mới ≥ 1–2 s.
2. Tắt cảnh báo trong giao lộ (dùng nhận diện vạch qua đường hoặc mất làn ego).
3. Fail-closed khi vạch mờ.
4. Cán vạch (CARLA): thêm vùng đệm quanh vạch hoặc yêu cầu giữ trạng thái "cán" tối thiểu, chọn trên map dev, để bỏ báo thừa khi áp sát vạch (Bảng 9).

**Mô phỏng** (lane_charts/t2_x_fail03.png):
- Town07 thất bại vì detector không ra làn ở cua hẹp có vạch vàng đôi.
- Town15 đếm mép vỉa hè thành vạch thứ hai.
- Town12 đọc sơn mòn thành vạch đứt.
- Town11 đọc vạch đứt thưa (1 m vạch / 10 m hở) thành vạch liền.

### 3.8 Đánh giá khả thi

Bảng 13. Đo thực tế trên phần cứng cụ thể.

Phương pháp đo (CLRNet, LaneATT, UFLD trên 5060 Ti): batch 1, 200 ảnh CULane, tiến trình riêng, đo 2 lần, không gồm đọc đĩa. Tổng = tiền xử lý (crop + resize + chuyển lên GPU) + suy luận + hậu xử lý (decode + NMS chính thức). Ví dụ CLRNet seed 17 (confirm run): tiền xử lý p50 0.98 ms, suy luận p50 5.05 ms, hậu xử lý p50 2.43 ms, tổng p50 8.5 ms (runtime/clrnet_runtime.json).

| Thành phần | Phần cứng | Latency (tổng, có tiền/hậu xử lý) | Kích thước | Nguồn |
|---|---|---|---|---|
| CLRNet-R18 (PyTorch) | RTX 5060 Ti | p50 8.45–8.52 ms, p95 9.85–10.23 ms (3 seed confirm; ≈ 118 fps) | 11.8 M params, ONNX 47.4 MB | lane_confirmation_runs.csv, model_sizes_v1.json |
| UFLD-R18 | RTX 5060 Ti | p50 8.0 ms (seed 17) | 44.5 M params, 178.1 MB | BASELINE_STATUS_MATRIX.csv |
| LaneATT-R18 | RTX 5060 Ti | p50 6.5–6.7 ms (3 seed) | — | lane_confirmation_runs.csv |
| Loại vạch C16 (3 seed ONNX) | — | — | 0.37 M params, 1.48 MB | model_sizes_v1.json |
| Lane + loại vạch, bản tham chiếu (H2) | RTX 5060 Ti + CPU | tổng p95 các stage 80.53 ms → **FAIL** gate 66 ms | — | decision_h2_v1.json |
| Lane + loại vạch, bản tối ưu (H2) | RTX 5060 Ti + CPU | tổng p95 các stage 53.35 ms (≈ 18.7 fps) → PASS gate 66 ms | — | decision_h2_v1.json |
| Lane trong pipeline đầy đủ (INT-01) | RTX 4060 laptop | 4 run (1 PyTorch, 3 TensorRT cho object/mask): infer lane p50 34.8–36.2 ms; cả pipeline 14.3–18.1 fps, e2e p95 122.7–159 ms → **INT-01 FAIL cả 4 run** | — | int01_a73_30fps_4060.json |
| CLRNet fp32 on-device | Samsung A73 (CPU, ONNX Runtime, input 800×320) | p50 378–423 ms (3 run xen kẽ với int8, n = 300 mỗi run): run 1 ở thermal status 1, pin ≤ 34.2 °C cho 378 ms; run 3, 5 ở thermal status 2, pin 35.4–36.7 °C cho 423 ms. int8 không đổi (272–273 ms) qua cả hai trạng thái. Một run khác ở validation v1: p50 430.7 ms | 47.4 MB | b5_a73_latency_v1.json, validation_v1 summary.md |
| CLRNet int8 (head fp32) on-device | Samsung A73 | p50 273 ms, p95 277 ms (**đo**, ~3.7 fps); nhanh hơn fp32 1.38–1.55 lần (3 cặp); F1 test 0.7927 so với fp32 0.7934 | 13.6 MB | decision_int8_v1.json, b5_a73_latency_v1.json |
| UFLD-R18 on-device (dự phòng) | Samsung A73 | p50 209.6 ms, p95 254.9 ms | 178.1 MB | validation_v1 summary.md |

Ghi chú bảng:
- **H2 không phải p95 của tổng thời gian.** Đó là tổng các p95 đo riêng từng stage (bảo thủ hơn p95 của tổng), trên ảnh CARLA, không gồm giải mã ảnh. Các stage của bản tối ưu: detector trên GPU 28.96 ms (p95, gồm tiền/hậu xử lý ở độ phân giải capture), cán vạch 0.87, cắt strip 2.56, luật C4 19.43 (Python, CPU), CNN 1.53. Bản tham chiếu FAIL (80.53 ms) vì luật C4 chạy lại trên cùng hàng ảnh. CLRNet đo riêng ở Bảng 10 là **p50** 8.5 ms trên ảnh CULane, nên không trừ trực tiếp được với p95 28.96 ms của H2.
- **Tiền xử lý khác nhau giữa 3 model:** UFLD 5.3 ms, CLRNet 0.98 ms (p50), nên latency tổng của 3 model chỉ so được ở mức hệ thống.
- **Mô hình chạy thật:** app PC và các kết quả đổi làn G1–G5 dùng CLRNet ONNX fp32 (bản crop của app). int8 mới là ứng viên cho điện thoại, chưa được dùng trong demo.
- **Vì sao điện thoại chạy CLRNet thay vì UFLD dù UFLD nhanh gấp ~2 lần trên A73:** F1 CULane của UFLD thấp hơn ~10 điểm (69.44 so với 79.14), và parity UFLD trên máy chỉ 0.883 (FAIL, so với CLRNet 0.990). UFLD giữ làm dự phòng.
- **F1 fp32 0.7934** ở dòng int8 là bản ONNX điện thoại (crop của app, decode của app), khác bản PyTorch (79.14) nên hai số không so trực tiếp.
- **Batch 16 của CLRNet:** config chỉ ghi batch 16 (paper 24) với cùng LR 6e-4; lý do ghi trong log là thiếu RAM của WSL khi nạp dữ liệu, không phải VRAM. Mức chênh −0.44 ± 0.23 (t một mẫu ≈ 3.3, df = 2, p ≈ 0.08) chưa đủ để kết luận là do batch.

Hình: lane_charts/t2_s_latency_size.png.

Kết luận khả thi cho Task 3 (nói thẳng):
- **Định nghĩa real-time:** nhóm dùng hai mức.
  - Gate H2 của khối lane + loại vạch: tổng p95 các stage ≤ 66 ms (≈ 15 fps). Ngưỡng do nhóm tự chọn để cảnh báo lệch làn kịp ở tốc độ cao tốc, không lấy từ tiêu chuẩn ISO.
  - Gate INT-01 của toàn pipeline (lane + object + depth): ≥ 29.5 fps và e2e p95 ≤ 66 ms (camera 30 fps).
- **PC RTX 5060 Ti:** khối lane + loại vạch đạt gate H2 ở bản tối ưu (bản tham chiếu FAIL), nhưng **chưa đạt 30 fps**.
- **RTX 4060 laptop (máy đích của Task 3): chưa khả thi real-time.** Riêng lane đã mất ~36 ms/khung, vượt ngân sách 33.3 ms của 30 fps. Cả pipeline chỉ 14–18 fps, INT-01 FAIL ở cả 4 run. Lane là một trong các nút cổ chai, cùng với object, mask và depth. Chênh với 8.5 ms trên 5060 Ti (~4 lần) chưa được tách nguyên nhân: trong INT-01, lane chạy ONNX Runtime (CUDA EP, có fallback CPU) và chia GPU với 3 model khác, còn 8.5 ms là PyTorch chạy riêng trên GPU khác. Cần đo cô lập khối lane trên 4060 (Task 3).
- **Điện thoại A73: không real-time.** fp32 ~2.4–2.6 fps, int8 đo được ~3.7 fps, tức chậm hơn gate 66 ms khoảng 4–6 lần. Mục tiêu Task 3 ≥ 10 fps cần thêm NNAPI/GPU delegate và giảm độ phân giải; int8 một mình không đủ.
- **Trạng thái số đo:**
  - Các số trên RTX 5060 Ti đo trên máy phát triển (benchmark scope final_rtx5060_ti), không phải máy đích.
  - Số RTX 4060 là đo FINAL của INT-01 cho cả pipeline. Chưa có đo riêng khối lane + loại vạch trên 4060 (Task 3).

## 4. Kết luận

- Phát hiện làn: tái lập 3 paper (test 3 seed: UFLD +1.04, LaneATT −0.18, CLRNet −0.44 điểm). CLRNet-R18 tốt nhất trên cả val và test (79.14 ± 0.23) và nhanh, được chọn.
- Loại vạch:
  - trên tập A73 (1 tuyến quốc lộ, 649 biên, gồm điện thoại ban ngày 531, dashcam ban đêm 110 và hoàng hôn 8 biên): GO (0.991; ban đêm riêng 0.973; 100 biên ẩn gợi ý 0.99). Chỉ tính trên frame có làn ego (coverage cả chuỗi 0.54 biên), chưa đại diện cho đường đô thị Việt Nam;
  - trên BDD: NO-GO (0.946, thiếu 0.004).
  - Lỗi nguy hiểm (liền → đứt) chiếm 5.1% số biên liền của BDD test (2.6% tổng số biên).
  - Oversampling không tạo khác biệt đo được: C16U (không oversample) 0.989 bằng C16 trên A73 (McNemar p = 1.00).
  - C16 hơn C14 8.5 điểm trên BDD, nhưng trên A73 (so ghép cặp) chỉ 0.989 so với 0.986, p = 0.69: chưa chứng minh được cải thiện trên dữ liệu Việt Nam.
- Cán vạch: theo F1 frame đạt trên 3 map CARLA chưa thấy (Town12 chỉ theo điểm ước lượng); theo sự kiện, bỏ sót gần như không có (1/62) nhưng báo thừa khi áp sát vạch làm Town13 (0.727) và Town13x (0.881) dưới ngưỡng; thất bại Town07 (cua hẹp vạch vàng đôi).
- Đổi làn trên đường thật: pipeline chạy được trên PC và điện thoại (parity PASS). Theo protocol, G3 FAIL. Các số post-hoc: G1 và G4 đạt cả ở cận dưới CI, G2 và G3 chưa được chứng minh. Báo động sai ≈ 4.1/giờ trên 11 phiên (cận dưới).
- Khả thi: trên RTX 5060 Ti khối lane + loại vạch đạt gate 66 ms của nhóm ở bản tối ưu; trên máy đích RTX 4060 cả pipeline chỉ 14–18 fps (INT-01 FAIL cả 4 run, riêng lane ~35 ms/khung); điện thoại ~2.4–3.7 fps. Chưa real-time trên phần cứng đích.
- Hạng mục khó nhất: **ground truth đổi làn trên đường thật** (chưa có nhãn mù của người) và **tốc độ trên điện thoại**.

## 5. Hạn chế

1. Không có κ giữa hai người cho bất kỳ tập nào. Chỉ có κ LLM–người (0.758 khi ẩn gợi ý).
2. Nhãn đổi làn là silver (LLM duyệt). Tập test đổi làn đã chấm 4 lần, nên số PASS là post-hoc.
3. Dữ liệu offline chỉ gồm 1 ngày, 1 xe, 1 tuyến (TP.HCM – Vũng Tàu).
4. H3 v2 chỉ chấm trên 340/597 frame mà CLRNet tìm được làn ego. Coverage thật của cả chuỗi là 0.54 biên.
5. Lớp vạch hỗn hợp gần như không có trong test, nên chưa đo được.
6. Màu vạch (trắng/vàng) chỉ đúng 0.772, nên báo cáo chỉ claim loại vạch.
7. Town07 vẫn FAIL. Lỗi vạch vàng đôi trên cua hẹp chưa sửa.
8. Latency: số trên 5060 Ti đo trên máy phát triển; trên RTX 4060 đã có đo FINAL của INT-01 cho cả pipeline (FAIL), nhưng chưa có đo riêng khối lane + loại vạch; trên A73 đã ghi thermal status và nhiệt độ pin (b5_a73_latency_v1.json) nhưng chưa ghi số thread và governor.
9. Tập test BDD chỉ gồm ảnh dựng được làn ego (3.637/9.863 ảnh), nên không đại diện cho mọi ảnh đường. Nhiễu nhãn BDD chưa đo.
10. Tuyến A73 là quốc lộ / cao tốc, ít vạch đôi và vạch hỗn hợp; chưa có đường đô thị, đường nông thôn, mưa lớn.
11. Bộ phát hiện làn (CLRNet) chỉ có F1 trên CULane (Trung Quốc); chưa có nhãn biên làn trên dữ liệu Việt Nam. Bằng chứng gián tiếp duy nhất: trên 597 frame A73, CLRNet dựng được làn ego ở 340 frame (57%).
12. CARLA: mỗi map one-shot chỉ có 12 episode cán vạch; CI95 của Town12 (0.834–0.993) chứa ngưỡng 0.90 (Bảng 8). Gate được đặt theo F1 frame; tính theo sự kiện (Bảng 9), Town13 (0.727) và Town13x (0.881) dưới 0.90 vì báo thừa khi xe áp sát vạch 4–14 cm.
13. Đổi làn chưa có số theo nhóm con (trái/phải, ngày/đêm, theo phiên) kèm CI; chỉ có tổng 70 sự kiện (35 trái / 35 phải) và số đếm theo phiên (per_session_counts.png).
14. Tái lập: code, seed, config, lệnh chạy, SHA checkpoint và phiên bản môi trường của mọi số chính đã được đưa vào repo (nhánh lane/task2-repro-20261025, thư mục docs/reports/task2/Task2_Lane/: README.md, provenance/lane_run_provenance.md, provenance/configs/). Checkpoint và dữ liệu không đưa vào git (theo luật dự án), chỉ định danh bằng SHA-256. Dữ liệu A73 và checkpoint không công bố. CLRNet resume nhiều lần, chưa kiểm tính tất định. Kết quả đổi làn phụ thuộc nhãn silver và commit scorer/voter, người ngoài không tái lập độc lập được.
15. Đóng góp của nhóm nằm ở pipeline loại vạch và cán/đổi làn, nhưng phần đổi làn chưa có baseline đơn giản để so (ví dụ luật ngưỡng độ lệch ngang, hoặc bản bỏ trạng thái UNKNOWN), nên chưa đo được pipeline hơn cách đơn giản bao nhiêu. Phát hiện làn (V1) là model có sẵn từ paper.

## 5b. Quyền riêng tư và pháp lý

- **Dữ liệu tự thu (A73, dashcam):** có thể chứa mặt người đi đường, biển số xe và vị trí GPS của người lái. Đây là dữ liệu cá nhân theo Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15 (hiệu lực từ 01/01/2026), hướng dẫn bởi Nghị định 356/2025/NĐ-CP ban hành 31/12/2025, hiệu lực cùng ngày với Luật và thay thế Nghị định 13/2023/NĐ-CP (nguồn: thuvienphapluat.vn, bản toàn văn Nghị định 356/2025; EY Vietnam legal alert 03/2026).
- **Biện pháp đang áp dụng:**
  - video gốc và GPS lưu trên máy của nhóm và Google Drive của nhóm (dịch vụ đám mây ở nước ngoài, chia sẻ giới hạn cho thành viên, không công khai, không mã hoá riêng), không công bố. Lưu trên Drive cũng là chuyển dữ liệu ra nước ngoài và chưa có hồ sơ đánh giá tác động;
  - báo cáo chỉ đưa biểu đồ và ảnh overlay; ảnh overlay đường thật chưa được kiểm mặt/biển số một cách có hệ thống, sẽ làm mờ trước khi nộp bản cuối;
  - ảnh dataset không đưa cho công cụ viết code (Cursor).
- **Ảnh gửi cho LLM:** khung hình A73 đã được gửi cho Claude (Anthropic, máy chủ ở nước ngoài) để gán nhãn silver: khoảng 216 window × 5 khung = 1.080 khung cho đổi làn, cộng 597 frame có gợi ý loại vạch, tổng khoảng 1.700 khung (chưa trừ trùng). Đây là chuyển dữ liệu cá nhân cho bên xử lý ở nước ngoài. Nhóm **chưa** làm mờ mặt / biển số trước khi gửi, và chưa lập hồ sơ đánh giá tác động chuyển dữ liệu ra nước ngoài theo Luật 91/2025/QH15. Nhóm ghi nhận đây là thiếu sót nghiêm trọng. Từ nay ngừng gửi khung hình chưa làm mờ cho dịch vụ bên ngoài cho đến khi làm mờ xong.
- **Trạng thái làm mờ:** nhóm đã tải công cụ làm mờ mặt và biển số của Meta (EgoBlur) nhưng **chưa áp dụng**. Sẽ làm ở Task 3, trước mọi lần gửi ảnh ra ngoài hoặc công bố.
- **Căn cứ thu thập:** video do thành viên nhóm tự lái và tự ghi trên đường công cộng. Không có văn bản đồng ý của người trong xe, và người đi đường không được thông báo. Mục đích, thời hạn lưu và người được truy cập chưa được ghi thành văn bản. Đây là thiếu sót hiện tại, không chỉ là việc của Task 3.
- **Việc cần làm (Task 3):**
  - làm mờ mặt và biển số trước khi lưu lâu dài hoặc gửi ra ngoài;
  - đặt thời hạn lưu trữ;
  - ghi rõ mục đích nghiên cứu.
- **Dataset công khai:**
  - BDD100K: giấy phép (LICENSE.txt đi kèm bộ nhãn) cho phép dùng cho giáo dục, nghiên cứu, phi lợi nhuận, với điều kiện giữ thông báo bản quyền khi phân phối. Nhóm không phân phối lại ảnh hay nhãn; model train trên BDD chỉ dùng nội bộ cho nghiên cứu; báo cáo trích dẫn Yu et al., CVPR 2020.
  - CULane: chỉ dùng cho nghiên cứu; không phân phối lại; trích dẫn Pan et al., AAAI 2018 (SCNN).
  - CARLA: code MIT, assets CC-BY (theo README của repo CARLA). Unreal Engine có giấy phép riêng của Epic. Nhóm chỉ dùng ảnh render cho nghiên cứu, ghi nguồn CARLA.

## 6. Kế hoạch Task 3

1. **Tập test đổi làn mới:** 2 thành viên gán nhãn mù trên các phiên A73 chưa dùng, không lấy ứng viên từ detector. Đo κ người–người trên ≥ 100 window.
2. **Giảm báo động sai:** thêm điều kiện hoàn tất đổi làn và tắt cảnh báo trong giao lộ. Đo báo sai/giờ trên ≥ 1 giờ video có nhãn.
3. **Town07:** thêm dữ liệu cua hẹp vạch vàng đôi, chấm lại một lần.
4. **Điện thoại:** CLRNet int8 (đã đo ~3.7 fps) + NNAPI/GPU delegate + giảm độ phân giải. Mục tiêu ≥ 10 fps cho lane. Đo có log trạng thái máy (thread, governor, nhiệt độ).
5. **RTX 4060:** đo riêng khối lane + loại vạch (INT-01 hiện FAIL); tối ưu luật C4 (19 ms, Python) và chạy lane mỗi 2 khung nếu cần.
6. **Loại vạch:** train lại với lấy mẫu tự nhiên (theo ablation 1.4), chấm trên tập A73 mới; thêm nhãn biên làn trên A73 để đo F1 detector ở miền Việt Nam.
7. **Quyền riêng tư:** chạy EgoBlur (Meta) làm mờ mặt và biển số cho toàn bộ ảnh A73 trước khi lưu lâu dài hoặc gửi ra ngoài.

## Phụ lục A — Trả lời câu hỏi phản biện

### Giai đoạn 1: Dữ liệu

**Dữ liệu offline có bao nhiêu mẫu?**
- Tổng cộng 15 clip điện thoại (259 phút) và 201 clip dashcam (161 phút).
- Phần Lane dùng:
  - 597 frame có nhãn người (H3 v2; 649 biên chấm được);
  - 15 phiên điện thoại (tổng 259 phút, mỗi phiên tối đa 20 phút) ở 10 fps cho đổi làn; 11 phiên test = 2.95 giờ, trong đó 216 window có nhãn silver.
- Không dùng dữ liệu offline để train.

**Mất cân bằng định lượng hay định tính?**
- Định lượng (Bảng 2): đứt-đơn 28.554 (48.4%), liền-đơn 23.004 (39.0%), liền-đôi 6.465 (11.0%), hỗn hợp 957 (1.6%). Imbalance ratio 29.8 : 1.
- CULane test: normal 27.7% so với curve 1.2% (≈ 23 : 1).

**Chia Train/Val/Test trước hay sau oversampling?**
- Chia trước, theo chỉ số ảnh BDD và theo phiên A73.
- Oversampling chỉ áp dụng trên train; calibration và test giữ phân bố gốc (mục 1.4).

**Có kiểm trùng lặp giữa các tập không?**
- Có (mục 1.2.1). CULane: 0 video dùng chung. Kiểm theo nội dung ảnh: bước 1 quét toàn bộ 34.680 ảnh test (hash 64-bit), 726 ảnh bị đánh dấu; kiểm lại 726 ảnh đó bằng hash 256-bit thì 0 ảnh còn giống train. 0 tài xế dùng chung; val có 2 ảnh gần trùng do 1/54 video quay nối tiếp một clip train.
- BDD: chia theo khoảng chỉ số ảnh, không có ảnh ở hai split; kiểm hash test so với train + calibration: 294 ảnh bị đánh dấu ở bước 1, bước 2 không cặp nào ≤ 5/256 (gần nhất 19, xem tận mắt là hai cảnh khác nhau). A73: chia theo phiên; không model nào train trên A73.

**Nhãn do ai gán, kiểm chất lượng thế nào?**
- 1 người (Quân) gán loại vạch A73, có gợi ý của LLM; 15% ảnh bị ẩn gợi ý để đo độ dẫn dắt.
- κ LLM–người 0.758 (ẩn gợi ý). Độ đúng của model trên 100 biên ẩn gợi ý (0.99) bằng phần có gợi ý (0.991). Không có κ người–người; đây là hạn chế đã nêu, sẽ làm ở Task 3.

**Vì sao chọn kỹ thuật xử lý mất cân bằng này?**
- Oversampling không đổi loss nên so sánh được trực tiếp.
- Ablation 3 seed cho thấy nó không giúp liền/đứt (macro recall 0.929 ± 0.007 so với 0.945 ± 0.003), vì hai lớp chính đã cân. Không đo được tác dụng lên lớp hỗn hợp (test không có mẫu). Nhóm sẽ bỏ oversampling ở lần train sau.

### Giai đoạn 2: Baseline

**Thấp hơn paper bao nhiêu?** Bảng 4/5 (test, 3 seed): UFLD +1.04 ± 0.10, LaneATT −0.18 ± 0.39, CLRNet −0.44 ± 0.23 điểm F1. LSTR −14.26 so với README (chưa hội tụ).

**Nguyên nhân chênh lệch?** Bảng 5, đã phân loại a–d. Có bằng chứng: LaneATT là dao động seed (paper nằm trong khoảng 3 seed); LSTR chưa hội tụ (log train). Chưa đủ kết luận: CLRNet thấp hơn ở cả 3 seed (−0.44 ± 0.23, p ≈ 0.08 với n = 3), nghi do batch 16 nhưng chưa kiểm. Chưa tách được: UFLD cao hơn ở cả 3 seed (+1.04 ± 0.10), không phải do seed và không có rò rỉ.

**Chạy mấy lần, seed nào?** Cả 3 model chính: 3 seed (17, 29, 43), báo mean ± std trên cả val và test. RESA, LSTR, Canny chỉ 1 seed (baseline phụ).

**Baseline đã tune công bằng chưa?** Cả 3 model dùng recipe chính thức của tác giả. Nhóm không tune thêm model nào, kể cả V1. Vì recipe khác nhau (epoch, input, optimizer), so sánh là giữa hệ thống hoàn chỉnh, không cô lập được riêng kiến trúc.

**Nếu cao hơn paper?** UFLD cao hơn 1.04 ± 0.10 điểm ở cả 3 seed. Đã kiểm rò rỉ (mục 1.2.1, 2.3): test không dùng chung tài xế/video với train, 726 ảnh test bị đánh dấu ở bước 1 đều không giống train khi kiểm bằng hash 256-bit, test không dùng để chọn. Các kiểm tra đã làm không phát hiện rò rỉ (giới hạn phương pháp ở mục 1.2.1); nguyên nhân còn lại nhiều khả năng là khác biệt cài đặt, chưa tách được.

### Giai đoạn 3: Proposed method

**V1 có tín hiệu cải thiện không, ở chỉ số nào, bao nhiêu?** Có. F1 test (3 seed): V1 79.14 ± 0.23 so với B2 74.95 ± 0.39 (+4.19 điểm) và B1 69.44 ± 0.10 (+9.70 điểm). Trên val: 79.89 ± 0.43 so với 76.78 ± 0.77 và 74.28 ± 0.41. Nhanh tương đương (8.5 ms) và nhỏ hơn UFLD gần 4 lần (11.8 M so với 44.5 M params). Phần loại vạch: tính UNKNOWN là sai, C16 0.927 so với C14 0.842 trên cùng 7.209 biên test BDD (+8.5 điểm).

**Có ý nghĩa thống kê không?** CLRNet so với LaneATT trên test: +4.19 điểm, sai số chuẩn 0.26, Welch t ≈ 16 (df ≈ 3.2, p < 0.001); trên val: +3.11, t = 6.1. Mỗi bên chỉ 3 seed nên p-value chỉ mang tính tham khảo, nhưng thứ hạng giữ nguyên ở từng seed. Loại vạch C16 so với C14: trên BDD test +8.5 điểm (UNKNOWN tính là sai), lớn hơn nhiều so với CI ±0.9–1.2 điểm, nhưng là so sánh không ghép cặp. Kiểm định ghép cặp McNemar làm được trên A73 (649 biên): C16 0.989 so với C14 0.986, 4 : 2 biên, p = 0.69, tức **không có khác biệt có ý nghĩa** trên dữ liệu Việt Nam (cả hai gần trần). Như vậy cải thiện của C16 chỉ được chứng minh trên BDD. C16b vượt 0.95 chỉ +0.002, không có ý nghĩa.

**V2 sửa lỗi nào của V1?** Bảng 7: mỗi dòng ghi lỗi quan sát → giả thuyết → thay đổi → kết quả. Ví dụ:
- C13 sai trên ảnh thật (0.737) → giả thuyết domain gap → thêm BDD → 0.920.
- Veto sơn loại nhầm vạch mờ → bỏ veto → macro recall 0.865 → 0.930.

**Ablation đã tách đóng góp từng thành phần chưa?** Một phần (Bảng 12). Các dòng oversampling, veto sơn, τ, voter và detector cô lập được một yếu tố. Còn C13 → C14 → C15 đổi nhiều thứ cùng lúc (dữ liệu, số seed, veto) và đo trên các tập khác nhau, nên chưa tách được. Riêng oversampling đã được kiểm thêm ngoài calibration: trên 649 biên A73, C16U (không oversample) 0.989 bằng C16 0.989, McNemar ghép cặp p = 1.00. Oversampling không tạo khác biệt đo được trên dữ liệu Việt Nam.

**Failure case ngẫu nhiên hay cherry-pick?** Phân nhóm trên **toàn bộ** lỗi (mục 3.7):
- 39.621 lỗi CULane;
- 676 lỗi loại vạch;
- 13 event đổi làn.

- 16 báo thừa cán vạch trên CARLA (Town13/13x) khi đếm theo sự kiện (Bảng 9): 100% xảy ra khi xe áp sát vạch 4–14 cm mà không cán. F1 theo frame che lỗi này.

Hình minh hoạ CARLA chỉ là ví dụ của nhóm lỗi đã đếm.

**Kết luận khả thi dựa trên số nào?** Bảng 13: latency (có ghi phương pháp, p50/p95, có tiền/hậu xử lý) và kích thước đo thực tế trên RTX 5060 Ti, RTX 4060 laptop và Samsung A73. Kết luận: trên RTX 5060 Ti khối lane + loại vạch đạt gate 66 ms của nhóm ở bản tối ưu (bản tham chiếu FAIL 80.53 ms), chưa đạt 30 fps; trên RTX 4060 (máy đích) cả pipeline chỉ 14–18 fps, INT-01 FAIL; điện thoại chưa real-time (~2.4–3.7 fps).

## Phụ lục B — Bảng tự đánh giá (theo mẫu của thầy)

| Hạng mục | Chưa làm | Đang làm | Xong | Bằng chứng |
|---|---|---|---|---|
| Bảng thống kê nguồn dữ liệu | | | ✓ | Bảng 1; integrity_v1.json, a73_clips_v1.json |
| Quy trình làm sạch và gán nhãn | | ✓ (thiếu κ người–người, nhãn đổi làn còn là silver) | | mục 1.2, t2_b_flow.png, kappa_v1.json, culane_near_dup*.json, bdd_near_dup.json |
| Phân tích mất cân bằng (định lượng) | | | ✓ | Bảng 2; imbalance_ablation_v1.json |
| Xử lý mất cân bằng, biểu đồ trước/sau | | | ✓ | mục 1.4, lane_imbalance_before_after.png (chỉ cho loại vạch; CULane giữ nguyên recipe, có lý do) |
| Baseline 1 chạy xong | | | ✓ | UFLD-R18 3 seed: test 69.44 ± 0.10 (lane_seed_results.json) |
| Baseline 2 chạy xong | | | ✓ | LaneATT-R18 3 seed: test 74.95 ± 0.39 |
| Bảng Paper vs Thực nghiệm | | | ✓ | Bảng 4, t2_h_lane_paper.png; provenance từng run: docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.md |
| Gap Analysis | | | ✓ | Bảng 5 |
| Proposed V1 chạy xong | | | ✓ | CLRNet-R18 + loại vạch C16 + cán vạch FT1r4 |
| Failure case analysis | | | ✓ | mục 3.7, lane_failure_groups.json, lane_failure_examples.png (ca lỗi cụ thể); Bảng 9, carla_event_f1.json |
| V2 (và các bản tiếp theo) | | | ✓ | Bảng 7 (C13 → C16b, FT1r2 → FT1r4) |
| Bảng ablation tổng hợp | | ✓ (C13 → C15 đổi nhiều thứ cùng lúc, chưa cô lập) | | Bảng 12; c16u_h3v2_posthoc_v1.json (oversampling kiểm ngoài trên A73) |
| Đánh giá latency / model size | | | ✓ | Bảng 13 (5060 Ti, 4060, A73) |
| Slide 18–25 trang | | ✓ | | slide chung của nhóm đang làm |
| (RAG) Docker, microservices, CI/CD | — | — | — | không áp dụng (đề tài không phải RAG) |
| (Nếu có) Paper Springer 6–8 trang | ✓ | | | chưa viết |

Hạng mục khó nhất: ground truth đổi làn trên đường thật (cần 2 người gán nhãn mù) và chạy real-time trên điện thoại.

## Phụ lục C — Nguồn số liệu

Toàn bộ script, config, seed, lệnh chạy và bảng SHA của các run nằm trong repo: nhánh lane/task2-repro-20261025, thư mục docs/reports/task2/Task2_Lane/ (hướng dẫn tái lập trong README.md; đường dẫn lane_charts/ trong bài tương ứng thư mục analysis/).

| Mã | File |
|---|---|
| integrity | docs/reports/task2/Task2_Report_charts/data/integrity_v1.json |
| a73 | docs/reports/task2/Task2_Report_charts/data/a73_clips_v1.json |
| culane_manifest | report_manifest_v7.json (ed_task2_report_20261003) |
| dedup | lane_charts/culane_near_dup.json, lane_charts/culane_near_dup_verify.json, lane_charts/bdd_near_dup.json |
| kappa | docs/reports/task2/Task2_Report_charts/ch5_assets/kappa_v1.json |
| imbalance | E:/FA26AI71_Quan/artifacts/lane/intrusion_next/dz_rv3_h3_bdd_20261003/imbalance_ablation_v1/imbalance_ablation_v1.json |
| seeds_val | E:/FA26AI71_Quan/artifacts/lane/comparison/validation_review1/lane_confirmation_runs.csv |
| seeds_test | E:/FA26AI71_Quan/artifacts/experiments/{ufld_screen_seed17, ufld_confirm_seed29, ufld_confirm_seed43, laneatt_screen_seed17, laneatt_confirm_seed29, laneatt_confirm_seed43, clrnet_screen_seed17, clrnet_confirm_seed17, clrnet_confirm_seed29, clrnet_confirm_seed43}/finalization/test_evaluation_report.json (checkpoint chọn trên val: validation/checkpoint_selection.json) |
| ufld_new_seeds | train: D:/FA26AI71_lane_seeds/ufld_seed29, ufld_seed43 (train.log, checkpoint); test: E:/FA26AI71_Quan/artifacts/experiments/{ufld_confirm_seed29, ufld_confirm_seed43}/finalization/test_evaluation_report.json |
| paper | docs/reports/task2/Task2_Report_charts/data/paper_values_v1.json |
| marking_test | …/dz_rv3_h3_bdd_20261003/test_C16_metrics.json, decision_h3_v1.json |
| h3b | …/gb_rv3_h3b_tau_20261015/decision_h3b_v1.json |
| h3v2 | …/fg_rv3_h3v2_a73_20261015/decision_h3v2_v1.json |
| carla_event | lane_charts/carla_event_f1.json (script carla_event_f1.py) |
| c14_a73 | E:/FA26AI71_Quan/artifacts/lane/intrusion_next/hd_h3v2_c14_posthoc_20261027/c14_h3v2_posthoc_v1.json (script score_c14_h3v2.py) |
| c16u_a73 | E:/FA26AI71_Quan/artifacts/lane/intrusion_next/hc_h3v2_c16u_posthoc_20261025/c16u_h3v2_posthoc_v1.json (script score_c16u_h3v2.py) |
| carla_ci | lane_charts/carla_map_ci.json (từ <map>_metrics_FT1r4_v1.json + <map>_ci_v1.json) |
| carla | decision_v1.json của từng map (dm_town12, dp_town11, ds_town13, du_town13x, …); ch5_assets/t3_ft1r4_dev |
| lane_events | E:/FA26AI71_Quan/artifacts/validation_v3/lane_events/ (summary.md, score_test_v2, g5, review_test) |
| failures | lane_charts/lane_failure_groups.json |
| loss | lane_charts/lane_loss_curves.json |
| sizes | docs/reports/task2/Task2_Report_charts/ch5_assets/model_sizes_v1.json |
| latency | experiments/{run}/finalization/runtime/*_runtime.json; lane_confirmation_runs.csv; vault rv3-h2-end-to-end-latency; validation_v1/report/summary.md; ch5_assets/int8_clrnet |
| imbalance_chart | lane_charts/lane_imbalance_before_after.json (+ .py) |
| commit từng kết quả test | trường git_revision trong mỗi test_evaluation_report.json (vd LaneATT seed 17: fcd3b5d), cùng checkpoint_sha256 và config_sha256 |
| code / commit | lane eval: E:/FA26AI71_Quan/lane_worktree (nhánh lane/validation-v1, scripts/finalize_quan_lane_culane.py, freeze_quan_lane_checkpoint.py); lane events: E:/wt_cursor_proto (nhánh feature/adas-prototype-v1, protocol b208b0f + 4cf22e3, scorer 6aafd5f, voter fix 76a4993, live fix f4332e7); seed: run_seeded_python.py (seed 17/29/43) |

## Phụ lục D — Các thay đổi sau phản biện thử

Trước khi nộp, báo cáo được chấm thử 5 vòng. Mỗi vòng có 3 người chấm độc lập (phương pháp/thống kê, dữ liệu/đạo đức, số liệu/triển khai), mỗi vòng là người mới, không xem kết quả vòng trước. Sau mỗi vòng nhóm sửa bài rồi mới chấm vòng sau.
- Điểm trung bình theo vòng (thang 10): 5.5 → 5.8 → 6.0 → 6.5 → 5.8. Vòng 5 chấm theo góc mới (tính tái lập và câu hỏi bảo vệ), nên điểm giảm không có nghĩa bài kém đi.
- Tổng 129 nhận xét: 119 đã sửa hoặc ghi rõ thành hạn chế, 10 còn mở.

Thí nghiệm và phân tích bổ sung trong quá trình sửa (không train lại model nào, không mở lại test CULane/BDD):

| Nội dung | Kết quả | Ảnh hưởng tới kết luận | Nguồn |
|---|---|---|---|
| Kiểm trùng lặp BDD test so với train + calibration (dHash 2 bước) | 294 ảnh bị đánh dấu ở bước 1; bước 2 không cặp nào ≤ 5/256 (gần nhất 19, xem tận mắt: hai cảnh đêm khác nhau) | không phát hiện rò rỉ ở BDD | bdd_near_dup.json |
| CI95 theo map CARLA (bootstrap theo episode) | Town12 0.834–0.993 chứa ngưỡng 0.90 | Town12 chỉ PASS theo điểm ước lượng | carla_map_ci.json (Bảng 8) |
| F1 cán vạch theo sự kiện | Town12 0.917, Town11 1.000, **Town13 0.727**, **Town13x 0.881**; 1 bỏ sót / 62 sự kiện; 16 báo thừa đều khi áp sát vạch | Town13/13x dưới ngưỡng khi tính theo sự kiện; thêm hướng sửa | carla_event_f1.json (Bảng 9) |
| C14 chấm trên A73 H3 v2, ghép cặp với C16/C16b (hàm C14 tái tạo 0/7.182 biên lệch trên BDD val) | C14 0.986, C16 0.989; McNemar p = 0.69 | cải thiện C16 so với C14 không lặp lại trên dữ liệu Việt Nam | c14_h3v2_posthoc_v1.json |
| C16U (không oversample) chấm trên A73 H3 v2, ghép cặp với C16/C16b | 0.989 = C16; McNemar p = 1.00 (với C16), 0.63 (với C16b) | oversampling không tạo khác biệt trên dữ liệu Việt Nam | c16u_h3v2_posthoc_v1.json |
| Nguồn của recall đổi làn | 63/70 sự kiện chỉ nằm trong window do detector đề xuất; recall độc lập 7/7 (CI95 0.65–1.00) | recall 0.986 là ước lượng lạc quan | mục 3.4 |
| Nhóm con loại vạch BDD | yếu nhất: mưa 0.930, tuyết 0.928 | thêm bảng nhóm con | test_C16_metrics.json |
| Khả thi trên máy đích | RTX 4060: INT-01 FAIL cả 4 run (14.3–18.1 fps); H2 bản tham chiếu FAIL 80.53 ms | chưa real-time trên máy đích | int01_a73_30fps_4060.json, decision_h2_v1.json |

Các điểm còn mở, nhóm chuẩn bị trả lời bằng lời khi bảo vệ:
1. Test đổi làn đã chấm 4 lần. Kết quả chính thức là lần 1 (G3 0.94 FAIL); các lần sau là post-hoc.
2. Báo động sai: 4.1/giờ (cận dưới, toàn bộ 11 phiên) và 32/giờ (40 window ngẫu nhiên); nếu tính 13 event trong window "không chắc" thì precision 0.734.
3. Các gate (0.95 loại vạch, 0.90 cán vạch, 66 ms) do nhóm tự đặt; gate loại vạch tính trên biên được phủ nên cần đọc cùng độ đúng toàn bộ (0.927).
4. p-value với 3 seed chỉ mang tính tham khảo; thứ hạng giữ nguyên ở từng seed.
5. Chưa đo cô lập CLRNet trên RTX 4060; chưa có bằng chứng lưu trữ cho các biện pháp quyền riêng tư (quyền chia sẻ Drive, EgoBlur).
