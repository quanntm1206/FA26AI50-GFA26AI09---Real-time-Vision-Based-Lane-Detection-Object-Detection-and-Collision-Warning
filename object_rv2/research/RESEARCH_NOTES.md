# Object RV2: ghi chú nghiên cứu

Ngày: 2026-10-02. Phạm vi: chọn và so sánh detector cho nhánh Object của hệ ADAS FA26AI71. Detector phải chạy song song với Lane (UFLD-R18 ONNX) và Depth (Depth Anything V2 Metric Small).

Quy ước evidence: số liệu **công bố** (paper/docs) để ở bảng riêng. Số liệu **nhóm đo** chỉ có sau khi 3 máy chạy xong. Không trộn hai loại trong cùng một bảng xếp hạng.

## 1. Ba họ model: khác nhau ở đâu

| Họ | Nguồn | Điểm kiến trúc chính | Hậu xử lý |
|---|---|---|---|
| YOLOv8 (2023) | Ultralytics, `@software{yolov8_ultralytics}` v8.0.0, AGPL-3.0 | Backbone/neck C2f, head tách nhánh (decoupled), anchor-free, TAL assigner | Cần NMS |
| YOLOv10 (2024) | Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024, arXiv:2405.14458 | Consistent dual assignments (one-to-many lúc train, one-to-one lúc infer); thiết kế tổng thể hướng hiệu quả/độ chính xác (rank-guided block, large-kernel conv, partial self-attention) | **Không cần NMS** (end-to-end) |
| YOLO11 (2024-09-27) | Ultralytics, `@software{yolo11_ultralytics}` v11.0.0, AGPL-3.0 | Block C3k2, module attention C2PSA; ít tham số hơn v8 ở cùng scale | Cần NMS |

Số liệu công bố trên COCO val2017, input 640 (docs.ultralytics.com/models/{yolov8,yolov10,yolo11}, truy cập 2026-10-02):

| Model | mAP50-95 | Params (M) | FLOPs (G) | Latency công bố |
|---|---:|---:|---:|---|
| YOLOv10n | 38.5 | 2.3 | 6.7 | 1.84 ms (theo paper YOLOv10) |
| YOLO11n | 39.5 | 2.6 | 6.5 | 1.5 ms T4 TensorRT10 |
| YOLOv8n | 37.3 | 3.2 | 8.7 | 0.99 ms A100 TensorRT |
| YOLOv10s | 46.3 | 7.2 | 21.6 | 2.49 ms |
| YOLO11s | 47.0 | 9.4 | 21.6 | 2.5 ms T4 TensorRT10 |
| YOLOv8s | 44.9 | 11.2 | 28.6 | 1.20 ms A100 TensorRT |

Ba cột latency đo trên ba phần cứng khác nhau (T4, A100, setup của paper YOLOv10), nên **không so sánh được với nhau**. Chính vì vậy package có `benchmark_latency.py`, đo cả 6 model trên **cùng một máy**.

**Thứ tự nhẹ → nặng** (theo params ở cùng scale, áp dụng cho cả n và s): YOLOv10 < YOLO11 < YOLOv8. Xếp theo FLOPs ở scale n thì 11n (6.5) < v10n (6.7), tức thứ tự khác đi. Package chọn params làm tiêu chí và ghi rõ điều này trong `protocol.json`.

## 2. Thiết kế thí nghiệm cho paper (so sánh công bằng)

- **Dataset:** BDD100K detection, split chính thức: train 69.863 ảnh có annotation, val 10.000. Test không có nhãn công khai nên không dùng. 10 class theo thứ tự canonical của repo. Trích dẫn: Yu et al., *BDD100K*, CVPR 2020, doi:10.1109/CVPR42600.2020.00263.
- **Hyperparameter khóa chung** (`common/protocol.json`): imgsz 640, 50 epochs, patience 10, batch 16 (nbs 64), SGD lr0 0.01, seed 17, `deterministic=True`, augmentation `shared_bdd100k_v1` lấy từ repo. Không dùng `optimizer=auto`, vì chế độ này chọn optimizer/lr khác nhau tùy số iteration.
- **Init:** COCO-pretrained chính thức của từng họ. Đây là cách dùng thực tế, và cả ba họ đều có checkpoint cùng loại.
- **Phân máy:** mỗi máy train **một họ** (n rồi s). So sánh n với s trong cùng họ là cùng phần cứng. mAP không phụ thuộc phần cứng khi protocol giống nhau. Latency **chỉ** lấy từ benchmark trên một máy chung.
- **Metric báo cáo:**
  - mAP50-95, mAP50, P, R, AP theo class (rider, train, motorcycle là các class hiếm của BDD100K)
  - params, GFLOPs, kích thước file
  - latency p50/p95 end-to-end (preprocess + infer + NMS nếu có), batch 1, FP16
  - throughput khi chạy cùng Lane + Depth (mục 3)
- **Giới hạn và threat:**
  - Một seed, nên chưa có khoảng tin cậy. Nếu còn thời gian, chạy thêm seed 29/43 cho model được chọn.
  - Tương thích của YOLOv10 trong Ultralytics phụ thuộc phiên bản. Pin `ultralytics==8.4.171`, bản mới nhất trên PyPI ngày 2026-10-02.
  - Latency của model NMS-free (v10) và model có NMS phải đo **end-to-end**, không chỉ thời gian forward. Nếu không, so sánh sẽ có lợi cho v8/v11.
  - mAP trên COCO không chuyển thẳng sang BDD100K: domain là dashcam, nhiều vật nhỏ (traffic light/sign), có cảnh đêm.

## 3. Chạy song song Lane + Object + Depth

**Hiện trạng repo:** `src/adas_baselines/pipeline.py` chạy các adapter **tuần tự** (list comprehension ở `process`), và `merge_frame_records` cộng dồn latency. File này là shared contract ("DO NOT EDIT"), nên runner song song được đặt trong package này, không sửa contract.

**Phương án đã cân nhắc:**

| Phương án | Ưu | Nhược | Quyết định |
|---|---|---|---|
| Tuần tự (hiện tại) | Đơn giản, deterministic | Latency = tổng 3 model | Giữ làm baseline đo |
| **Thread / model + mailbox + fusion theo frame_id** | Một process, chung CUDA context. ORT `run` và CUDA kernel của torch nhả GIL nên các tầng overlap được. Có pipelining giữa các frame | Các kernel GPU vẫn tranh nhau SM; Python pre/post-process vẫn bị GIL | **Chọn**: `parallel_pipeline/parallel_runner.py` |
| Multi-process (mỗi model 1 process) | Tránh hẳn GIL | 3 CUDA context làm tốn VRAM; tốn chi phí copy frame qua IPC | Phương án dự phòng nếu đo thấy GIL là bottleneck |
| Batch / gộp model vào TensorRT | Throughput cao nhất | Tốn công export/calibrate; khó debug | Bước Task 3 |

**Quy tắc an toàn trong runner:**
- Mỗi output mang `frame_id` và thời điểm capture.
- Output quá 300 ms tính từ capture thì gắn `*_STALE` (theo contract v2).
- Model lỗi thì gắn `*_ERROR` và frame chuyển `degraded`. Không im lặng bỏ qua (fail-closed).

**Evidence đo thật trên máy nhóm:** xem `parallel_pipeline/benchmark_rtx5060ti_*.json` và mục 4. Speedup là số **đo được**, không giả định.

## 4. Kết quả đo song song

Số liệu đầy đủ ở `parallel_pipeline/RESULTS.md` (mean ± std qua 3 lần lặp, sinh tự động từ JSON). Hình: `parallel_pipeline/fig_parallel_benchmark.png`.

**Các lỗi đo đã phát hiện và sửa.** Mỗi lỗi ứng với một thư mục được giữ lại kèm ghi chú:

| Bản | Lỗi | Hậu quả nếu không sửa |
|---|---|---|
| v1 | `onnxruntime-gpu` 1.30 cần CUDA 13, torch là cu128 → Lane **âm thầm chạy CPU** | Latency Lane sai ~4× (22 ms thay vì 5.5 ms) |
| v1 | Depth qua HF `pipeline` (PIL + upsample) | 31.9 ms thay vì 9.2 ms |
| v2 | Fusion không chạy trong lúc producer chờ frame kế tiếp | e2e live bị cộng thêm tới 33 ms |
| v3 | YOLO nhận RGB trong khi Ultralytics mặc định numpy là BGR | Sai workload detector |

Từ đó rút ra **quy tắc cho Task 3:**
- Assert execution provider thực tế (runner fail-closed).
- Đo e2e từ thời điểm capture.
- Dùng admission control thay vì xếp hàng không giới hạn.

**Kết luận định tính (so với bảng RESULTS):**
1. **Chạy tuần tự (như `pipeline.py` hiện tại) vừa sát ngưỡng 30 FPS.**
   - Mỗi frame tốn ~24 ms: Object ~9 + Lane ~5.5 + Depth ~9.3 (gọi trực tiếp, FP16).
   - Cấu hình B (live 30 FPS, cả 3 model mỗi frame): 27.7–30.0 FPS, bỏ 0–16 trên 200 frame, e2e p95 43–72 ms.
2. **Song song bằng thread:**
   - Throughput tối đa (A) tăng ×1.09–1.62 (mean, 3 lần lặp). Đổi lại e2e tăng ~3× (73–93 ms p50) vì frame xếp hàng.
   - Ở live 30 FPS (B, có admission control): giữ 29.6–30.1 FPS, bỏ 0–3 frame. e2e p50 19.8–23.6 ms (tuần tự 23.7–37.5). e2e p95 27–35 ms (tuần tự 43–72).
3. **Depth đa tần số (D):** chạy depth mỗi 3 frame, dùng lại kết quả nếu tuổi ≤300 ms.
   - Cả hai chế độ đều đạt ~30 FPS ổn định, gần như không bỏ frame.
   - e2e p50 của chế độ song song là 12.4–17.1 ms.
   - **Đề xuất cho Task 3:** song song + admission control + depth mỗi 2–3 frame. Điều kiện: phần risk/TTC chấp nhận depth cũ ~67–100 ms; điều này cần Khang xác nhận.
4. Ở scale n/s, chênh lệch latency giữa YOLOv10/11/v8 (~8.5–9.5 ms) **nhỏ hơn nhiều** so với chênh lệch do cách triển khai (CPU fallback, PIL pipeline). Vì vậy việc chọn detector nên dựa chủ yếu vào mAP trên BDD100K, tức kết quả của 3 máy.
5. Giới hạn của các phép đo:
   - Chỉ một GPU desktop, chưa đo A73/Android.
   - 200 ảnh tĩnh (BDD val), chưa phải video liên tục.
   - Detector là trọng số COCO-pretrained (chưa fine-tune BDD100K), nên latency đại diện được còn box count thì chưa.

## 5. Tài liệu tham khảo (đã kiểm URL ngày 2026-10-02)

1. Ultralytics YOLOv8 docs: https://docs.ultralytics.com/models/yolov8/
2. Ultralytics YOLO11 docs: https://docs.ultralytics.com/models/yolo11/
3. A. Wang et al., YOLOv10, NeurIPS 2024: https://arxiv.org/abs/2405.14458 ; docs: https://docs.ultralytics.com/models/yolov10/
4. F. Yu et al., BDD100K, CVPR 2020: https://doi.org/10.1109/CVPR42600.2020.00263 . Trang license `doc.bdd100k.com` lỗi DNS khi kiểm ngày 2026-10-02, nên điều khoản license **chưa xác minh lại**. Mặc định: chỉ dùng cho nghiên cứu, không phát hành dataset công khai.
5. L. Yang et al., Depth Anything V2, arXiv:2406.09414; model `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` (24.8M params, fine-tune trên Virtual KITTI).
6. Z. Qin et al., Ultra Fast Structure-aware Deep Lane Detection, ECCV 2020.
7. PyPI `ultralytics` 8.4.171 (`pip index versions ultralytics`, 2026-10-02).
