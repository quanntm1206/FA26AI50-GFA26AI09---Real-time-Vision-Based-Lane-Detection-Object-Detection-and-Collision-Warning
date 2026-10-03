# Kế hoạch buổi quay A73 — LaneTeach v0.2.0 (có GPS)

Mục đích: lấy **ảnh thật có nhãn** cho 2 gap mà CARLA không làm được:
- H3: phân loại nét liền / nét đứt trên ảnh thật (đang 0.946, gate 0.95).
- H4: vạch hỗn hợp (liền + đứt song song), vạch đôi, đường cong gắt.

Ngoài ra lấy dữ liệu thử cảnh báo lấn làn bằng mốc dạy (thử nghiệm, **không phải hệ thống an toàn**).

## A. Hôm trước (ở nhà, ~20 phút)
- [ ] Sạc đầy pin; mang cáp sạc trên xe (app chạy camera + model, tốn pin).
- [ ] Trống ≥ 15 GB bộ nhớ (video 30 phút khoảng 3–6 GB).
- [ ] Cài APK theo `HUONG_DAN.md`, cấp quyền Camera, Micro, Vị trí.
- [ ] **Chạy thử khô 2 phút**: mở app → ● Ghi → đi lại trong nhà → ■ Dừng ghi → cắm cáp, chép cả `Movies/LaneTeach` và `Documents/LaneTeach` vào `E:\A73_raw\` → báo tui chạy kiểm tra. Kiểm tra phải ra video đọc được + đồng bộ log PASS (lane/tốc độ WARN là bình thường khi ở trong nhà).
- [ ] Bật Không làm phiền (cuộc gọi bật màn hình có thể ngắt camera). Bật Vị trí chính xác cao — app v0.2.0 tự ghi `gps.csv` (tọa độ, độ chính xác, hướng, tốc độ) để dựng bản đồ.
- [ ] Lau kính lái phía trong và ngoài chỗ đặt camera.

## B. Tại bãi đỗ (~10 phút) — dạy mốc
Làm theo `HUONG_DAN.md`: TRÁI chạm vạch → GIỮA làn → PHẢI chạm vạch. Bấm ● Ghi **trước** khi dạy để buổi ghi có luôn phần dạy mốc.
- Sau khi dạy: **không chạm giá đỡ**. Lỡ chỉnh thì dạy lại.
- Chụp thêm 1 ảnh (máy khác hoặc nhờ người) bánh xe chạm vạch, để đối chiếu nếu cần.

## C. Lộ trình (một mình — không chạm điện thoại khi xe chạy)
Ưu tiên theo giá trị cho gap. Mỗi đoạn chạy ổn định ≥ 2–3 phút để có nhiều frame.

| Ưu tiên | Loại đường cần có | Phục vụ |
|---|---|---|
| 1 | Vạch **liền + đứt song song** (vạch kép giữa đường hai chiều) | H4 vạch hỗn hợp |
| 1 | Vạch **đôi liền vàng** giữa đường | H3/H4 |
| 2 | Đường cong gắt có vạch: đường dẫn cầu vượt, ramp, đèo, khúc cua cụt | H4 cua gắt |
| 2 | Vạch **đứt đôi** (nếu có trong khu vực) | H4 |
| 3 | Đường nhiều làn có vạch đứt trắng + mép đường vạch liền | H3, lấn làn |
| 3 | Vài lần **chuyển làn hợp lệ** (có xi-nhan, đường vắng) — **nói to "trái"/"phải"** trước khi chuyển | thử cảnh báo lấn làn |

Gợi ý tổng thời lượng: 30–45 phút ban ngày, trời khô. Buổi sau (nếu buổi 1 OK): chiều tối hoặc sau mưa để lấy ca khó.

**Không** cố tình đè vạch / chạy lấn vạch liền để lấy dữ liệu. Chỉ chuyển làn ở chỗ được phép.

## D. Sau buổi quay
1. Dừng xe an toàn → ■ Dừng ghi.
2. Chép về máy tính: `Movies/LaneTeach/*.mp4` + `Documents/LaneTeach/<id>/` → `E:\A73_raw\` (giữ nguyên cấu trúc).
3. Báo tui. Tui chạy:
   `python scripts/lane/a73_ingest.py --raw E:/A73_raw --out E:/FA26AI71_Quan/artifacts/lane/a73`
   Script ghi sha256 cho mọi file, xuất `qc.json` (PASS/WARN) và `events.csv`, cắt 1 frame/giây cùng frame quanh mỗi cảnh báo, tạo `label_queue.csv`.
4. Gán nhãn trong `label_queue.csv` (mở bằng Excel): cột `left_type` / `right_type` chọn 1 trong `solid, broken, double_solid, solid_broken, broken_solid, double_broken, none, unsure`; cột `crossing` ghi `none/left/right`. 30 phút video ≈ 1,800 frame. Gán nhãn nên chia đợt, frame khó ghi `unsure`.

## E. Dữ liệu này dùng để làm gì (và không dùng để làm gì)
- Dùng được: tập test ảnh thật **có nhãn tay** cho loại vạch (H3/H4), độ trễ app thật trên A73, mức ổn định của mốc dạy.
- Không chứng minh được: độ chính xác lấn làn tuyệt đối (không có ground truth vị trí bánh xe ngoài phần dạy mốc và lời nói "trái/phải").
- Khoá test: sau khi gán nhãn, tui khoá SHA-256 nhãn **trước** khi chạy model (giống quy trình unseen của CARLA).
