# Research — Monocular distance + TTC + FCW (KITTI)

Trạng thái: **V** = đã mở trang paper kiểm tra; **S** = chỉ thấy qua kết quả tìm kiếm, chưa mở bản gốc. Số liệu đánh dấu S không được dùng làm "Paper" trong bảng Paper vs Thực nghiệm nếu chưa mở được bản gốc.

## 1. Bảng paper

| # | Paper | Venue | Ý tưởng chính | Số KITTI (như paper báo) | Vai trò trong đề tài | Nguồn |
|---|---|---|---|---|---|---|
| 1 | Stein, Mano, Shashua — Vision-based ACC with a single camera: bounds on range and range rate accuracy | IEEE IV 2003 | Khoảng cách từ đáy xe + chiều cao camera (ground plane); phân tích sai số range & range-rate | — | Ứng viên V2 (ground-plane) | V [IEEE](https://ieeexplore.ieee.org/abstract/document/1212895) |
| 2 | Dagan, Mano, Stein, Shashua — Forward Collision Warning with a Single Camera | IEEE IV 2004 | TTC từ **tốc độ thay đổi kích thước ảnh** của xe (scale change), không cần biết khoảng cách | — | TTC đối chứng (scale-change) | V [HUJI](https://cris.huji.ac.il/en/publications/forward-collision-warning-with-a-single-camera/) |
| 3 | Haseeb et al. — DisNet: a novel method for distance estimation from monocular camera | IROS PPNIV 2018 | MLP 3 lớp × 100 nơ-ron, input = 1/h, 1/w, 1/d (bbox tương đối) + kích thước trung bình của class | 10,6% AbsRel trên KITTI (theo bảng của DistFormer, **trích lại**) | **Baseline B2** | S [PDF](https://project.inria.fr/ppniv18/files/2018/10/paper22.pdf) |
| 4 | Zhu & Fang — Learning Object-Specific Distance From a Monocular Image | ICCV 2019 | CNN + keypoint regressor, có so sánh với baseline tam giác đồng dạng / SVR trên KITTI | (có bảng baseline "IPM", "SVR") | Nguồn số "Paper" cho tam giác/SVR | V [arXiv 1909.04182](https://arxiv.org/abs/1909.04182) |
| 5 | Vajgl, Hurtik, Nejezchleba — Dist-YOLO | Applied Sciences 12(3):1354, 2022 | Gắn thêm đầu ra khoảng cách vào YOLO | ~11% sai số tương đối, 45 FPS | Hướng Task 3 (học end-to-end) | S [DOI](https://doi.org/10.3390/app12031354) |
| 6 | Davydov, Chen, Lin — Supervised Object-Specific Distance Estimation from Monocular Images | Sensors 22(22):8846, 2022 | CNN nhẹ cho 7 class | MAE tốt hơn Monodepth2 15% | Related work | V [MDPI](https://www.mdpi.com/1424-8220/22/22/8846) |
| 7 | Panariello et al. — DistFormer (Masked Object Modeling) | arXiv 2401.03191 / CVIU 2025 | Transformer per-object distance; bảng so sánh DisNet, Zhu&Fang trên KITTI | Car ~9,97% (chưa mở bảng) | Nguồn bảng so sánh các baseline | V [arXiv 2401.03191](https://arxiv.org/abs/2401.03191) |
| 8 | Badki, Gallo, Kautz, Sen — Binary TTC | CVPR 2021 | TTC dạng phân loại nhị phân theo ngưỡng, camera đơn chưa calib | — | Related work TTC | V [arXiv 2101.04777](https://arxiv.org/abs/2101.04777) |
| 9 | Geiger, Lenz, Urtasun — Are we ready for autonomous driving? KITTI | CVPR 2012 | Dataset | — | Trích dẫn dataset | V [PDF](https://www.cvlibs.net/publications/Geiger2012CVPR.pdf) |
| 10 | Euro NCAP AEB Car-to-Car test protocol | Euro NCAP | Định nghĩa TTC = thời gian còn lại đến va chạm nếu giữ nguyên tốc độ | — | Định nghĩa TTC | V [v3.0.2 PDF](https://cdn.euroncap.com/media/56143/euro-ncap-aeb-c2c-test-protocol-v302.pdf) |
| 11 | ISO 15623 — Forward vehicle collision warning systems | ISO | Yêu cầu hiệu năng FCW | ngưỡng chưa mở được (tài liệu trả phí) | Bối cảnh | S [ISO](https://iteh.es/catalog/standards/iso/93fb1fb3-da93-4d38-82c4-a9a36d3f238a/iso-15623-2013) |

## 2. Rút ra gì cho đề tài (lập luận của nhóm)

1. **Công thức cốt lõi (pinhole / tam giác đồng dạng)**: vật cao `H` (m) ở khoảng cách `Z` (m) chiếu lên ảnh cao `h` (px) với tiêu cự `f` (px): `h / f = H / Z` ⇒ **`Z = f · H / h`**. Chỉ cần 3 thứ: `f` (lấy từ calib KITTI, P2[1,1]), `h` (chiều cao bbox từ YOLO), `H` (chiều cao thật — **không biết**, phải giả định theo class). ⇒ Toàn bộ sai số đến từ (i) `H` giả định sai, (ii) `h` đo sai (box lệch, bị cắt mép, bị che).
2. **Vì sao dùng chiều cao chứ không dùng chiều rộng**: chiều rộng bbox thay đổi theo góc nhìn (xe nhìn chéo thấy cả thân dài), chiều cao gần như không đổi theo hướng xe → `H` ổn định hơn (Zhu & Fang và DisNet đều dùng prior kích thước theo class).
3. **Baseline B1** = công thức trên với `H` "sách giáo khoa" cố định (Car 1,5 m…). **Baseline B2** = DisNet: cho MLP học quan hệ phi tuyến giữa kích thước bbox và khoảng cách thay vì công thức.
4. **Đề xuất V1** = vẫn là công thức (dễ giải thích, không train mạng), nhưng `H` **đo từ dữ liệu Train** thay vì đoán, và class lấy từ YOLO. Các bước V2 chỉ thêm khi failure analysis của V1 chỉ ra lỗi cụ thể (ví dụ box bị cắt mép → `h` sai → dùng ground-plane của Stein 2003 cho box đó).
5. **TTC**: TTC = `Z / v_closing`. Hai cách: (a) đạo hàm của chuỗi khoảng cách `Z(t)` (cần khoảng cách đúng); (b) scale-change của Dagan 2004: `Z = f·H/h` ⇒ `Z(t)/Z(t−Δ) = h(t−Δ)/h(t)` ⇒ **`TTC ≈ Δt / (h(t)/h(t−Δ) − 1)`** — `H` bị triệt tiêu, nên TTC không phụ thuộc prior sai. Đây là luận điểm chính: **prior sai làm khoảng cách sai theo tỉ lệ, nhưng TTC gần như không bị ảnh hưởng**.
6. **Ngưỡng cảnh báo**: Euro NCAP chỉ định nghĩa TTC và thời điểm FCW kêu; không tìm thấy một ngưỡng duy nhất áp dụng chung (kiểm tra 2026-10-28, xem nguồn 10). ⇒ Ngưỡng Warning 2,7 s / Critical 1,5 s là **lựa chọn thiết kế** của nhóm, ghi trong `config.yaml`, có thể thay đổi; không khẳng định là chuẩn.

## 3. Hạn chế nguồn
- Số DisNet 10,6% là số trích lại, chưa đọc từ paper gốc → trong bảng Paper vs Thực nghiệm ghi rõ "trích lại từ DistFormer".
- Tomas et al. 2023 (tam giác + SVR) không tìm được bản xác minh lần này → không dùng.

## 4. Đánh giá Tomas et al. 2023 (2026-10-30)

- **Paper:** M. C. A. Tomas, J. D. E. Oropilla, E. N. P. Senga, D. A. Tandoc. *Distance Estimation of Vehicles using Triangle Similarity and Feature Extraction*. CIIS 2023, ACM. doi:10.1145/3638209.3638216. Đã đọc toàn văn bản PDF do user cung cấp. Rank venue: `unverified`.
- **Phương pháp:** YOLOv5, tam giác đồng dạng với F hiệu chỉnh từ vật mẫu, SVR trên ước lượng tam giác + chiều cao, chiều rộng, tỉ lệ, vị trí box.
- **Mức bằng chứng: Weak.** "Accuracy 97,3%" theo `(TH/A)·100` không định nghĩa cách gộp; 450/150 ảnh; không seed, không CI; so với số của nghiên cứu khác trên dữ liệu khác.
- **Kiểm chứng của nhóm:** ý tưởng SVR không cải thiện so với tam giác đồng dạng fit đúng mốc; hiệu chỉnh từ 1 vật mẫu cho AbsRel tới 0,194. Xem `report/report.md` Chương V.

## 5. Ước lượng tiêu cự từ ảnh (2026-11-03)

Xem `report/report.md` Chương VI (định lý, chứng minh, kết quả) và `01_research/papers/SOURCES.md` (PDF truy cập mở đã tải). Nguồn chính:
- **Điểm tụ / IAC:** Caprile & Torre (IJCV 1990), Cipolla et al. (BMVC 1999), Hartley & Zisserman (MVG §8.6–8.8).
- **Hai khung:** Huang & Faugeras (TPAMI 1989), Mendonça & Cipolla (CVPR 1999), Sturm (CVPR 2001, suy biến).
- **Mốc ngoài:** Chawla et al. (VISAPP 2021), sai f_x trung vị 1,67% trên KITTI raw.

Kết luận: công thức đúng (test tổng hợp), nhưng trên KITTI thật không đạt cổng G1–G3. Phần lớn chuỗi đi thẳng nên suy biến; điểm tụ lệch −15,8% vì giả định vuông góc bị vi phạm.


## 5. Nguồn cho Chương VII (2026-11-04)

- **Cue mặt đường không phụ thuộc chiều cao vật:**
  - MonoGround (Qin & Li, CVPR 2022): openaccess.thecvf.com.
  - GPENet "Ground Plane Matters" (arXiv 2211.01556, venue chưa xác minh): lỗi depth L1 1,362 → 0,991 m so với GUPNet.
- **Gộp nhiều cue theo độ bất định:** MonoFlex (arXiv 2104.02323), GUPNet (arXiv 2107.13774), MonoRCNN (arXiv 2104.03775). Venue CVPR/ICCV 2021 theo trí nhớ, chưa xác minh.
- **Khoảng cách theo vật bằng model depth nền tảng:** bảng của DistFormer (CVIU 2025, arXiv 2401.03191) cho DAv2-B/L khoảng 0,27 AbsRel. Nhóm tự đo DAv2 Metric Outdoor Small: Val 0,1438, kém V2-M.
- **Rò rỉ:** Eigen train trùng 1.258 ảnh với KITTI-3D val (arXiv 2208.07137).
- **Mobileye US 9,223,013 B2:** cue mặt đường để ước lượng kích thước vật; đường chân trời gộp từ calib, điểm tụ làn, chuyển động, pitch.
- Không tìm thấy paper đặt scale model depth theo khung từ nhiều vật, nên phương án SS là giả thuyết riêng (kết quả âm).
