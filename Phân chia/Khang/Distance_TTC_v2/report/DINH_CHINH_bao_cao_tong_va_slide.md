# Đính chính cho báo cáo tổng Task 2 và slide (2026-10-30)

**Mục đích:** liệt kê chỗ cần đổi. Các file dưới đây là sản phẩm chung của nhóm nên **chưa được sửa**; nhóm duyệt rồi mới đổi. Nguồn số: `Distance_TTC_v2/report/report.md` Chương V.

**Tóm tắt lỗi:**
1. Giải thích "phối cảnh / box bao khối hộp nhìn từ trên cao" là **sai**. Nguyên nhân chính là `location.Z` đo tới **tâm** xe, còn box nhìn thấy **mặt gần nhất**.
2. Cột "H thật" dùng số cũ: đúng là Car 1,51; Van 2,045; Truck 2,85; Tram 3,61; Pedestrian 1,72; Cyclist 1,76 m. Mức tăng đúng của `H_eff`: Car +13,4%, Van +13,1%, Truck +18,8%, Tram +16,2%, Pedestrian +2,5%, Cyclist +3,6%.
3. Khoảng cách của V2 là **tới tâm xe**. So với mặt gần, V2 báo xa hơn (Val: AbsRel 0,1210, bias +0,089).

**Số không cần đổi:** AbsRel V2 0,0822 (Val) và 0,0781 (Test) vẫn đúng **với mốc tâm xe**, nhưng phải ghi rõ mốc.

## 1. `Bao_cao_tong_Task2/Bao_cao_Tong_Task2_FA26AI71.md` (và `.docx` build từ file này)

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 41 | "KITTI test (box YOLO) AbsRel 0.0781..." | Thêm "(so với tâm xe)". Thêm câu: so với mặt gần, V2-M đạt 0.0831 trên Val, V2 hiện tại 0.1210 |
| 47 | "cảnh báo va chạm có thể dựa vào TTC ngay cả khi khoảng cách tuyệt đối còn sai ~8%" | Giữ phần H không ảnh hưởng TTC. Thêm: TTC với box YOLO muộn trung bình +0.40 s so với mốc mặt gần; chọn mốc GT có ảnh hưởng |
| 359 | Dòng V2 trong bảng ablation | Thêm chú thích mốc tâm xe |
| 366 | "Giả thuyết: box 2D bao cả khối hộp 3D nhìn từ trên cao... H_eff của người chỉ tăng +1.3%, của xe +7…+18% — đúng như phối cảnh dự đoán" | Thay: "Nguyên nhân: công thức đo tới mặt xe nhìn thấy, nhãn Z đo tới tâm xe. So với mặt gần, H gần bằng chiều cao thật (Car 1.544 so với 1.510), và tỉ số Z·h/(f·H) của Car phẳng ~1.01 theo khoảng cách" |
| 640 | "Khoảng cách dùng prior H_eff của camera KITTI..." | Thêm: prior hiện tại đo tới tâm xe |
| 734 | Rủi ro 5, phụ thuộc hình học camera | Thêm: lệch mốc đo, phương án V2-M, nhánh `exp/range-v4` chưa merge |

Thêm một mục mới về kiểm định: lấy từ Chương V, gồm SVR theo paper bị loại (LODO +0.0026 [+0.0017; +0.0034]) và đánh đổi FCW trên D1 (precision 0.706 → 0.659, recall 0.713 → 0.750, cảnh báo sai 3.73 → 4.89/phút, 16 chuỗi).

## 2. Slide tiếng Anh `Bao_cao_tong_Task2/slides/build_slides_en.js` (bản đang dùng)

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 317 | "V2 H_eff: 0.0822" | Thêm "(to vehicle center)" |
| 329 | "V2 effective height: distance bias −7.1% → +0.7%" | Thêm "against the box-center label; against the nearest face V2 over-reads (AbsRel 0.121, near-face fit 0.083)" |
| 346 | "D: + effective height (V1 → V2)" | Giữ số, đổi nhãn thành "reference-consistent height prior" |
| 349 | "Real gains: ... H_eff (Distance)" | Đổi cho khớp kết luận mới |
| 529 | "H_eff from the KITTI camera" | Thêm "and measured to the vehicle center" |

Bản tiếng Việt `slides/build_slides.js`: các dòng tương ứng 334, 360, 363, 485.

## 3. `Bao_cao_tong_Task2/slides/Script_Depth.md`

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 109–128 | Mục "V2: chiều cao hiệu dụng", bảng "H thật" cũ (Xe con 1.50; Van 2.13; Người 1.74) | Sửa bảng theo số đúng. Đổi câu giải thích thành lệch mốc tâm xe và mặt gần |
| 170 | "Chiều cao hiệu dụng đang đo cho camera KITTI..." | Thêm: và đo tới tâm xe |
| 181 | "Hiệu chỉnh camera A73, đo lại 6 số H_eff" | Đổi thành: đo 6 số H theo mặt gần; nên dùng từ vài chục tới vài trăm vật mỗi lớp (R2) |
| 184 | "H_eff là hằng số, nhưng hiệu ứng 'đuôi xe' giảm dần khi xe xa" | Câu này đúng hướng, bổ sung: đây chính là nguyên nhân chính, và fit theo mặt gần xử lý được |
| 192 | "H_eff có chỉ đúng với KITTI không?" | Thêm câu về mốc đo |

## 4. `Bao_cao_tong_Task2/slides/Giai_thich_noi_dung_slide.md`

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 70, 122, 132 | Tóm tắt H_eff | Thêm mốc tâm xe |
| 466 | "khoảng cách tính bằng H_eff theo lớp..." | Giữ; ghi thêm ngân sách lỗi: sai lớp chỉ +0.0017, chiều cao theo xe +0.0527 |
| 507 | Dòng V2 "được chọn" | Thêm: so với tâm xe; phương án theo mặt gần là V2-M |
| 510–521 | "Vì sao V2 (H_eff) đúng: câu chuyện bias" | **Viết lại toàn mục** theo §3.3 và §5.2 của report |
| 581 | "H_eff hiện học từ camera KITTI" | Thêm mốc đo |

## 5. `Bao_cao_tong_Task2/slides/Script_thuyet_trinh.md`

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 72 | "V2 chiều cao hiệu dụng sửa bias −7.1% → +0.7%" | Thêm "so với tâm xe" |
| 76 | "H_eff (Khoảng cách)" | Đổi cho khớp kết luận mới |

## 6. `ADAS_Pipeline_v1/README.md`

| Dòng | Nội dung hiện tại | Đề xuất |
|---|---|---|
| 59 | "Prior chiều cao H_eff là của camera KITTI..." | Thêm: prior ở `master` đo tới tâm xe, báo xa hơn thực tế ~+0,133 so với mặt gần trên D1. Nhánh `exp/range-v4` có prior V2-M, chưa merge |

## 7. Việc nhóm cần quyết định

1. Có merge `exp/range-v4` không. Đề xuất: chưa. Hành lang đã chỉnh (L1, report §5.10); lead-only và THW đã qua, cut-in không qua cổng số alert nhưng mặc định đang tắt (§5.11); L1 trên app đã build, còn phải chạy trên A73.
2. Có sửa báo cáo tổng và slide theo danh sách trên trước buổi trình bày không.
3. Có đổi thông điệp "V2 sửa phối cảnh" trong phần trả lời phản biện không. Đề xuất: có, vì câu đó sai và hội đồng có thể hỏi trúng.
