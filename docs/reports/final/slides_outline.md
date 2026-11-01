# FA26AI71 slides: outline

One message per slide, stated as the title. `hình:` is a file that already exists under `docs/reports/`. `{{NAME}}` waits for a result.

| # | Tiêu đề (thông điệp) | Nội dung | Hình |
|---|---|---|---|
| 1 | Một camera, cảnh báo va chạm cho đường phố Việt Nam | Tên đề tài, nhóm | — |
| 2 | Mô hình từ dữ liệu Mỹ gặp khó trên đường Việt Nam | Xe máy dày, rider, xe xa | `Task2_Report_charts/figures/f_a73.png` |
| 3 | Hệ thống gồm 4 khối chạy song song | Lane, object, depth, cảnh báo | `Task2_Report_charts/figures/a_architecture.png` |
| 4 | Luật được chốt trước khi train | Pre-registration, 2 fold, 3 seed | — |
| 5 | Nhãn đánh giá dựng từ model sẽ thiên vị chính model đó | GT1 → GT4 → GT5 | `{{GT_CHAIN_CHART}}` |
| 6 | Fine-tune bằng nhãn Việt Nam có lợi trên cả 2 fold | D4-7c − D1 +0.041 / +0.053 trên GT4 | `Task2_Report_charts/figures/q_det_versions.png` |
| 7 | Ảnh lớn hay oversample xe nhỏ? | R1, R3 | `{{W2_CHART}}` |
| 8 | Bỏ 2 class thì metric có tăng thật không? | B0 chỉ là phép tính; R5 mới là model | `{{R5_CHART}}` |
| 9 | Box nhỏ nên giữ để track, chỉ không cho cảnh báo? | Tầng chấm, cảnh báo, train | `{{SMALL_BOX_CHART}}` |
| 10 | Lane giữ chất lượng khi xuống dữ liệu thật | CULane, A73, CARLA | `Task2_Report_charts/figures/c_culane.png` |
| 11 | Từ làn đường tới sự kiện cán và đổi làn | Crossing, ego corridor | `Task2_Report_charts/figures/k_lane_method.png` |
| 12 | TTC từ tỉ lệ box: dùng được ở gần, nhiễu ở xa | MAE, nhiễu theo cỡ box | `Task2_Report_charts/figures/t_depth.png` |
| 13 | Cảnh báo được thử trong vòng kín trên CARLA | Có hệ thống so với không | `Task2_Report_charts/figures/t_crash_closed_loop.png` |
| 14 | Cảnh báo sai trên đường thật chủ yếu do box xa | A73 FAR 49/86, 18/32; cổng 56 m giảm 55–56%, chưa đạt 1 / 10 phút | `{{FCW_CHART}}` |
| 15 | Bộ phát hiện đã real-time, toàn hệ thống chưa | 17.9 so với 29.5 FPS | `Task2_Report_charts/figures/s_latency_size.png` |
| 16 | Đưa xuống máy tính bảng | Nano detector, CLRNet 640×256 | `{{E5_CHART}}` |
| 17 | Những gì đã thử và không hiệu quả | D4.1, D4.2, train 7 lớp | — |
| 18 | Hạn chế: chưa chứng minh an toàn ngoài thực địa | 1 thành phố, ít session, nhãn agent | — |
| 19 | Kết luận và hướng tiếp | D5, mở embargo một lần | — |
