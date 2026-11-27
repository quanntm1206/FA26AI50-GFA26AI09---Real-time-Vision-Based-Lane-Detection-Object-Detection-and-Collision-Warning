# Bộ câu hỏi khó cho buổi bảo vệ (phần AI)

Mỗi mục: câu hỏi, trả lời gợi ý (tiếng Việt), bằng chứng trong báo cáo, và "đừng nói" (claim bị cấm). Mọi số lấy từ báo cáo; mục nào chưa kiểm với file gốc đều ghi rõ.

## A. Thống kê và kết luận

**A1. Vì sao hội đồng nên tin S12 hiệu quả khi nó chỉ loại 6 onset?**
Trả lời: Không nên tin hơn mức nhóm đã nói. S12 chỉ là giả thuyết cho một drive mới. Nó loại 6 trong 78 onset sai và không làm mất threat nào trong 87, nhưng được chọn trong 14 hàng ứng viên chấm trên cùng các segment test, không hiệu chỉnh đa so sánh, và chỉ cần một threat bị gán lại là điểm LOSO thành −4. Thử nghiệm A-B-B-A trên điện thoại không xác nhận hiệu ứng.
Bằng chứng: §4.3.4, Table 4.3.2, Findings của §4.3.
Đừng nói: "S12 giải quyết vấn đề false warning".

**A2. Vì sao p = 0,03 mà vẫn nói không có ý nghĩa thống kê?**
Trả lời: Đó là kiểm định dấu chính xác cho 6 trên 0 nếu các onset độc lập; chúng không độc lập (cùng segment, cùng sự kiện), và có nhiều ứng viên được thử. Nhóm không hiệu chỉnh cho đa so sánh nên không dùng p làm bằng chứng.
Bằng chứng: §4.3.4.
Đừng nói: "S12 có ý nghĩa thống kê".

**A3. Bootstrap chỉ có 11 segment, có tin được không?**
Trả lời: Giới hạn thật. Bootstrap theo segment là lựa chọn đúng về đơn vị độc lập, nhưng với 11 segment (6 segment cho các nhánh phone) độ phủ của khoảng bách phân vị bị hạn chế, nên nhóm gọi các kết quả có cận gần 0 là "borderline". Nhãn borderline dùng ngưỡng 1,5 mỗi giờ quanh 0, là mô tả thêm khi viết, không thuộc quy tắc đã đăng ký.
Bằng chứng: §3.4, §4.5.3 (Table 4.5.3).
Chưa kiểm với file gốc: bảng per-segment của 6 removal S12.

**A4. Khoảng Poisson có đúng không khi các onset tương quan?**
Trả lời: Khoảng Poisson giả định độc lập nên thường quá hẹp; nhóm dùng nó để mô tả, và dùng bootstrap theo segment cho các phép so sánh cặp.
Bằng chứng: §3.4.

**A5. 97 valid-threat onsets có nghĩa OURS bắt được 97 threat không?**
Trả lời: Không. Đó là số onset, một threat có thể cho nhiều onset. Số threat theo cách đếm đã đăng ký ở §4.3 là 87. Khác biệt đến từ cách đếm (addendum 75a gap-filled) và bộ nhãn khác của §4.5; báo cáo không chứng minh rằng hai tập threat trùng nhau.
Bằng chứng: §4.5.3, Table 4.5.2.
Đừng nói: "recall của OURS là ..." hoặc "bắt được 97 threat".

**A6. Vì sao 26,2, 24,2 và 26,9 khác nhau?**
Trả lời: 26,2 là S0 (chưa có cổng bản đồ) theo cách đếm của addendum 58; 24,2 là S12 cùng cách đếm; 26,9 là hàng OURS của bảng so sánh, đếm theo addendum 75a và PC mirror của app. Chênh lệch do cách đếm 0,7 đến 2,7 mỗi giờ, bằng cỡ hiệu ứng S12, nên không so chéo các mục.
Bằng chứng: §4.5.3, Appendix D.

## B. Nhãn và độ tin cậy dữ liệu

**B1. Ai gán nhãn, và kappa 0,990 nói lên điều gì?**
Trả lời: Owner gán nhãn cuối cùng; một người khác gán nửa số cảnh báo, owner rà lại. 0,990 là độ phù hợp khi rà lại trên nhãn valid/invalid, không phải độ đồng thuận độc lập vì owner đã thấy nhãn. Trên cờ "threat developed", kappa chỉ 0,070 (owner đánh dấu 71 trên 484 cluster, người thứ hai chỉ 3), nên mọi số liệu dựa trên cờ này phụ thuộc người gán.
Bằng chứng: §3.4, §4.5.1, §6.3.
Đừng nói: "hai người gán nhãn độc lập đồng thuận 0,99".

**B2. Nhãn của OURS có thiên vị không?**
Trả lời: Có khả năng. Phần lớn onset của OURS được gán nhãn trong các phiên trước, không blind với hệ (chỉ 17 cluster onset của OURS mới ở các trang blind). Điều này có lợi cho hàng OURS. Nhóm chưa có bản gán nhãn lại blind để đo mức lệch.
Bằng chứng: §4.5.6.
Việc cần làm nếu còn thời gian: gán nhãn lại blind một mẫu onset OURS.

**B3. Vì sao dùng định nghĩa IVBSS?**
Trả lời: Đó là định nghĩa đã công bố cho cảnh báo hợp lệ: xe nằm trong đường đi thực tế hoặc dự định của xe mình lúc cảnh báo. Dùng định nghĩa có sẵn tránh việc tự chọn tiêu chí.
Bằng chứng: §1.1, §3.4.

## C. So sánh công bằng

**C1. Vì sao OURS có nhiều false warning hơn openpilot mà vẫn gọi là "đánh đổi"?**
Trả lời: OP và FP cảnh báo rất ít (16 và 25 valid-threat onset), nên ít sai. OURS có 97 valid-threat onset nhưng 26,9 false/giờ. Các số 1,1 và 4,1 là tier B: detection và khoảng cách của họ qua luật cảnh báo của nhóm. Chưa kiểm chứng FCW gốc của openpilot vì openpilot đang engaged trong các bản ghi.
Bằng chứng: §4.5.2, §4.5.6.
Đừng nói: "OURS tệ hơn openpilot" hoặc "tốt hơn openpilot".

**C2. Phép so sánh có thiên vị cho OURS không?**
Trả lời: Có, và nhóm nêu rõ: detector và lane student của OURS được fine-tune trên frame của drive này (theo fold); margin S12 được chọn bằng LOSO trên chính 11 segment; nhãn của OURS không blind. Ngược lại các hệ khác có lợi thế sân nhà (Lyne trên đường Ấn Độ, OP/FP phát triển trên dữ liệu comma).
Bằng chứng: §4.5.1, §3.3.
Chưa kiểm với file gốc: mức trùng frame train/test của detector với 11 segment test.

**C3. Tại sao baseline đơn giản (naive) lại có ít onset sai hơn?**
Trả lời: Cùng điện thoại, cùng 6 segment: NAIVE có 14,7 onset gán sai mỗi giờ so với 30,0 của PHONE_OURS (hiệu 15,3, CI 4,06 đến 29,46). Nhưng NAIVE có nhiều onset phiền toái hơn (17,8 so với 1,4 mỗi giờ) và precision nghiêm ngặt thấp hơn (0,48 so với 0,56). Vì NAIVE bỏ ekf_h, on40 và S12 cùng lúc nên không tách được thành phần nào làm tăng.
Bằng chứng: §4.5.3, Table 4.5.2 (khối phone).
Đừng nói: "ekf_h làm hỏng hệ" hoặc "naive tốt hơn".

**C4. Ablation chứng minh điều gì?**
Trả lời: Chỉ đổi luật chọn lead (một yếu tố) làm false warning trên đường phone giảm từ 26,9 xuống 17,5 mỗi giờ nhưng valid-threat onset cũng giảm từ 97 xuống 53; trên đường PC hiệu ứng không đo được. Detector, tracker và range thay đổi cùng nhau nên không tách riêng.
Bằng chứng: §4.5.4.
Đừng nói: "lỗi nằm ở luật chọn lead" như nguyên nhân duy nhất.

## D. Mục tiêu chưa đạt: hạn chế và lý do

**D1. Mục tiêu ≤ 1 false warning mỗi giờ không đạt, vậy đóng góp là gì?**
Trả lời: Hạn chế: 24,2 mỗi giờ với S12 so với mục tiêu 1 (khoảng 24 lần), và 1,637 mỗi phút trên KITTI so với 1,0. Lý do nhóm nói chắc được: trên A73, phần lớn onset sai là xe làn khác nằm trong đa giác làn (§4.3.2); ứng viên tốt nhất mà mất threat vẫn còn 11,8 mỗi giờ. Trên KITTI, §5.3 quy cho đường chạy detector trên điện thoại và tracker, không phải bộ lọc TTC: các bước +0,35, +0,12, +0,35 và +0,23 mỗi phút; sửa cả hai chỉ đưa về khoảng 1,05 mỗi phút, vẫn sát mục tiêu 1,0. Đóng góp là chẩn đoán đó, bản ghi các ứng viên không hiệu quả và so sánh cùng giao thức, không phải việc giải xong bài toán.
Bằng chứng: Table 6.1, §4.3.2, §5.3.

**D2. Vì sao gần như mọi ứng viên không đạt gate?**
Trả lời: Với S9, ở tốc độ thấp một threat trong đường đi với độ dốc range 1 giây bị nhiễu có thể vượt tốc độ xe cộng 9 m/s (§4.3.3). Với các luật đơn đặc trưng trên tập dev, range và TTC nhiễu đúng lúc onset (threat thật ở 28,6 m, TTC 1,2 s). Cổng viewpoint fail vì threat thật cũng là xe nhìn từ phía trước ở bên trái; gate fine-tune làn nhạy kém (một frame bằng 1,56 điểm). Báo cáo nói thẳng: một tập dev 36 valid threat không thể chứng nhận một gate zero-loss, nên fail không chứng minh rằng không tín hiệu ảnh nào hữu ích.
Bằng chứng: §4.3.3, Table C.4.13.

**D3. Vì sao tầng imminent không đạt?**
Trả lời: Hạn chế: bốn gate, hai đạt nhưng ít thông tin (bắt 1 trên 1 với n = 1; audible false 9,75 mỗi giờ dưới 13,1), hai không đạt (median TTC lúc audible 0,90 s so với ≥ 1,0 s; kappa 0,0 vì mẫu retest chỉ có một threat imminent). Lý do: threat imminent quá hiếm (5 trên 128) nên cả việc chọn luật lẫn kiểm kappa đều không đủ sức; không có claim nào về cảnh báo imminent trên đường thật.
Bằng chứng: §4.4.3.

**D4. Vì sao thử nghiệm trên máy nóng không đạt?**
Trả lời: Hạn chế: ở trạng thái nhiệt MODERATE, pipeline bị giới hạn tính toán khoảng 8 Hz: 9,80 và 5,17 Hz trong hai lần chạy; cảnh báo thật ở giây 560 mất ở cả hai lần, nhưng đó là sự kiện biên (TTC nhỏ nhất 2,77 s so với 2,7 s) nên phụ thuộc frame rate. Nâng bước MODERATE lên 10 FPS cũng không đạt gate (8,90 và 5,75 Hz). Thử nghiệm A74 dùng quạt nên 13,50 và 13,51 Hz chỉ nói về máy mát. Chính sách nhiệt mặc định giữ trạng thái MODERATE ở 5 FPS (app_v10 nâng lên 10 FPS). Kết quả máy nóng là hai lần replay của một clip, và clip đó nằm trong fold huấn luyện của D-d nên chỉ cho thấy tốc độ và độ ổn định, không phải độ chính xác (§5.5). Khối bốn lần chạy liên tiếp trên mặc định cuối không được chạy vì các lần máy nóng đã không đạt.
Bằng chứng: §5.2, Table 5.4.

## E. Tổng quát hóa và an toàn

**E1. Kết quả có áp dụng cho thành phố khác không?**
Trả lời: Không có bằng chứng. Dữ liệu là một tài xế, một điện thoại, một thành phố, ban ngày, 4,31 giờ. S12 cần bản đồ OSM, ngoài khu vực TP.HCM hoặc không có GPS thì không bao giờ chặn.
Bằng chứng: §3.5, §6.3.

**E2. Hệ này có an toàn không?**
Trả lời: Nhóm không claim an toàn. Đây là prototype nghiên cứu, không điều khiển xe. Mô phỏng CARLA (22 trên 22 va chạm đuôi được tránh, cận dưới Wilson 0,846) dùng luật 3,5 s của pipeline PC, không phải luật 2,7 s và 1,5 s của app, và chỉ là mô phỏng.
Bằng chứng: §3.5, §4.4.4.

**E3. Cảnh báo audible chưa đạt gate thì vì sao app vẫn có?**
Trả lời: App hiển thị cả hai mức như cách trình bày của mức đã tính, không đổi ngưỡng hay mô hình, và chân trang ghi rõ gate chưa đạt.
Bằng chứng: §4.4.3, §5.4.

## F. Tái lập và đạo đức

**F1. Ai cũng tái lập được kết quả không?**
Trả lời: Một phần. Nhãn, bảng onset, file điểm, mã đánh giá và hash weight được công bố; lệnh `python scripts/ext75/ch4c_tables.py` tái tạo bảng ch4c từ file điểm, không cần video. Video thô, frame gốc và log GPS/IMU không công bố. Lần chạy trên điện thoại ghi hash mô hình nhưng không ghi commit của app.
Bằng chứng: Appendix E (Table E.1, E.2), §6.3.

**F2. Vấn đề quyền riêng tư và đạo đức?**
Trả lời: Người lái là tác giả và đã đồng ý; không thu dữ liệu hành khách. Người đi đường không thể đồng ý nên mặt và biển số được làm mờ bằng EgoBlur trước khi frame rời máy gán nhãn; audit 50 frame, recall của việc làm mờ chưa đo. Video thô nằm trong Drive riêng của nhóm đến khi chấm xong; không xin ethics review.
Bằng chứng: §3.6.
Lưu ý: ảnh gửi cho agent ngôn ngữ (GT4) đã làm mờ; dịch vụ cụ thể và điều khoản dữ liệu không được ghi lại trong nguồn.

**F3. Nhãn do agent ngôn ngữ (GT4) có đáng tin không?**
Trả lời: Không phải nhãn người; không có kiểm tra người blind, nên mọi kết quả phụ thuộc GT4 là tạm thời và được ghi rõ tên truth.
Bằng chứng: §4.1.

## G. Đóng góp

**G1. Đóng góp khoa học mới là gì?**
Trả lời: (1) một pipeline FCW một camera đo được trên điện thoại; (2) chẩn đoán nguồn false warning và bản ghi 76 amendment cho thấy cái gì không hiệu quả; (3) một so sánh cùng giao thức với sáu dự án mã nguồn mở cùng ablation một yếu tố. Đóng góp không phải một thuật toán mới vượt trội.
Bằng chứng: §1.5, Table 0.1.

**G2. Vì sao không tự huấn luyện một mô hình chọn lead?**
Trả lời: Các lần fine-tune mô hình làn trên cặp ego do owner gán chỉ cải thiện 1,56 điểm so với 10 điểm yêu cầu và không vượt gate; đây là hướng tương lai (mô hình có nhãn opposite-carriageway rõ ràng).
Bằng chứng: Table C.4.13, §6.4.

## I. Câu hỏi khó bổ sung (từ vòng review giả lập hội đồng)

**I1. LYNE và SDI ít false warning hơn mà không kém valid-threat onset đo được; vì sao gọi là đánh đổi chứ không phải thua?**
Trả lời: Table 4.5.3: so với LYNE, OURS có nhiều false hơn 9,7 mỗi giờ [2,0; 18,2] nhưng hiệu valid-threat onset là 19 [−16; 61], không đo được; SDI tương tự (18 [−18; 63]). Với LYNE, SDI, VCA_A và PHONE_NAIVE nhóm không claim được lợi thế nào về valid-threat. Cách đọc "đánh đổi" chỉ đúng với OP, FP, OURS_PC, LYNE_A và OADAS_A.
Bằng chứng: §4.5.3. Đừng nói: "OURS đổi false lấy recall" nói chung.

**I2. D-d có được huấn luyện trên frame của các segment mà bạn chấm cảnh báo không?**
Trả lời: D-d là công thức D-b cộng các frame A73 fold A do người gán nhãn, lặp mười lần (§3.3). Các fold object là nhóm phiên của cùng một drive; độ chính xác detector đo trên fold B. Ảnh hưởng lên điểm cảnh báo của 11 segment chưa được đo; §4.5.1 ghi đây là lợi thế cho OURS. Danh sách segment nào thuộc fold nào nằm trong tài liệu nội bộ, chưa có trong chương nào.
Bằng chứng: §3.3, §4.5.1.

**I3. T3, bt_k và kết quả máy nóng đều dựa trên một sự kiện thật ở giây 560. Một sự kiện có đủ bằng chứng không?**
Trả lời: Không. Sự kiện đó biên: TTC nhỏ nhất của lead là 2,77 s so với ngưỡng 2,7 s (§5.2), nên phụ thuộc frame rate. Hai lần chạy A cho 4 và 11 false onset (§3.4), nên ABBA một clip không phân giải được các hiệu ứng nhỏ hơn biến thiên giữa các lần chạy. Đây là kết quả gate, không phải kích thước hiệu ứng.
Bằng chứng: §5.2, §3.4.

**I4. Người thiết kế S12 cũng là người gán nhãn các onset dùng để chấm nó. Ai kiểm tra nhãn?**
Trả lời: Nhãn của §4.3 (78 và 87) do owner gán, một người (§3.4). Người gán nhãn thứ hai và các kappa chỉ áp dụng cho các cluster của §4.5; chỉ onset mới mới vào trang blind. Chưa có gán nhãn lại độc lập cho nhãn của §4.3.
Bằng chứng: §3.4, §4.5.1.

**I5. Vì sao S12 trở thành mặc định dù quyết định đã đăng ký là không đổi mặc định?**
Trả lời: Quyết định đã đăng ký là không đổi mặc định khi ABBA không xác nhận. Owner quyết định đặt S12 làm mặc định; ghi rõ là owner override, không có video A/B. S12 chặn rất ít onset mỗi 20 phút, nhỏ hơn biến thiên giữa các lần chạy nên ABBA này không thể xác nhận. Mặc định dựa trên kết quả offline borderline và một phán đoán, và báo cáo nói rõ.
Bằng chứng: §4.3.4, §3.5.

**I6. Có khoảng 30 valid-threat onset mỗi giờ, còn IVBSS chỉ có 0,15 đến 0,2 cảnh báo mỗi giờ. Định nghĩa threat của nhóm có quá rộng không?**
Trả lời: Có thể. §4.4.3 báo cáo đúng khoảng cách này và đó là lý do đăng ký hai tầng cảnh báo (advisory và imminent). Chỉ 5 trên 128 threat là imminent và cờ threat có kappa 0,070. Số liệu IVBSS là bối cảnh, không phải dữ liệu so sánh được.
Bằng chứng: §4.4.3, §2.

**I7. 37 s xuống 0,6 s là so với baseline độ dốc khoảng cách; ekf_h có thực sự giúp trên đường thật không?**
Trả lời: Baseline 37,23 s là TTC từ độ dốc khoảng cách; so với LS-5 (1,14 s) mức giảm nhỏ hơn và LS-5 cảnh báo sai nhiều hơn (§4.2). Nhưng bộ lọc làm giảm sai số TTC trên KITTI không làm giảm false warning trên drive A73 (§6.2), và NAIVE không có ekf_h mà ít onset sai hơn, dù so sánh này lẫn ba thành phần.
Bằng chứng: Table 4.2.4, §6.2.

**I8. Cổng on40 giới hạn thời gian cảnh báo ở tốc độ cao; việc không đạt NCAP có nằm sẵn trong thiết kế không?**
Trả lời: Một phần. §4.4.1: cổng giảm false warning ở §4.3 cũng giới hạn thời gian cảnh báo ở tốc độ cao. Cổng phụ thuộc tốc độ chưa được đăng ký; đây là hướng tương lai.
Bằng chứng: §4.4.1.

**I9. Xe hai bánh chiếm đa số giao thông ở Việt Nam; hệ thống làm gì cho chúng?**
Trả lời: Ít điều đã được kiểm chứng. Perception mất 1,0 s với xe hai bánh so với 0,0 s với ô tô; range của xe hai bánh lệch xa +73 % dưới 10 m (§4.4.1). Rider height prior sửa độ lệch range nhưng mất một valid threat (Table 4.3.3) và bị gate fail. CARLA không vẽ đèn phanh xe hai bánh nên tín hiệu này chưa được kiểm.
Bằng chứng: §4.4.1, Table 4.3.3.

**I10. OURS và PHONE_OURS là cùng một hệ nhưng valid-threat onset khác nhau đo được. Cái nào là thật?**
Trả lời: OURS là stack được ship, replay qua PC mirror của app trên 11 segment; PHONE_OURS là app chạy trực tiếp trên 6 segment (§4.5.3, §4.5.4). Mirror khớp các dòng lead của app ở mức 0,99983 (§4.3.5), nhưng các lần chạy trực tiếp biến thiên. Khác biệt cho thấy biến thiên giữa lần chạy và replay, không phải hai hệ khác nhau.
Bằng chứng: §4.5.3, §4.5.4, §4.3.5.

## J. Hạn chế và khả năng đánh giá

**J1. Hạn chế lớn nhất của công trình là gì, và vì sao?**
Trả lời: Phạm vi bằng chứng: một tài xế, một điện thoại, một thành phố, ban ngày, 4,31 giờ, không có drive độc lập để kiểm tra lại. Lý do là toàn bộ dữ liệu có nhãn đến từ một ngày lái trong khuôn khổ đề tài. Hệ quả: mọi kết luận cho S12 là giả thuyết, không có claim tổng quát hóa.
Bằng chứng: §4.1, §6.3.

**J2. Giao thức đánh giá của nhóm phát hiện được gì và không phát hiện được gì?**
Trả lời: Phát hiện được: ứng viên có đạt gate đã đăng ký hay không, theo từng segment (bootstrap theo segment), việc tự chỉnh một tham số trên chính segment test (LOSO bảo vệ tham số m, không bảo vệ việc chọn ứng viên trên các segment đã thấy), và cả hai cách đếm onset chưa gán nhãn. Không phát hiện được: hiệu ứng ngoài mẫu, đóng góp riêng của detector, tracker, range, độ tin cậy của cờ threat (kappa 0,070), hiệu ứng nhỏ hơn biến thiên giữa các lần chạy (hai lần chạy A cho 4 và 11 false onset), cảnh báo imminent trên đường thật (5 trên 128), threat mà không hệ nào cảnh báo (chỉ có nhãn cho các onset), và độ chính xác range/TTC trên đường Việt Nam (không có ground truth).
Bằng chứng: §3.4, §4.3.4, §4.4.3, §5.2.

**J3. Làm sao biết một ứng viên fail là thật hay do gate yếu?**
Trả lời: Không phân biệt được hoàn toàn. Báo cáo ghi fail theo gate đã đăng ký, không kết luận "tín hiệu đó vô dụng". Với nhiều gate zero-loss trên ít threat, hoặc gate lane 1 frame bằng 1,56 điểm, độ phân giải thấp. Vì vậy nhóm chỉ nói "không đạt gate".
Bằng chứng: §4.3.3, §4.3.5.

**J4. Nếu làm lại, nhóm sẽ đổi điều gì?**
Trả lời: (1) Có drive thứ hai với tài xế và điện thoại khác, chấm một lần theo luật đã đăng ký; (2) hai người gán nhãn độc lập với hướng dẫn viết sẵn cho cờ threat, và gán lại blind một mẫu onset của OURS; (3) ghi detection thô trên điện thoại để tách detector và tracker trong ablation; (4) ghi commit của app trong mọi lần chạy; (5) đăng ký có dấu thời gian độc lập.
Bằng chứng: §6.4, §6.3.

**J5. Hạn chế nào, nếu giải quyết được, sẽ đổi kết luận nhiều nhất?**
Trả lời: Nhãn threat và drive độc lập. Nếu cờ threat được hai người gán nhất quán, các số valid-threat mới có nghĩa so sánh; nếu có drive mới, S12 hoặc bị bác bỏ hoặc được xác nhận. Hiện tại cả hai đều chưa có.
Bằng chứng: §4.5.1, §6.3. Kết quả zero-loss của S12 dựa trên cờ threat có độ đồng thuận thấp (§4.3 Findings).

**J6. Vì sao nhóm vẫn công bố cả kết quả âm?**
Trả lời: Vì kết quả âm là bằng chứng cho điều không hiệu quả (43 hàng ứng viên, chỉ S12 qua gate zero-loss trên test), và giúp người sau tránh lặp lại. Ẩn chúng sẽ khiến S12 trông mạnh hơn thực tế.
Bằng chứng: §4.3.3, Table C.4.13.

**J7. Nhãn của owner có thể làm lệch kết quả ra sao?**
Trả lời: Cờ threat do owner đặt (71 trên 484 cluster so với 3 của người thứ hai); nhãn của §4.3 một người gán; onset của OURS phần lớn gán trong các phiên không blind. Hệ quả: số valid-threat theo định nghĩa của owner và hàng OURS có thể được lợi. Báo cáo không có bản gán nhãn lại blind để đo độ lệch.
Bằng chứng: §3.4, §4.5.1, §4.5.6.

**J8. Đăng ký trước (pre-registration) của nhóm có đáng tin không?**
Trả lời: Không phải đăng ký độc lập. Đó là file giao thức trong repo, kiểm chứng được qua lịch sử commit. Các amendment có ngày từ 2026-11-12 đến 11-26, sau drive ngày 2026-10-04, nên đăng ký không ngăn việc đã thấy dữ liệu; một số amendment không ghi verdict (Appendix A); các quyết định hậu nghiệm được đánh dấu (ví dụ addendum 75h, rule R30, owner override cho S12). Nhóm gọi là "self-registered".
Bằng chứng: §3.4, §4.3.1, Appendix A.

**J9. Có đo được tỉ lệ bỏ sót (miss) không?**
Trả lời: Không. Nhãn chỉ có cho các onset do một hệ nào đó tạo ra (±5 giây quanh onset); không có cửa sổ không cảnh báo nào được gán nhãn. Vì vậy "0 trên 87 mất" chỉ là so với các cảnh báo đúng của chính S0, và không có claim nào về miss rate hay recall (nhận định của nhóm khi đọc §3.4).
Bằng chứng: §3.4, Table 4.5.2.

**J10. Về thời gian cảnh báo, mô phỏng và xe hai bánh, nhóm không claim gì?**
Trả lời: Không claim về đủ thời gian cảnh báo hay tránh va chạm: NCAP-style 0 trên 7 ở mỗi kịch bản (chủ yếu do ngưỡng 1,5 s), cổng on40 giới hạn thời gian cảnh báo ở tốc độ cao, vòng kín CARLA chỉ đạt gate false warning nhờ R30 chọn hậu nghiệm với luật 3,5 s của pipeline PC, và bản đồ người đi bộ không hợp lệ (SET_TECH_FAIL). Với xe hai bánh: range lệch +73 % dưới 10 m, mất 1,0 s ở perception, đèn phanh chưa kiểm.
Bằng chứng: §4.4.1, §4.4.4, Appendix C.

## H. Mẹo trả lời

- Trả lời theo thứ tự: nói thẳng giới hạn, rồi bằng chứng, rồi mục báo cáo.
- Không dùng "recall", "bắt được threat", "chứng minh", "an toàn".
- Nếu bị hỏi con số không có trong báo cáo, nói rõ chưa có: ví dụ bảng per-segment của S12, mức trùng frame train/test của detector, nhãn blind cho OURS.
