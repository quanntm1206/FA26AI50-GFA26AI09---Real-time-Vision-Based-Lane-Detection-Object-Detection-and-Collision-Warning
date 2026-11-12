# 5 nhiệm vụ UAT (tiếng Việt)

Người điều phối đọc từng nhiệm vụ cho người tham gia, **không chỉ dẫn cách thao tác**. Bấm giờ từ lúc người tham gia bắt đầu đến lúc họ tuyên bố xong (hoặc bỏ cuộc). Giới hạn mỗi nhiệm vụ: 5 phút; quá giờ thì ghi thất bại (0) và chuyển tiếp. Chuẩn bị trước một clip KITTI ngắn (ví dụ 10-20 giây) và đã biết đáp án (khung hình/giây xuất hiện Warning, mức đúng) bằng cách người điều phối chạy thử trước; ghi đáp án vào phiếu điều phối, KHÔNG ghi vào CSV.

| Task | Kịch bản cho người tham gia | Tiêu chí thành công (1 điểm nếu đạt tất cả) | Ghi lại |
|---|---|---|---|
| **T1. Tải clip** | "Bạn có một đoạn video lái xe. Hãy tải lên và xem kết quả phân tích." | Tải clip KITTI lên mà không cần trợ giúp; hệ thống xử lý xong và hiển thị video/ảnh có khung bao (box), làn đường, khoảng cách (m), TTC (s), mức cảnh báo. | `t1_success`, `t1_time_s` (từ lúc bắt đầu đến khi thấy kết quả đầy đủ); lỗi/thông báo lỗi; số lần thử |
| **T2. Đọc khoảng cách/TTC xe phía trước** | "Tại khung hình/thời điểm do người điều phối chỉ định, cho biết xe phía trước cách bao nhiêu mét và TTC là bao nhiêu giây." | Đọc đúng xe dẫn đầu (xe cùng làn phía trước); khoảng cách và TTC nói ra khớp giá trị hiển thị (sai số làm tròn 1 đơn vị hiển thị); nêu đúng đơn vị m và s. | `t2_success`, `t2_time_s`; có nhầm sang xe khác/làn khác không; có hiểu "TTC" không (hỏi lại bằng lời) |
| **T3. Tìm lúc xuất hiện Warning** | "Hãy tìm thời điểm đầu tiên hệ thống cảnh báo mức Warning." | Chỉ ra đúng thời điểm/khung hình đầu tiên mức Warning (dung sai: +/- 1 giây hoặc +/- 5 khung hình, ghi dung sai vào phiếu điều phối trước phiên). | `t3_success`, `t3_time_s`; cách tìm (kéo thanh thời gian, xem bảng, xem từng khung) |
| **T4. Sửa cảnh báo sai** | "Ở một thời điểm hệ thống báo mức chưa đúng theo bạn. Hãy gửi phản hồi sửa lại mức cảnh báo." | Dùng chức năng phản hồi (thumbs down + chọn mức đúng Safe/Warning/Critical) và gửi thành công; hệ thống xác nhận đã lưu; người tham gia chọn mức theo đúng yêu cầu của người điều phối. | `t4_success`, `t4_time_s`; có tìm thấy nút thumbs không; có hiểu "sửa mức" không; ghi lại lời nói thành tiếng |
| **T5. Mở lại kết quả cũ từ Lịch sử** | "Hãy mở lại kết quả của clip bạn tải lên lúc đầu." | Vào trang History, tìm đúng mục của clip T1, mở được kết quả (cùng giá trị như lần đầu); phản hồi ở T4 hiển thị nếu hệ thống hỗ trợ. | `t5_success`, `t5_time_s`; có nhầm với mục khác không |

## Quy tắc ghi chép

- Thời gian đo bằng đồng hồ bấm giờ, đơn vị giây, làm tròn đến 1 giây. Chỉ tính thời gian **nhiệm vụ thành công** khi báo cáo trung vị (bỏ thất bại).
- Mỗi nhiệm vụ ghi thêm: số lần trợ giúp (nếu người điều phối phải gợi ý thì task = 0), lỗi hệ thống, câu nói đáng chú ý, mức độ nghiêm trọng (0 không có, 1 nhỏ, 2 trung bình, 3 chặn).
- Mức nghiêm trọng và ghi chú nằm trong phiếu điều phối riêng (giấy/ghi chú), không nằm trong `sus_form.csv`.
- Không bao giờ điền thay giá trị người tham gia không đưa ra; ô trống là hợp lệ cho thời gian, không hợp lệ cho SUS/CSAT.
