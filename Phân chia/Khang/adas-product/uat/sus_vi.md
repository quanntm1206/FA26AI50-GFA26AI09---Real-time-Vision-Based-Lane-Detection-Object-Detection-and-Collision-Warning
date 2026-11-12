# Bảng hỏi SUS + CSAT (tiếng Việt)

> **Trạng thái bản dịch: bản dịch của nhóm, chưa thẩm định.**
> Tìm kiếm ngày 2026-11-12 không thấy bản SUS tiếng Việt đã được công bố và kiểm định tâm trắc (xem README.md). Vì vậy điểm SUS so sánh với chuẩn quốc tế (Sauro-Lewis) chỉ mang tính tham khảo.

Nguồn thang đo gốc: Brooke, J. (1996). *SUS: A "quick and dirty" usability scale.* In Jordan et al. (Eds.), Usability Evaluation in Industry. Taylor & Francis.

## Hướng dẫn cho người tham gia

Sau khi dùng thử hệ thống, hãy chọn mức độ đồng ý với từng câu: **1 = Hoàn toàn không đồng ý ... 5 = Hoàn toàn đồng ý**. Hãy trả lời theo cảm nhận đầu tiên; không có đáp án đúng/sai. Nếu không chắc, chọn 3.

| # | English (Brooke 1996) | Tiếng Việt (bản dịch của nhóm) |
|---|---|---|
| 1 | I think that I would like to use this system frequently. | Tôi nghĩ mình sẽ muốn sử dụng hệ thống này thường xuyên. |
| 2 | I found the system unnecessarily complex. | Tôi thấy hệ thống phức tạp một cách không cần thiết. |
| 3 | I thought the system was easy to use. | Tôi thấy hệ thống dễ sử dụng. |
| 4 | I think that I would need the support of a technical person to be able to use this system. | Tôi nghĩ mình sẽ cần sự hỗ trợ của một người có chuyên môn kỹ thuật để có thể sử dụng hệ thống này. |
| 5 | I found the various functions in this system were well integrated. | Tôi thấy các chức năng khác nhau trong hệ thống được tích hợp tốt với nhau. |
| 6 | I thought there was too much inconsistency in this system. | Tôi thấy hệ thống có quá nhiều điểm không nhất quán. |
| 7 | I would imagine that most people would learn to use this system very quickly. | Tôi cho rằng hầu hết mọi người sẽ học cách dùng hệ thống này rất nhanh. |
| 8 | I found the system very cumbersome to use. | Tôi thấy hệ thống rất rườm rà, khó thao tác. |
| 9 | I felt very confident using the system. | Tôi cảm thấy rất tự tin khi sử dụng hệ thống. |
| 10 | I needed to learn a lot of things before I could get going with this system. | Tôi cần học rất nhiều điều trước khi có thể bắt đầu sử dụng hệ thống này. |

Chấm điểm (xử lý bởi `sus_score.py`, người tham gia không cần biết): câu lẻ = x-1, câu chẵn = 5-x, tổng x 2.5 (0-100).

## CSAT (1-5)

**Nhìn chung, bạn hài lòng đến mức nào với hệ thống cảnh báo va chạm này?**
1 = Rất không hài lòng, 2 = Không hài lòng, 3 = Bình thường, 4 = Hài lòng, 5 = Rất hài lòng.

## Câu hỏi mở

1. **Vấn đề lớn nhất** bạn gặp khi dùng hệ thống là gì?
2. Bạn **đề xuất** điều gì để hệ thống tốt hơn?

## Cách điền `sus_form.csv`

Một dòng cho mỗi người tham gia (dùng mã ẩn danh như `P01`, không ghi tên).

| Cột | Ý nghĩa |
|---|---|
| `participant_id` | mã ẩn danh |
| `sus_1`..`sus_10` | 1-5 như bảng trên (ghi đúng giá trị người tham gia chọn, KHÔNG tự đảo) |
| `csat` | 1-5 |
| `tN_success` | 1 = hoàn thành đúng tiêu chí, 0 = không (N = 1..5, xem tasks.md) |
| `tN_time_s` | thời gian (giây) của task N; để trống nếu không đo được |
| `biggest_problem`, `suggestion` | câu trả lời mở (đặt trong dấu nháy kép nếu có dấu phẩy) |
