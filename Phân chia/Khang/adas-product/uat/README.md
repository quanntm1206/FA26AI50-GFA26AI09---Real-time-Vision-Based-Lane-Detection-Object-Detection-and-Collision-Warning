# Bộ UAT cho ADAS web demo

Mục tiêu: đánh giá khả năng dùng (usability) và mức hài lòng khi người dùng tải video/ảnh lái xe, đọc box/làn/khoảng cách/TTC/mức cảnh báo (Safe/Warning/Critical), xem Lịch sử và gửi phản hồi (thumbs up/down, sửa mức).

> Chưa có dữ liệu thật. Thư mục này chỉ chứa công cụ và mẫu trống. Tài liệu hướng người tham gia viết bằng tiếng Việt.

## Nội dung

| File | Vai trò |
|---|---|
| `tasks.md` | 5 nhiệm vụ, tiêu chí thành công, cái cần đo |
| `sus_vi.md` | SUS (Anh + Việt), CSAT, 2 câu hỏi mở, cách điền CSV |
| `sus_form.csv` | Mẫu trống, một dòng/người tham gia |
| `sus_score.py` | Chấm điểm, ra `results/uat_summary.json` + `results/uat_summary.md` |
| `tests/test_sus_score.py` | Test pytest (dữ liệu giả chỉ nằm trong test) |

## Chạy một phiên (khoảng 30-40 phút/người)

1. **Chuẩn bị (người điều phối, trước phiên):** bản demo chạy ổn định, clip KITTI ngắn, người điều phối tự chạy thử để biết đáp án T2-T4 và dung sai T3; đồng hồ bấm giờ; tài liệu in/mở sẵn. Dùng mã ẩn danh (`P01`...).
2. **Đồng ý tham gia (consent), 3 phút:** đọc to và xin đồng ý bằng lời hoặc chữ ký: mục đích; đánh giá **hệ thống chứ không phải người dùng**; tự nguyện, có thể dừng bất cứ lúc nào; dữ liệu ẩn danh (không ghi tên, mặt, biển số); có ghi chép/ghi màn hình hay không (chỉ khi được đồng ý). Không có consent thì không bắt đầu.
3. **Giới thiệu ngắn, 2 phút:** nói vắn tắt hệ thống là gì, không hướng dẫn thao tác. Hỏi nhanh bối cảnh (đã lái xe chưa, quen web upload chưa) vào phiếu điều phối.
4. **5 nhiệm vụ, 15-20 phút:** đọc từng nhiệm vụ trong `tasks.md`, bấm giờ, tối đa 5 phút mỗi nhiệm vụ. Người điều phối im lặng, không gợi ý; ghi lại chỗ vướng.
   - **Think-aloud (tùy chọn):** mời người tham gia nói to điều họ nghĩ. Nếu dùng, dùng cho mọi người tham gia trong cùng đợt (nó có thể làm chậm thời gian, nên không trộn hai cách khi so sánh thời gian). Nhắc nhẹ "bạn đang nghĩ gì?" khi họ im lặng.
5. **Bảng hỏi, 5 phút:** đưa `sus_vi.md` (10 câu SUS, CSAT, 2 câu mở). Người tham gia tự điền, điều phối không giải thích ý nghĩa câu hỏi.
6. **Hỏi lại ngắn, 5 phút:** điều khó nhất, điều gây bất ngờ; ghi lại.
7. **Nhập liệu:** một dòng cho mỗi người trong `sus_form.csv`. Ghi giá trị gốc người tham gia chọn (script tự đảo câu chẵn).

Thứ tự nhiệm vụ cố định T1 đến T5 (T5 phụ thuộc kết quả T1, T4 và T5 liên quan nhau).

## Cỡ mẫu

- **Phát hiện vấn đề (định tính):** Nielsen khuyến nghị 5 người cho nghiên cứu định tính, tốt nhất là lặp nhiều vòng nhỏ; nếu có nhiều nhóm người dùng thì khoảng 3-4 người/nhóm, và nghiên cứu định lượng nên từ 20 người trở lên: https://www.nngroup.com/articles/how-many-test-users/ . Sauro lưu ý 5 người chỉ bắt được ~85% các vấn đề có xác suất >= 31%; vấn đề hiếm hơn cần nhiều người hơn: https://measuringu.com/five-users/ và https://measuringu.com/five-user-85/ .
- **Ước lượng SUS (định lượng):** SUS là thước đo tổng hợp, độ chính xác phụ thuộc n và độ lệch chuẩn; MeasuringU ghi nhận SUS điển hình có SD khoảng 17.7 và cung cấp bảng cỡ mẫu: https://measuringu.com/sample-sizes-for-SUS-benchmark-tests . Ước tính của nhóm (không phải trích nguồn): với SD ~ 17.7 và n = 12, biên sai số 95% khoảng +/- 11 điểm; n = 5 còn rộng hơn nhiều.
- **Khuyến nghị cho nhóm:** tối thiểu 5 người để tìm lỗi giao diện (vòng 1, sửa rồi test lại); cố gắng 12-20 người cho một con số SUS có khoảng tin cậy chấp nhận được. Với n nhỏ, báo cáo n và CI cạnh điểm SUS, không rút kết luận mạnh. Người tham gia nên đại diện đối tượng dùng thật (người lái xe), không chỉ thành viên nhóm.

## Chấm điểm

```
cd uat
python sus_score.py sus_form.csv        # mặc định: sus_form.csv, kết quả vào results/
python -m pytest -q                     # chạy test
```

- **SUS mỗi người:** câu lẻ lấy x-1, câu chẵn lấy 5-x, cộng 10 giá trị rồi x 2.5 (0-100) (Brooke 1996). Trung bình, SD, CI 95% bootstrap có seed cố định (`--seed`, `--boot`).
- **CSAT:** % hài lòng = tỉ lệ người chọn 4 hoặc 5.
- **Nhiệm vụ:** tỉ lệ thành công mỗi task; trung vị thời gian chỉ trên các lần thành công.
- **Diễn giải:** (a) thang chữ cái đường cong Sauro-Lewis (2016), bảng tại https://measuringu.com/interpret-sus-score/ (gốc: Sauro & Lewis, *Quantifying the User Experience*, 2nd ed., 2016; tóm tắt trong Lewis 2018, JUS 13(3): https://uxpajournal.org/wp-content/uploads/sites/7/pdf/JUS_Lewis_May2018.pdf ); ví dụ: 68 ~ C (trung bình, 50th percentile), 80.8-84 = A, >= 84.1 = A+. Không dùng nhãn tính từ của Bangor, Kortum & Miller (2009): không mở được bài gốc để đối chiếu các mốc (đã thử uxpajournal.org, ACM, Semantic Scholar ngày 2026-11-12).
- Dòng sai giá trị (ngoài 1-5, thiếu SUS/CSAT, thời gian <= 0 hoặc > 3600 s, success khác 0/1) bị loại và in ra; script in `n`. Dưới 1 dòng hợp lệ thì từ chối chạy (thoát mã 2). Với n < 8 có cảnh báo trong bảng.

## Về bản dịch tiếng Việt

Tìm kiếm web ngày 2026-11-12 (các cụm từ tiếng Anh và tiếng Việt về SUS Vietnamese validation) **không tìm thấy bản SUS tiếng Việt nào được công bố kèm kiểm định tâm trắc**; chỉ thấy các bản SUS ngôn ngữ khác (Thụy Điển: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11756840/ ; Tây Ban Nha: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7773510/ ) và một thang khác đã Việt hóa (UtEQ, không phải SUS). Do tìm kiếm không toàn diện (chưa tra Google Scholar / tạp chí Việt Nam), không thể khẳng định tuyệt đối là không tồn tại. Vì vậy bản trong `sus_vi.md` được gắn nhãn **"bản dịch của nhóm, chưa thẩm định"**. Khi báo cáo, nêu rõ điều này và coi so sánh với thang chuẩn quốc tế là tham khảo.

## Quyền riêng tư

Không lưu tên/email người tham gia trong CSV; không commit dữ liệu thật nếu chưa được đồng ý; các clip KITTI dùng theo giấy phép KITTI.
