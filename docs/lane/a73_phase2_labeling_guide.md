# Hướng dẫn gán nhãn VN A73 — pha 2 (bản giao người duyệt)

**Ưu tiên:** 597 frame `eval` trước (400 ngày, 167 đêm, 30 chạng vạng). Đây là tập đánh giá đóng băng theo block/clip; **không** dùng ảnh hoặc nhãn `eval` để fine-tune, chọn threshold hay chọn checkpoint. `embargo` cũng không đưa vào pool train. Xem `eval_manifest.json` và `eval_split.csv` trong thư mục artifact. Chỉ sau khi người duyệt chốt nhãn mới được tính accuracy.

**Lưu ý nguồn:** 197 ảnh đêm/chạng vạng là từ dashcam khác A73. Mốc `mtime` của các clip eval trải từ 2022–2026 và `same_a73_drive=unknown_clock_or_other_day`; timestamp cháy trên ít nhất `VID_017` cho thấy 2023-09-28. Không được gọi chúng là ảnh đêm **cùng chuyến A73 2026-10-04** hoặc so day/night như hai điều kiện cùng camera/tuyến cho tới khi đồng bộ được xác minh.

## Gói nhập CVAT

Tạo **project VN riêng**, task đầu `VN A73 eval 597`. Gói nằm tại `E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/cvat_v1/`:

1. `cvat_eval_images.zip`: 597 ảnh **gốc**, tên file phẳng/duy nhất. Nạp ảnh vào task; không nạp overlay thay ảnh.
2. `cvat_eval_annotations.xml`: gợi ý pseudo theo CVAT for images 1.1. Import vào **đúng task** sau khi task có đủ ảnh, xác nhận tên ảnh khớp và đếm 597 ảnh, 1.169 polyline, 2.258 box. Dạng XML tuân theo [CVAT exporter/parser](https://github.com/cvat-ai/cvat/blob/develop/cvat/apps/dataset_manager/formats/cvat.py); **chưa được kiểm nhập trên server local** nên kiểm thử một task nhỏ trước.
3. `cvat_frame_map.csv`: tên trong CVAT ↔ `frame_file` gốc ↔ split. `cvat_all_annotations.xml` chứa gợi ý cho toàn bộ 8.378 ảnh, **không** import vào task eval 597.

Mỗi shape có `source=auto`, `reviewed=false`; **không phải ground truth**. Sau khi sửa, đổi `reviewed=true`, chuyển job cho người kiểm tra thứ hai nếu có, rồi export nhãn và hash bản export. Nếu CVAT server vẫn chưa chạy, giữ gói nguyên vẹn, không đánh dấu đã nhập.

## Lane/vạch

- Vẽ một polyline dọc **tâm của mỗi vạch nhìn thấy** từ gần xe tới xa, chỉ trong phần ảnh quan sát được. Không nối xuyên chỗ bị xe/đảo chắn che; kết thúc tại điểm vạch mất dấu. Không kéo tới vanishing point theo suy đoán.
- Với cặp vạch đôi, dùng **một polyline tâm cặp** và `multiplicity=double`; nếu một bên liền một bên đứt: `type=mixed`, `multiplicity=double`. Với vạch đơn: `single`. `type`: `solid`/`broken`/`mixed`/`unknown`; `color`: `white`/`yellow`/`unknown`.
- `side=left/right` chỉ dành cho biên làn ego tương ứng. Các vạch làn khác để `unknown`; gán tay nếu nhiệm vụ cần. Trường hợp model gán side/type sai phải sửa, không giữ nhãn chỉ vì confidence cao. CLRNet/UFLD không xuất score từng lane trong decoder hiện tại.
- Đêm, phản quang, vạch cũ, che khuất, đường cong, mép lề và bóng sáng: dùng `unknown` khi không đủ chứng cứ, ghi chú và đưa vào lượt duyệt khó. Không coi mép đường/tường là vạch. Clip `VID_095`, `VID_101`, `VID_190` đã cách ly khỏi tập eval theo `a73_phase2_exclusions.csv`.

## Object/box

Thứ tự lớp khóa của dự án BDD100K (`src/adas_baselines/detection/bdd100k.py`): `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`. Vẽ box khít vật thể quan sát được; vật bị che một phần thì box theo phần thấy rõ, đánh dấu che khuất theo quy ước CVAT/job. Không đoán vật thể ngoài ảnh. Chỉ dùng lớp trong danh sách; nếu bất định, gắn cờ để adjudicate, không đổi class order.

Gợi ý box dùng `yolov10s.pt` **COCO pretrained local**, không phải checkpoint `best.pt` huấn luyện BDD/VN. Mapping tự động: COCO `person→pedestrian`, `stop sign→traffic sign`, các lớp `car/truck/bus/train/motorcycle/bicycle/traffic light` giữ tên. **`rider` không có pseudo tương ứng**: người đang điều khiển xe hai bánh phải kiểm tra và gán tay theo định nghĩa BDD. `traffic sign` pseudo chỉ bắt được `stop sign`; phải tìm biển báo khác bằng mắt. Xem cả false positive và vật thể model bỏ sót.

## Quy trình chốt eval

1. Đếm đúng 597 ảnh, rà lại contact sheet và từng frame trong task; đánh dấu ảnh sai tuyến/camera/không dùng được. Đừng âm thầm thay ảnh trong split đã đóng băng; nếu loại, ghi reason và version mới của split.
2. Sửa polyline, thuộc tính vạch, box/class; chuyển `reviewed=true` chỉ khi **toàn bộ frame** đã rà. Kiểm chéo ít nhất mẫu night/dusk và frame có nhiều xe/vạch đôi; ghi tỷ lệ đồng thuận trước khi công bố số liệu.
3. Export nhãn người duyệt, SHA-256 file export, lưu mapping + version trong artifact. Chạy evaluator trên `eval` duy nhất; báo coverage và metric theo day/dusk/night cùng interval, không dùng pseudo làm GT.

**Ước công (chưa đo):** gói eval hiện có trung bình ~1,96 polyline và ~3,78 box/frame pseudo. Dự trù 1–2,5 phút/frame để kiểm/sửa, tức ~10–25 giờ cho 597 frame, **chưa tính** duyệt chéo và giải quyết trường hợp khó. Làm pilot 30 frame (có đêm/chạng vạng) và đo thời gian thực rồi cập nhật kế hoạch; người gán nhãn/duyệt hiện chưa chốt.
