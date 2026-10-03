# BDD100K seg pack (`bdd100k_insseg_yolo_v1.zip`) — ĐÃ BUILD 2026-10-03

| | |
|---|---|
| File | `E:\Đồ án\data\packagesdd100k_insseg_yolo_v1.zip` + `.zip.sha256.json` |
| SHA-256 | `a9e7505614cf46cd4305d325f3c2ade1e5f50e494308ba04f2fa8cdf42d562bf` (đã ghi vào `protocol/dataset_registry_v1.json`) |
| Kích thước | 1.06 GB, train 7.000 / val 1.000 (test không đưa vào) |
| Instance | car 33.011 · pedestrian 7.993 · truck 3.897 · bus 1.693 · bicycle 801 · rider 486 · motorcycle 391 · train 87 |
| Builder | `dataset/build_bdd100k_insseg_from_semantic_v1.py` |

## Nguồn và giới hạn (phải ghi trong báo cáo)
- Gói nhãn instance chính thức (`bdd100k_ins_seg_labels_trainval.zip`) **không còn được host**: mirror trong tài liệu `dl.cv.ethz.ch` trả NXDOMAIN, portal `bdd-data.berkeley.edu` không có file này (kiểm 2026-10-03).
- Pack dùng 2 file **chính thức** còn tải được từ portal BDD (`http://128.32.162.150/bdd100k/`): `bdd100k_images_10k.zip` và `bdd100k_seg_maps.zip` (semantic train-id 0–18, 255 = bỏ qua).
- **Mask là nhãn DẪN XUẤT**: mỗi instance = một vùng liên thông (8-connected) của một class đối tượng trong semantic map; vùng < 64 px bị bỏ. Hai vật cùng class chạm nhau bị gộp một mask; vật bị che tách đôi thành 2 mask. Người dùng chọn phương án này ngày 2026-10-03.
- Ánh xạ: 11 person→pedestrian, 12 rider, 13 car, 14 truck, 15 bus, 16 train, 17 motorcycle, 18 bicycle (id pack 0–7 trùng id detection 0–7). Kiểm trên 200 ảnh: sky ở hàng trung bình 0.16, road 0.73 (28 % pixel), car 0.56 (10 % pixel).
- License BDD100K: chỉ nghiên cứu, **không** đưa lên Drive/GitHub công khai.

## Dùng trên máy vừa / mạnh
Copy `bdd100k_insseg_yolo_v1.zip` **kèm** `bdd100k_insseg_yolo_v1.zip.sha256.json`, chạy runner với `-SegZip` / `--seg-zip`.
