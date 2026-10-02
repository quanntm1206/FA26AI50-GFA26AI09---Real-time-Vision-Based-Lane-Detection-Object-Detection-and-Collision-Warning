# BDD100K instance segmentation → pack cho yolo11s-seg / yolov8s-seg

Trạng thái: **chờ người dùng tải** (cần đăng ký tài khoản BDD100K; nhóm không tạo tài khoản thay). Chưa có pack → gate SEG-01 = PENDING.

## Dữ liệu cần tải (bộ 10K)
Theo tài liệu BDD100K: ins_seg là bộ 10K ảnh, chia 7.000 train / 1.000 val / 2.000 test (test không có nhãn công khai); nhãn có 3 dạng: bitmask PNG, polygon JSON, RLE JSON (`ins_seg_train.json`, `ins_seg_val.json`). Nguồn: [BDD100K Label Format](https://doc.bdd100k.com/format.html), [Data Download](https://doc.bdd100k.com/download.html), [bdd100k-models ins_seg](https://github.com/SysCV/bdd100k-models/tree/main/ins_seg).
Tải gói ảnh **10K Images** và gói nhãn **Instance Segmentation** (ưu tiên dạng polygons; RLE cũng được nhưng cần `pycocotools`).

## Đặt vào đây (không sửa, không đổi tên)
```text
E:\Đồ án\data\canonical\BDD100K_insseg\
  images\10k\train\*.jpg      (7.000)
  images\10k\val\*.jpg        (1.000)
  labels\ins_seg\polygons\ins_seg_train.json   (hoặc labels\ins_seg\rles\...)
  labels\ins_seg\polygons\ins_seg_val.json
```
Không đưa ảnh test vào pack. Theo `E:\Đồ án\data\README.md`, dữ liệu mở rộng đi qua `staging` + audit trước `canonical` nếu nhóm áp dụng quy trình đó.

## Build pack
```powershell
cd "E:\Đồ án\data\packages"
python build_bdd100k_insseg_yolo_pack_v1.py --check-only     # chỉ kiểm, in số ảnh/instance/nhãn bị bỏ
python build_bdd100k_insseg_yolo_pack_v1.py                  # ghi bdd100k_insseg_yolo_v1.zip + .zip.sha256.json
```
- Class id 0–7: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle (trùng id 0–7 của pack detection).
- Bỏ (có đếm trong `PACK_MANIFEST.json`): category khác 8 class trên, nhãn `crowd`/`ignore`.
- Sau khi build: Quân ghi sha256 của zip vào `protocol/dataset_registry_v1.json → packs.bdd100k_insseg_yolo_v1.sha256` (thay `PENDING_PACK_BUILD`). File registry tách khỏi protocol nên kết quả detection đã train **không** bị mất hiệu lực. Sau đó máy vừa/mạnh mới train seg.

License: BDD100K chỉ dùng cho nghiên cứu, **không** đưa pack lên GitHub/Drive công khai.
