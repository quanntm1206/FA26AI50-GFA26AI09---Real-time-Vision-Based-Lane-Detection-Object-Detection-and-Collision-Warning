# Dataset bổ sung cho Object (thí nghiệm v2) — nuImages, Cityscapes, MIO-TCD

**Không thay** pack BDD100K v1 mà các nhánh máy đang train. Protocol `train_protocol_v1.json` và `dataset_registry_v1.json` giữ nguyên.
Pack ở đây dùng cho thí nghiệm bổ sung (mask **chính thức** so với mask dẫn xuất của `bdd100k_insseg_yolo_v1`); khi dùng phải
đăng ký pack mới (sha) trước khi train, ghi rõ trong báo cáo là thí nghiệm riêng.

Cùng 8 class / id với pack BDD: 0 pedestrian, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motorcycle, 7 bicycle.

| Pack | Builder | Nguồn (chính thức, cần đăng nhập) | Nhãn | Ghi chú |
|---|---|---|---|---|
| `cityscapes_insseg_yolo_v1.zip` | `build_cityscapes_insseg_yolo_v1.py` | https://www.cityscapes-dataset.com/downloads/ — `gtFine_trainvaltest.zip` (241 MB) + `leftImg8bit_trainvaltest.zip` (11 GB) | instance chính thức `*_gtFine_instanceIds.png` (labelId·1000 + index) | train 2975 / val 500, test bỏ; caravan, trailer, vùng "group" bị bỏ; ảnh PNG copy nguyên byte |
| `nuimages_insseg_yolo_v1.zip` | `build_nuimages_insseg_yolo_v1.py` | công khai trên AWS Open Data: `https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/nuimages-v1.0/nuimages-v1.0-all-metadata.tgz` (639,386,088 B) + `…-all-samples.tgz` (16,381,401,772 B); trang chính thức https://www.nuscenes.org/nuimages — giải nén chung một dataroot | `object_ann.mask` (COCO RLE base64) chính thức, chỉ key frame | v1.0-train / v1.0-val; không có class rider/train (rider nằm trong mask xe 2 bánh); car gồm van/SUV, truck gồm pickup |
| `miotcd_det_yolo_v1.zip` (**detect**, không mask) | `build_miotcd_det_yolo_v1.py` | https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar (3,739,303,424 B, không cần đăng nhập) | box chính thức `gt_train.csv`, 11 class gốc: articulated_truck, bicycle, bus, car, motorcycle, motorized_vehicle, non-motorized_vehicle, pedestrian, pickup_truck, single_unit_truck, work_van | **loại xe chi tiết** (pickup/van/xe tải) mà BDD không có; KHÔNG có SUV/sedan riêng (SUV = car); camera giám sát giao thông góc cao, khác camera trên xe; test không nhãn → val = id % 10 == 0 |

Giới hạn chung: YOLO-seg = 1 polygon / instance → instance bị che tách nhiều mảnh được **nối thành 1 polygon bằng cầu nối bề rộng 0** (không mất diện tích; chỉ giữ mảnh lớn nhất làm mất trung vị 30 % mask trên nuImages val). Số instance được nối: `PACK_MANIFEST.json` → `notes.multi_part_instances_merged`. Instance < 64 px bị bỏ.

## Chạy (máy Quân, Python có `opencv-python` + `numpy`)
```powershell
cd "Phân chia\Integration_Triet_Khang\dataset"
python build_cityscapes_insseg_yolo_v1.py --images-zip "E:\Đồ án\data\staging\Cityscapes\leftImg8bit_trainvaltest.zip" --gt-zip "E:\Đồ án\data\staging\Cityscapes\gtFine_trainvaltest.zip" --out "E:\Đồ án\data\packages\cityscapes_insseg_yolo_v1.zip"
python build_nuimages_insseg_yolo_v1.py --dataroot "E:\Đồ án\data\staging\nuImages" --out "E:\Đồ án\data\packages\nuimages_insseg_yolo_v1.zip"
```
Builder không ghi đè pack đã có, ghi `.partial` rồi đổi tên, sinh `<pack>.zip.sha256.json` cạnh zip.
Test (dữ liệu tổng hợp): `python -m pytest -q gates/tests/test_extra_seg_builders.py`.

## License
Cityscapes: chỉ nghiên cứu/giảng dạy phi thương mại, không phát tán lại. nuImages: điều khoản nuScenes, phi thương mại.
Không đưa pack lên Drive/GitHub công khai.
