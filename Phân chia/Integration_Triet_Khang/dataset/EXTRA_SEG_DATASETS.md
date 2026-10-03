# Dataset seg bổ sung (thí nghiệm v2) — Cityscapes, nuImages

**Không thay** pack BDD100K v1 mà các nhánh máy đang train. Protocol `train_protocol_v1.json` và `dataset_registry_v1.json` giữ nguyên.
Pack ở đây dùng cho thí nghiệm bổ sung (mask **chính thức** so với mask dẫn xuất của `bdd100k_insseg_yolo_v1`); khi dùng phải
đăng ký pack mới (sha) trước khi train, ghi rõ trong báo cáo là thí nghiệm riêng.

Cùng 8 class / id với pack BDD: 0 pedestrian, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motorcycle, 7 bicycle.

| Pack | Builder | Nguồn (chính thức, cần đăng nhập) | Nhãn | Ghi chú |
|---|---|---|---|---|
| `cityscapes_insseg_yolo_v1.zip` | `build_cityscapes_insseg_yolo_v1.py` | https://www.cityscapes-dataset.com/downloads/ — `gtFine_trainvaltest.zip` (241 MB) + `leftImg8bit_trainvaltest.zip` (11 GB) | instance chính thức `*_gtFine_instanceIds.png` (labelId·1000 + index) | train 2975 / val 500, test bỏ; caravan, trailer, vùng "group" bị bỏ; ảnh PNG copy nguyên byte |
| `nuimages_insseg_yolo_v1.zip` | `build_nuimages_insseg_yolo_v1.py` | https://www.nuscenes.org/nuimages#download — metadata + samples, giải nén chung một dataroot | `object_ann.mask` (COCO RLE base64) chính thức, chỉ key frame | v1.0-train / v1.0-val; không có class rider/train (rider nằm trong mask xe 2 bánh); car gồm van/SUV, truck gồm pickup |

Giới hạn chung: YOLO-seg = 1 polygon / instance → instance bị che tách nhiều mảnh chỉ giữ mảnh lớn nhất (số lượng ghi trong
`PACK_MANIFEST.json` → `notes.multi_part_instances_largest_part_kept`). Instance < 64 px bị bỏ.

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
