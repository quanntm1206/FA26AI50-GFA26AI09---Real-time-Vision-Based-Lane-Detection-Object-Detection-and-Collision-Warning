# Dataset paths - Triết

Data root chuẩn: `E:\Đồ án\data`. Folder bundle không chứa image/video payload.

- Windows PowerShell: `$env:ADAS_DATA_ROOT = 'E:\Đồ án\data'`.
- WSL2: `export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'`.
- Kaggle: `export ADAS_DATA_ROOT='/kaggle/input/<private-dataset-name>'`.
- Dataset được giao: `canonical/BDD100K`, `canonical/KITTI/Tracking`, `canonical/Integration`.
- Manifest copy dành cho thành viên: `E:\Đồ án\data\members\Triết\manifests`.

Đọc `E:\Đồ án\data\README.md` và README dataset trước khi chạy BDD100K và KITTI Tracking. Không resplit, sửa annotation, đổi class order hoặc dùng test để tune.

## Package gửi cho Triết

- Private Kaggle Dataset 1: `01_TRIET_KAGGLE` — 69.863 labeled train, 10.000 labeled val, không chứa BDD test unlabeled.
- Private Kaggle Dataset 2: `00_SHARED_INTEGRATION` — Integration dev/val và KITTI Tracking payload tương ứng.
- Trong từng package chạy `python verify_data.py --root .`; chỉ train khi nhận `READY`.
- Dùng `prepare_member_view.py --package-root <triet-root> --package-root <shared-root> --output /kaggle/working/fa26ai71-data`, sau đó đặt `ADAS_DATA_ROOT=/kaggle/working/fa26ai71-data`.
- YOLO config nằm tại `01_TRIET_KAGGLE/bdd100k.yaml`; chạy từ package root hoặc tạo runtime config tuyệt đối trong notebook.
