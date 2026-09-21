# Dataset paths - Khang

Data root chuẩn: `E:\Đồ án\data`. Folder bundle không chứa image/video payload.

- Windows PowerShell: `$env:ADAS_DATA_ROOT = 'E:\Đồ án\data'`.
- WSL2: `export ADAS_DATA_ROOT='/mnt/e/Đồ án/data'`.
- Dataset được giao: `canonical/KITTI/Depth`, `canonical/KITTI/Object`, `canonical/KITTI/Tracking`, `canonical/CCD`, `canonical/Integration`.
- Manifest copy dành cho thành viên: `E:\Đồ án\data\members\Khang\manifests`.

Đọc `E:\Đồ án\data\README.md` và README dataset trước khi chạy KITTI Depth/Object/Tracking và CCD. Không resplit, sửa annotation, đổi class order hoặc dùng test để tune.

KITTI Depth hiện chỉ `evaluation-only`: 0 train, 1.000 labeled val, 500 unlabeled test. Không báo fine-tuning.

## Package gửi cho Khang

- Package chuyên sâu: `03_KHANG_DEPTH_TTC` — KITTI Depth labeled val/devkit, KITTI Object labeled training payload và CCD; unlabeled KITTI test payload đã loại.
- Package dùng chung: `00_SHARED_INTEGRATION` — KITTI Tracking dev/val payload và manifests.
- Chạy `python verify_data.py --root <package-root>` cho cả hai package.
- Tạo data root thống nhất bằng `prepare_member_view.py --package-root <khang-root> --package-root <shared-root> --output <merged-data-root>`.
- Trước TTC metric phải khóa `dt_s` và provenance trong `00_SHARED_INTEGRATION/configs/timebase.template.yaml`.
