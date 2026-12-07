# Dữ liệu và artifact trên Google Drive

Ngày 2026-12-02, dữ liệu dự án trên ổ E: và D: của máy chính đã được đóng gói lên Drive folder `ADAS` rồi xoá bản local.
Mỗi file chỉ bị xoá sau khi Drive server có đúng tên và đúng số byte, và sha256 từng file khớp manifest.

| Cần tìm | Mở |
|---|---|
| Bản đồ folder `ADAS`, cách giải nén và kiểm sha256 | `ADAS/README.md` |
| Thư mục local cũ (ví dụ `E:/FA26AI71_Quan/artifacts/...`, `E:/week_runs/a65`, `D:/FA26AI71_d4`) nằm ở đâu trên Drive | `ADAS/_archive/FA26AI71/INDEX.md` (mỗi dòng: đường dẫn gốc, folder Drive, số part, số file, GB, Drive id) |
| Dataset (BDD100K, CULane, KITTI, nuScenes, CompCars, comma2k19, ...) | `ADAS/DATA_LOCATIONS.md`, `ADAS/data/README.md` |
| Video / GPS A73 (giới hạn truy cập) | `ADAS/FA26AI50_submission/datasets/5_fcw_warning/A73_raw_private/` |

Link folder: https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB

Ánh xạ nhanh các đường dẫn hay gặp trong `docs/ARTIFACTS.md` và báo cáo:

| Đường dẫn local cũ | Trên Drive (dưới `ADAS/`) |
|---|---|
| `E:/FA26AI71_Quan/artifacts/<x>` | `_archive/FA26AI71/artifacts/<x>.zip` (hoặc `.partNN-of-MM.zip`); `lane/`, `experiments/`, `lane/intrusion_next/` giữ thư mục con |
| `E:/FA26AI71_Quan/{carla_captures,a73_10hz,android_lane_teach,transfer,demo_lane_events,LaneTeach_apk}` | `_archive/FA26AI71/FA26AI71_Quan/` |
| `E:/week_runs/a5*`, `a6*`, `c2k*` | `_archive/FA26AI71/week_runs/` (a7x, a75, label_*, demo_* vẫn ở local) |
| `D:/FA26AI71_d4`, `D:/lane_rv2_v3`, `D:/FA26AI71_lane_*`, `D:/FA26AI71_e1`, `D:/safegap_carla`, `D:/kitti_object`, `D:/adas_scratch` | `_archive/FA26AI71/D_drive/<tên>/` |
| `Data/` trong repo (gitignored) | `_archive/FA26AI71/repo_Data/` |
| `E:/Đồ án/data/{canonical,staging,packages}`, `E:/datasets/comma2k19` | `data/canonical/`, `data/staging/`, `data/packages/`, `data/comma2k19/` |
| `E:/Đồ án/upload_packages` | `_archive/FA26AI71/upload_packages.partNN-of-MM.zip` |
