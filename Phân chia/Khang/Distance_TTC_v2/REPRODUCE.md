# Tái lập kết quả

## 0. Chuẩn bị

- **Dữ liệu** đặt theo `config.yaml` → `paths`, tính từ thư mục gốc `Do_an`; đổi gốc bằng biến môi trường `DTT_ROOT`:
  - KITTI Object training (`image_2`, `label_2`, `calib`);
  - KITTI Tracking training;
  - cache detection YOLOv10s (`paths_extra.detections_cache`).
- **Môi trường:** `requirements-venv.txt` (gọi là V) và `requirements-venv_paper.txt` (gọi là P). Bảng script nào dùng env nào: `scripts/README.md`.
- **Model depth:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`, revision `fd2c220…` (`config.yaml` → `v6.fm_revision`), cache tại `v6.hf_home` hoặc biến `DTT_HF_HOME`.

## 1. Đầu vào đã ghim

Mọi số trong báo cáo dùng các run ghi trong `protocols/inputs.json` → `pins`.
- `dtt.config.latest_run` trả về đúng các run này: lấy `outputs/<pin>` nếu có, không thì lấy bản đã commit ở `results/<pin>`.
- Đặt `DTT_UNPINNED=1` để dùng run mới nhất.
- `results/MANIFEST.json` ghi SHA-256 từng file.

## 2. Kiểm nhanh, không mở Test (khoảng 3 phút, cần GPU cho cache có sẵn)

```bash
cd Distance_TTC_v2
V=/d/adas_work/.venv/Scripts/python.exe
$V -m pytest -q tests
$V scripts/91_verify_reproduce.py          # chạy lại 52 + 53, so 155 số với results/ -> "ALL MATCH"
$V scripts/90_snapshot_results.py --check  # results/ khớp outputs/
```

## 3. Chuỗi đầy đủ

1. **Dữ liệu và chia tập:**
   ```bash
   $V scripts/00_data_stats.py
   $V scripts/01_make_split.py
   ```
2. **Baseline và V1–V3 (mốc tâm, Val):**
   ```bash
   $V scripts/03_run_distance.py --eval-split val --boxes both
   $V scripts/04_run_ttc.py --boxes gt
   $V scripts/04_run_ttc.py --boxes yolo
   ```
3. **Chương V:**
   ```bash
   P=/d/adas_work/.venv_paper/Scripts/python.exe
   $P scripts/10_audit_repeatability.py
   $P scripts/11_audit_accuracy.py
   $V scripts/12b_disnet_reference.py
   $P scripts/12_select_on_val.py
   $P scripts/13_independence_tracking.py
   $P scripts/15_lodo.py
   $P scripts/14_confirm.py
   $P scripts/16_carla_exploratory.py
   $P scripts/17_v4_figures.py
   ```
4. **Chương VII (FUc):**
   ```bash
   $V scripts/50_fm_cache.py               # khoảng 13 phút trên RTX 5060 Ti
   $V scripts/52_select_v6.py
   $V scripts/53_lodo_v6.py
   ```

## 4. Test D3

D3 đã mở 3 lần. Lịch sử mở: `results/TEST_OPENED*.json`; kết quả: `results/20261105T074034Z_test3_confirm/test3_confirm.json`.

`56_test3_confirm.py` luôn từ chối chạy lại vì file khoá đã tồn tại. Muốn kiểm số Test thì so `test3_confirm.json` với SHA-256 trong `results/MANIFEST.json`, không cần mở lại D3.
