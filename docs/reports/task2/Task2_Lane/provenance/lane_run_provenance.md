# Provenance các run CULane trong báo cáo Lane Task 2

Sinh tự động bằng `collect_lane_provenance.py`; chi tiết lệnh chạy trong `lane_run_provenance.json`.

| Run | Seed | Epoch | Checkpoint SHA-256 (12) | Config SHA-256 (12) | Config trong repo | Commit (chọn / test) | Val F1 | Test F1 |
|---|---|---|---|---|---|---|---|---|
| ufld_screen_seed17 | 17 | 49 | `14f510799280` | `dad55b21c00e` | configs/ufld_screen_seed17/culane.py | `fcd3b5d` / `fcd3b5d` | 73.99 | 69.35 |
| ufld_confirm_seed29 | 29 | 49 | `a8ff90ef294f` | `dad55b21c00e` | configs/ufld_confirm_seed29/culane.py | `5e5601f` / `5e5601f` | 74.11 | 69.44 |
| ufld_confirm_seed43 | 43 | 49 | `36bf0f4a6975` | `dad55b21c00e` | configs/ufld_confirm_seed43/culane.py | `5e5601f` / `5e5601f` | 74.75 | 69.54 |
| laneatt_screen_seed17 | 17 | 15 | `9d03c563cbe3` | `8e45de323f80` | configs/laneatt_screen_seed17/config.yaml | `fcd3b5d` / `fcd3b5d` | 75.96 | 74.91 |
| laneatt_confirm_seed29 | 29 | 15 | `9d80085c81f4` | `1eb858a5d884` | configs/laneatt_confirm_seed29/laneatt_culane_resnet18.yml | `fcd3b5d` / `5e5601f` | 76.9 | 75.36 |
| laneatt_confirm_seed43 | 43 | 15 | `60c9be2a007f` | `d9efff83f216` | configs/laneatt_confirm_seed43/laneatt_culane_resnet18.yml | `fcd3b5d` / `5e5601f` | 77.49 | 74.58 |
| clrnet_confirm_seed17 | 17 | 15 | `db2824a8c380` | `03f7e092b38a` | configs/clrnet_confirm_seed17/config.py | `fcd3b5d` / `5e5601f` | 80.38 | 79.29 |
| clrnet_confirm_seed29 | 29 | 15 | `b87e1b01af05` | `03f7e092b38a` | configs/clrnet_confirm_seed29/config.py | `fcd3b5d` / `5e5601f` | 79.55 | 78.87 |
| clrnet_confirm_seed43 | 43 | 15 | `7d79c25994d3` | `03f7e092b38a` | configs/clrnet_confirm_seed43/config.py | `fcd3b5d` / `5e5601f` | 79.75 | 79.26 |
