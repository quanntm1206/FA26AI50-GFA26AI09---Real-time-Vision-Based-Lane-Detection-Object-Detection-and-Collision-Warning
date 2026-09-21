# Môi trường cho full pipeline

Mỗi bundle chứa đủ lane, detection, depth/TTC và CARLA configs/notebooks. Chỉ tạo environment cần cho công việc đang chạy; không cố gộp các official repositories cũ vào một environment duy nhất.

```bash
conda env create -f envs/lane.yml
conda env create -f envs/detection.yml
conda env create -f envs/depth.yml
```

Sau khi activate environment tương ứng:

```bash
python -m pip install -e .
```

CARLA chạy phía Windows bằng `envs/carla-windows.yml`. Các environment files không tự tải dataset, official repository hoặc checkpoint. Luôn đặt `ADAS_DATA_ROOT` và kiểm tra checkpoint local trước khi bật full run.
