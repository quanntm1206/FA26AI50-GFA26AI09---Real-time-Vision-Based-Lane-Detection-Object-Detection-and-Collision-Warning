# Môi trường cho track Depth/TTC của Khang

Đọc `../SETUP_ENVIRONMENT.md` trước khi chạy bất kỳ lệnh cài đặt nào. Máy RTX 5060 Ti dùng PyTorch CUDA 12.8; không dùng lại `pytorch-cuda=12.1` và không cài Linux NVIDIA driver bên trong WSL.

| File | Environment | Mục đích | Trạng thái ban đầu |
|---|---|---|---|
| `depth.yml` | `adas-depth` | Shared code, TTC/evaluator, Depth Anything V2 Metric | Có thể setup ngay |
| `metric3d.yml` | `adas-metric3d` | Metric3D isolated dependencies | `COMPATIBILITY PENDING` đến khi real-image smoke pass |
| `unidepth.yml` | `adas-unidepth` | UniDepth isolated dependencies | `COMPATIBILITY PENDING` đến khi real-image smoke pass |
| `carla-windows.yml` | `adas-carla` | CARLA client/recorder phía Windows | Setup sau Depth/TTC |

Không gộp ba depth models vào một environment. Không chạy nguyên `requirements.txt` của official repositories nếu lệnh đó thay `torch`, `torchvision`, CUDA runtime hoặc kéo một `xformers/mmcv` không tương thích.

```bash
conda env create -f envs/depth.yml
conda env create -f envs/metric3d.yml
conda env create -f envs/unidepth.yml
```

Sau khi activate từng environment:

```bash
python -m pip install -e .
python -m ipykernel install --user --name <env-name> --display-name "Python (<env-name>)"
```

Các environment files không tải dataset, official repository hoặc checkpoint. Full setup, GPU checks, data merge và troubleshooting nằm trong `../SETUP_ENVIRONMENT.md`.
