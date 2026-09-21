# Thiết kế bundle phân công ba ADAS track

## Quyết định

- Triết nhận Detection/Tracking vì ba detector dùng chung một ecosystem, ít integration hơn; training chạy trên PC RTX 5060 Ti dùng chung.
- Quân nhận Lane vì track này cần tích hợp bốn official repositories và CULane evaluator.
- Khang nhận Depth/TTC/CARLA vì track này cần metric-depth, temporal estimation và simulator protocol.

## Cấu trúc

Mỗi bundle dưới `Phân chia/` là bản copy self-contained gồm:

- `src/adas_baselines/`: shared contract/core và source của đúng track.
- `configs/`: config của đúng track.
- `notebooks/`: contract tutorial và tutorial của track.
- `envs/`: Conda environment tương ứng.
- `tests/`: shared tests và tests của track.
- `scripts/verify.ps1`, `scripts/verify.sh`: verification độc lập.
- `README.md`: nhiệm vụ, kiến trúc, papers, metrics, protocol, deliverables và Definition of Done.

Dataset, checkpoints, official repositories và artifacts không được copy. Mỗi thành viên chuẩn bị chúng bên ngoài Git theo hướng dẫn trong README.

## Integration boundary

Ba bundle dùng cùng contract v1. Mỗi frame xuất `FrameRecord`; mỗi run xuất JSONL, summary JSON, CSV và run manifest có hashes. Khi merge, `IntegratedPipeline` ghép lane, detections/tracks, depth và risk theo `frame_id`/timestamp.

## Guardrails

- Không tự download dataset/checkpoint.
- Không tự điền official commit hoặc CLI chưa kiểm chứng.
- Không báo runtime từ máy training; final runtime đo trên RTX 4060 laptop.
- Không tune trên final test split/scenario.
- Bundle builder chỉ ghi trong `Phân chia/` và không xóa file đã tồn tại.

