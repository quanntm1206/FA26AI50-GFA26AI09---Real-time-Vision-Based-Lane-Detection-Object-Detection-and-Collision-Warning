# AGENTS.md — nhánh gốc phần Object (object/machines-light-medium-heavy-20261003)

Nhánh này chứa code + gate dùng chung, **không** train model nào (`Phân chia/Integration_Triet_Khang/machine/THIS_MACHINE.json` có `machine: null`).
Mỗi máy phải checkout **đúng nhánh của máy đó**:

| Nhánh | Máy | Train |
|---|---|---|
| `object/machine-1-light-yolov10s` | YẾU (weakest GPU, >= 8 GB VRAM) | yolov10s |
| `object/machine-2-medium-yolo11s` | VỪA (mid GPU, >= 8 GB VRAM) | yolo11s, yolo11s-seg |
| `object/machine-3-heavy-yolov8s` | MẠNH (strongest GPU) | yolov8s, yolov8s-seg |

Việc của agent trên nhánh này: chỉ sửa code/tài liệu dùng chung nếu người dùng yêu cầu, chạy `python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests"`, không chạy train.
Đọc trước: `Phân chia/Integration_Triet_Khang/README.md`, `Phân chia/Integration_Triet_Khang/REQUIREMENTS.md`.

## Luật bắt buộc (không được vi phạm)
- Không sửa `src/adas_baselines/contracts.py`, `pipeline.py`, class order, evaluator, `Phân chia/Integration_Triet_Khang/protocol/*.json`, `Phân chia/Integration_Triet_Khang/contracts/*`. Cần đổi thì báo Quân.
- Không đổi hyperparameter. Chỉ được override `batch` khi OOM (runner tự ghi lại) và `workers`.
- Không dùng BDD100K test hoặc sealed integration test. Không ghi đè `result_*.json` đã xong. Không xoá run cũ.
- Chạy lại đúng lệnh cũ nếu bị ngắt: runner tự resume từ `last.pt`.
- Không bao giờ báo "xong" khi gate chưa chạy. Phải dán dòng `OVERALL ...` của gate report vào báo cáo.
- Dataset zip (vài GB) **không có trong git**: phải copy `*.zip` **kèm** `*.zip.sha256.json` vào máy.
- Không commit dataset, `.venv`, `best.pt`, thư mục `adas_object_work` vào git.
