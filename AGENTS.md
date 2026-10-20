# AGENTS.md — nhánh gốc D4 (`object/d4-20261020-base`)

Nhánh này là base. `Phân chia/Integration_Triet_Khang/docker/d4-train/THIS_D4_MACHINE.json` có `machine: null`. Không train job nào trên nhánh này.
Mỗi máy checkout đúng nhánh của máy đó:

- `object/d4-20261020-m1-quan-foldA` — `m1_quan`
- `object/d4-20261020-m2-friend-foldB` — `m2_friend`

Read `Phân chia/Integration_Triet_Khang/docker/d4-train/AGENTS_D4.md` and follow it step by step.

## Luật cấm
- Không đổi hyperparameter. Ngoại lệ duy nhất: `batch` khi CUDA OOM, và lần giảm đó được ghi tự động (`batch_override`). Không tự sửa recipe trong `jobs.json`.
- Không commit và không push data, weight (`*.pt`), hoặc log có ảnh.
- Không sửa `Phân chia/Integration_Triet_Khang/protocol/*.json` hay `Phân chia/Integration_Triet_Khang/contracts/*`.
- Chỉ push đúng nhánh của máy mình. Không force-push.
- Hỏi người trước khi cài phần mềm hệ thống (driver NVIDIA, Docker, WSL).
- Không mở và không upload ảnh trong thư mục data đi nơi nào khác ngoài thư mục kết quả Drive đã chỉ.
