# AGENTS.md — D4 máy `m1_quan` · nhánh `object/d4-20261020-m1-quan-foldA`

Máy: `m1_quan`. Nhánh: `object/d4-20261020-m1-quan-foldA`.
Jobs: `d4_foldA_s17_maskon`, `d4_foldA_s17_maskoff`, `d4_foldA_s29_maskon`, `d4_foldA_s29_maskoff`, `d4_foldA_s43_maskon`, `d4_foldA_s43_maskoff`, `d41_foldA_s17_maskon`, `d41_foldA_s29_maskon`, `d41_foldA_s43_maskon`, `smoke_m1_quan`.

Read `Phân chia/Integration_Triet_Khang/docker/d4-train/AGENTS_D4.md` and follow it step by step.

## Luật cấm
- Không đổi hyperparameter. Ngoại lệ duy nhất: `batch` khi CUDA OOM, và lần giảm đó được ghi tự động (`batch_override`). Không tự sửa recipe trong `jobs.json`.
- Không commit và không push data, weight (`*.pt`), hoặc log có ảnh.
- Không sửa `Phân chia/Integration_Triet_Khang/protocol/*.json` hay `Phân chia/Integration_Triet_Khang/contracts/*`.
- Chỉ push đúng nhánh của máy mình. Không force-push.
- Hỏi người trước khi cài phần mềm hệ thống (driver NVIDIA, Docker, WSL).
- Không mở và không upload ảnh trong thư mục data đi nơi nào khác ngoài thư mục kết quả Drive đã chỉ.
