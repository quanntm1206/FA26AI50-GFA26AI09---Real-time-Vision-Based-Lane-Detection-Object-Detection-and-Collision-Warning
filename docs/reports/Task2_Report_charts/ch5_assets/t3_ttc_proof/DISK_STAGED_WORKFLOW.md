# Disk-staged workflow (máy thiếu dung lượng)

Khi **không đủ ổ** để giữ mọi dataset cùng lúc: làm **tuần tự theo stage** — tải data stage hien tai -> chạy → **xóa data stage do** -> tải stage sau.

Không sửa protocol/contracts. Không push trừ khi human yêu cầu.

## Nguyên tắc

1. Mỗi stage: inputs tối thiểu, lệnh chạy, artifact ghi vào git (nho), lenh xóa data.
2. Artifact quyết định trong `docs/.../t3_ttc_proof/results/` **giữ trong git** — xoa raw data không mất claim.
3. Trước khi xoa: verify/phase xong + copy kết quả vao `results/` nếu chưa co.
4. Không bao giờ xoa `docs/` hay worktree code để lấy chỗ.

## Stage map (AFK / multi-exp trên 4060)

| Stage | Branch / việc | Data can (ước lượng) | Sau khi xong duoc xoa |
|---|---|---|---|
| **A — TTC core** | `exp/ttc-proof` | crash_v2: analysis + pass1_* + fa_test_v2 + runtime ~520 MB | cả pack crash_v2_* |
| **A2 — TTC C1** | cùng branch, phase c1 | optional/capture_fcw_v2 + runtime_fcw_v2_51 ~30 MB | optional/ |
| **B — Tracker P2** | `exp/tracking-p2` | KITTI Tracking training/ (lớn) | KITTI local sau decision JSON |
| **C — Object / latency** | nhánh máy | bdd100k_det_yolo_v2.zip (+seg) | extract cũ; **giữ** result_*.json / best.pt |
| **D — Lily** | `exp/lily-research` | gần như không | — |

Thứ tự khi thiếu ổ: **A -> (A2) -> xóa crash_v2 -> B -> xóa KITTI -> C**.

## Stage A (TTC crash_v2)

### A.1 Tải
Robocopy từ Drive ADAS `crash_v2_*` (kèm MANIFEST.md, RESULT.txt) vào `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016`.

Nếu vẫn thiếu chỗ: xóa sớm `invalid/` và `pass2/` (~45 MB, không bắt buộc matched-FA). Có thể tách sub-stage repro+calib rồi mới test+sens.

### A.2 Chạy
[HOW_TO_RUN.md](HOW_TO_RUN.md): verify -> repro-gate -> calib -> test -> sensitivity (+ c1 neu A2).

### A.3 Chốt artifact trước khi xóa
- decision_pack_v1.json, test_once_real_v1.json, fa_a4_test_v2_real.json
- repro_gate_real_layout.json, a4_replay_highway_test.json, crash_pack_verify.json
- Checklist [ARTIFACT_INDEX.md](ARTIFACT_INDEX.md)

### A.4 Xóa
```powershell
Remove-Item -LiteralPath 'D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016' -Recurse -Force
# hoặc:
.\stage_data.ps1 -Action cleanup -Stage A -Confirm
```

## Stage B / C
- B: worktree `exp/tracking-p2` + KITTI; giữ decision JSON roi xóa KITTI.
- C: AGENTS.md + `run_machine.ps1 -SetupOnly`; ưu tiên 1 det zip.

## Script
`Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/scripts/stage_data.ps1`  
Actions: `list`, `disk`, `plan`, `cleanup`, `verify-A`.

## Agent khác
Claim số không phụ thuộc `D:\` nếu `results/*` da commit. Re-run chỉ cần tải lại stage A/A2. Entry: [BRANCH_README.md](BRANCH_README.md).

Updated: 2026-10-18T08:11:40.525395+00:00
