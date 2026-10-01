# GOAL — Lane (Quân): simulator demo-ready + báo cáo Task 2

- goal_id: `lane_quan_sim_demo_20261002`
- owner scope: phần Lane của Quân; không đụng phần Triết/Khang ngoài đọc.
- artifact root mới: `E:\FA26AI71_Quan\artifacts\lane\intrusion_next\ca_*_20261002*` (mỗi lần thử = `run_id` mới + SHA-256 riêng).
- Know: `C:\Users\Admin\Desktop\Know\` (note mới đánh số tiếp sau 106).

## Kết quả cuối (chỉ một trong hai)

| Status | Điều kiện |
|---|---|
| `lane_software_complete_simulator_demo_ready` | CARLA capture/nhãn thật + Town04 freeze + Town05 unseen eval + **mọi gate** + tests + decision packet + báo cáo `.docx`/PDF đều đạt |
| `NO-GO` | Bất kỳ gate nào fail/blocked → ghi blocker cụ thể, tách phần đã xong / còn mở. Warning **OFF** |

Không bao giờ gọi là hệ thống cảnh báo an toàn cho xe thật.

## Invariants (vi phạm = dừng)

1. Không sửa/ghi đè baseline, checkpoint, prediction, report đã freeze. Không train lại 6 baseline Lane.
2. Town05 & CULane test: **không** dùng để chọn mount/threshold/profile/sửa thuật toán. Town05 chạy **đúng 1 lần** sau freeze.
3. Camera góc ba, semantic/depth/pose: chỉ để tạo/audit nhãn. Predictor chỉ nhận camera trong xe + state causal. Có test chống oracle leakage.
4. Thiếu evidence / sai timestamp/profile/hash / vạch không quan sát được → `unknown` + `reason_codes`, không cảnh báo.
5. OFF: numeric cm, audio, haptic, legal warning, video upload, xe thật.
6. WSL/Docker: chỉ dừng khi đã xác minh idle, ghi state trước, khôi phục sau. **Reboot → hỏi riêng.** Không xóa data/env, không Git phá hủy.
7. 1 GPU-run tại 1 thời điểm. Train thêm proposed method → báo budget trước, không chạy mặc định.
8. Không hạ ngưỡng gate. Preflight/fixture pass ≠ capture/crossing pass.

## Phases, gate, exit evidence

| Phase | Việc | Gate / exit evidence | Skills |
|---|---|---|---|
| A Audit | Verify SHA-256 nguồn §2; inventory JSON (source rev, env, frozen artifacts+hash, protocol, tests, blockers, gaps); đối chiếu doc vs raw output; đọc CLI thật của `runner_v2.py`, `audit_capture_v2.py`, `check_carla_readiness_v2.ps1` | `ca_audit_*/inventory_v1.json` + list doc sai trạng thái đã sửa | `understand-first`, `consult-project-brain`, Explore (haiku) |
| B CARLA safe start | Đo RAM vật lý/commit/VRAM/disk/WSL/Docker; dừng workload idle (ghi state); watchdog; RPC + map thực tế + sensor sync | RPC up, `get_map()==Town04`, sync OK; budget ≤10 GB, ≤2 h. RAM sát cạn/RPC fail → dừng sạch, `NO-GO`, **không lặp cùng điều kiện** | `superpowers:systematic-debugging`, `superpowers:verification-before-completion` |
| C Nhãn near-wheel Town04 | Visual gate 10 pose × 3 mount; chọn mount theo thấy tâm tiếp xúc bánh + tâm vạch; capture video liên tục (stay/approach/cross/return, 2 bên, thẳng/cua/dốc); label `crossed|not_crossed|unknown` + visibility/first-hit/return/provenance; oracle audit **sau khi khóa nhãn** | **coverage ≥90%** + kiểm tra thủ công có provenance cho ca chọn trước; contact sheet + failure gallery. Fail → không fit predictor | `data:validate-data`, `dataviz` |
| D Predictor Town04 | Baseline = frozen UFLD ONNX + profile cũ; đúng 1 biến thể temporal causal định trước; fit chỉ Town04; khóa profile bất biến + hash | profile JSON + SHA-256; test inference input không chứa oracle | `superpowers:test-driven-development` |
| E Town05 unseen | Town05_Opt road 45 + road 30, 1 lần; tái tính metric từ raw | **coverage ≥90%, crossing F1 ≥0.90, stay FP ≤5%**; breakdown bên/thẳng/cua/dốc/solid/dashed/white/yellow; công khai cua phải. Chỉ khi C+E pass → bật visual `simulator diagnostic` trong CARLA | `data:statistical-analysis`, `dataviz` |
| F Tests + bàn giao | Tests: frame/timestamp/hash, wheel position theo frame, dashed khuất, 1 phía không thấy, cua phải, profile mismatch, resume no-overwrite, fail-closed, oracle leakage; focused → suite; decision packet + manifest + Know note | log có command + exit code; `decision_v1.json` + SHA-256 | `superpowers:verification-before-completion`, `code-review`, `constitutional-review` |
| R Báo cáo Task 2 | Đọc hết `TASK2_CHECKLIST.md`; `.docx` hình nhúng + PDF; data source/license/split/stats, cleaning/annotation/integrity, imbalance, Canny-Hough & UFLD-R18 paper vs nhóm, gap, V1/gallery/V2+/ablation chỉ khi có run thật, accuracy/runtime/size/integration/limits; mỗi hình có caption+nguồn+run_id+hash; thiếu evidence → `pending`/`not measured` | `.docx` + `.pdf` + SHA-256; render PDF kiểm bố cục | `anthropic-skills:docx`, `anthropic-skills:pdf`, `research` (verify citation), `humanizer`, `dataviz` |

Thứ tự phụ thuộc: A → B → C → D → E → F. R chạy song song được sau A (không phụ thuộc CARLA, mục CARLA ghi theo kết quả thật).

## Progress log

- 2026-10-02 A: done — `ca_phase_a_audit_20261002/inventory_v1.json` (sha256 `b751dc54…b0b2d`), 0 baseline hash mismatch. New blockers B3 (no continuous capture runner) + B4 (Town05 road45/30 previously evaluated in aa1/aa4 → needs user decision). Know 107.
- 2026-10-02 R: `.docx`/PDF v2 in `E:\FA26AI71_Quan\artifacts\lane\task2_report\cb_task2_report_20261002\`; V1/V2/ablation pending (no run).
- 2026-10-02 B: `cc_carla_startup_20261002` → NO-GO (physical RAM 0.009 GiB at ~26 s after WSL/Docker idle-stop; RPC never up; Docker restored). C/D/E blocked; F partial (`tests/lane` 533 passed). Goal packet `cd_goal_decision_20261002/decision_v1.json` → **NO-GO**. Know 108.
- 2026-10-02 Object RV2: package `object_rv2/` (copy of `D:\Object RV2`), dataset zip `E:\Đồ án\data\packages\bdd100k_det_yolo_v1.zip`, parallel benchmark 3 reps on RTX 5060 Ti. Know 109. Status summary: `docs/reports/2026-10-02-lane-rv2-object-rv2-status.md`.

## Báo cáo cuối cho user

GO/NO-GO; run IDs; gate + raw numbers; path tuyệt đối (decision packet, artifacts, `.docx`, PDF, test logs, Know); SHA-256; việc còn chờ A73 / người duyệt nhãn / tích hợp Object–Depth.
