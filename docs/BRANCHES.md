# Bản đồ nhánh GitHub FA26AI71

Repo: `quanntm1206/FA26AI71-vision-adas`. So với: `origin/release/fa26ai71-20261104`. Sinh bằng `scripts/tidy/build_branch_map.py`.

Agent: đọc file này trước khi tìm nhánh hoặc file cũ. Không commit trực tiếp vào tag `archive/*`.

## Quy tắc tên nhánh

`<mảng>/<loại>-<chủ đề>`

- Mảng: `object`, `lane`, `pipeline`, `app`, `tooling`.
- Loại: `dev` (nhánh nền), `train` (nhánh của máy train), `exp` (thí nghiệm), `feat` (tính năng), `release` (bản tổng hợp).
- Chủ đề: chữ thường, nối bằng `-`, không ghi ngày nếu không cần phân biệt.

## Tra cứu

```bash
git fetch origin --tags
git push origin archive/<tên cũ>:refs/heads/<tên cũ>       # khôi phục nhánh đã xoá
git show archive/<tên cũ>:<đường dẫn file>                  # đọc một file từ tag
git log --all --full-history -- <đường dẫn file>             # tìm file đã chuyển hoặc đã xoá
```

## Bảng nhánh

| Tên cũ | Hiện tại | Tag lưu trữ | sha | Ngày | Commit cuối |
|---|---|---|---|---|---|
| `cursor/d4-native-runner` | `đã xoá, còn tag` | `archive/cursor/d4-native-runner` | `e65fd997` | 2026-10-20 | D4: native WSL runner for m1_quan fold-A jobs (run_native.sh) + tests; .dockerignore forced LF |
| `cursor/d4-vn-finetune` | `đã xoá, còn tag` | `archive/cursor/d4-vn-finetune` | `ea575c63` | 2026-10-20 | D4 AGENTS_D4: build failure rows seen on Quan's PC (TLS timeout, corrupted CUDA wheel hash, Docker disk space) |
| `cursor/drop-degenerate-boxes` | `đã xoá, còn tag` | `archive/cursor/drop-degenerate-boxes` | `f152eb5e` | 2026-10-13 | fix(runtime): drop degenerate/inverted tracker boxes (<1 px after clipping) instead of failing the whole run at the track_frames contract check |
| `cursor/fcw-capture` | `đã xoá, còn tag` | `archive/cursor/fcw-capture` | `868a5141` | 2026-10-19 | docs(crash): post-cv21d mix results — FA holdout, PED SET_OK, lead timing limit |
| `cursor/fcw-corridor-lead` | `đã xoá, còn tag` | `archive/cursor/fcw-corridor-lead` | `59a2ae41` | 2026-10-17 | feat(runtime): --fcw-lead-source lane+corridor-strict (bin ego & overlap>=0.5 & /offset/<=1 m), default unchanged |
| `cursor/fcw-runtime` | `đã xoá, còn tag` | `archive/cursor/fcw-runtime` | `b05b34da` | 2026-10-16 | feat(runtime): opt-in --fcw-scale (E4 Kalman ln(h), TTC<3.5 s x2 frames) -> parallel/fcw_frames.jsonl; default off |
| `cursor/lane-runtime` | `đã xoá, còn tag` | `archive/cursor/lane-runtime` | `ef7cd6db` | 2026-10-09 | feat(a73): eval review split works for never-started pages (no --review) |
| `cursor/safe-gap` | `đã xoá, còn tag` | `archive/cursor/safe-gap` | `a5a135e7` | 2026-10-14 | carla capture: --resume after a client crash, reuse loaded map with 180 s load timeout |
| `cursor/self-calib` | `đã xoá, còn tag` | `archive/cursor/self-calib` | `fb36fae1` | 2026-10-14 | fix(calib): vanishing-point pitch/yaw (pitch-agnostic), runtime.partial lookup, IMU roll axis; real-data diagnose script. G3 run: V1 1/8 holdout -> NO-GO close |
| `exp/lily-research` | `đã xoá, còn tag` | `archive/exp/lily-research` | `a7e250dc` | 2026-10-18 | docs(lily): identity checklist block quantitative baseline |
| `exp/mono-ranging-papers` | `đã xoá, còn tag` | `archive/exp/mono-ranging-papers` | `791dc9da` | 2026-10-17 | docs(report): 4.10 re-scored under amendment 2 (avoided requires braking; relative impact speed): rear-end <=50 km/h 18/22 (valid-warning 16/22), highway 23/34, pedestrians 0/14 test / 0/16 dev; per-rule numbers in summaries; labeller, tie-break and oracle disclosed |
| `exp/tracking-p2` | `đã xoá, còn tag` | `archive/exp/tracking-p2` | `857266b5` | 2026-10-18 | docs(tracking-p2): P2_STATUS KEEP v2 + DeepOcSort DQO fail |
| `exp/ttc-proof` | `đã xoá, còn tag` | `archive/exp/ttc-proof` | `13f40605` | 2026-10-19 | Seal held-out A22 eval and freeze section 4.11 with next-RQ charter. |
| `exp/ttc-proof-afk-bundle` | `đã xoá, còn tag` | `archive/exp/ttc-proof-afk-bundle` | `b544cfad` | 2026-10-18 | chore(afk): bundle RTX4060 AFK results — real TTC A0-A5, P2 selection, Lily r2 |
| `feature/adas-proto-android` | `đã xoá, còn tag` | `archive/feature/adas-proto-android` | `101a6022` | 2026-10-16 | proto bench: lane_precision extra (fp32/int8 CLRNet) for on-device int8 latency; unit tests |
| `feature/adas-prototype-v1` | `đã xoá, còn tag` | `archive/feature/adas-prototype-v1` | `f4332e73` | 2026-10-15 | live_server: lane-event ego indices from the current frame's lanes |
| `khang/pipeline-handoff-20261007` | `pipeline/feat-khang-handoff` | `archive/khang/pipeline-handoff-20261007` | `d8754c16` | 2026-10-11 | Merge branch 'object/machines-light-medium-heavy-20261003' into khang/pipeline-handoff-20261007 |
| `khang/prototype-pipeline-v1` | `pipeline/feat-khang-prototype-v1` | `archive/khang/prototype-pipeline-v1` | `d2a04378` | 2026-10-11 | docs(khang): prototype pipeline v1 handoff + full pipeline report; khang/ fusion hook adapter |
| `lane/rv3-h4v2` | `đã xoá, còn tag` | `archive/lane/rv3-h4v2` | `6f82fa6c` | 2026-10-14 | fix(lane): H4 v2 probe - carla Transform composition, --min-yaw-deg; lightweight async probe + snapshot; Town06 curves have no road mesh (11/11) |
| `lane/task2-repro-20261025` | `lane/exp-task2-repro` | `archive/lane/task2-repro-20261025` | `5d9c0ad8` | 2026-10-28 | docs(lane): reference list for the Task 2 lane report (22 entries, sources verified 2026-10-28) |
| `lane/validation-v1` | `đã xoá, còn tag` | `archive/lane/validation-v1` | `964df352` | 2026-10-14 | ufld_decode_select: own copy of the validation v1 lane matcher (package clash), path fallback |
| `main` | `main` | `archive/main` | `fcd3b5df` | 2026-09-21 | chore: initialize ADAS research workspace |
| `object/d4-20261020-base` | `object/dev-d4-base` | `archive/object/d4-20261020-base` | `80436919` | 2026-10-31 | W2: pre-register R5 (5-class fine-tune) in the R2 slot |
| `object/d4-20261020-m1-quan-foldA` | `đã xoá, còn tag` | `archive/object/d4-20261020-m1-quan-foldA` | `37b7f285` | 2026-10-22 | Merge branch 'object/d4-20261020-base' into object/d4-20261020-m1-quan-foldA |
| `object/d4-20261020-m2-friend-foldB` | `đã xoá, còn tag` | `archive/object/d4-20261020-m2-friend-foldB` | `81ccfde2` | 2026-10-22 | Merge branch 'object/d4-20261020-base' into object/d4-20261020-m2-friend-foldB |
| `object/d420261022-m2-friend-foldB` | `đã xoá, còn tag` | `archive/object/d420261022-m2-friend-foldB` | `8783fbe0` | 2026-10-22 | D4 fold B results (m2_friend, 2026-10-22): result.json, results.csv, smoke, gzipped logs |
| `object/e1-truck-prior-20261022` | `đã xoá, còn tag` | `archive/object/e1-truck-prior-20261022` | `6667ae82` | 2026-10-22 | Add the E1 truck-prior study so merged vs split size priors can be scored offline. |
| `object/e5-phone-students` | `object/exp-e5-phone-students` | `archive/object/e5-phone-students` | `174645fe` | 2026-10-30 | object: E5 phone students pipeline (nano detectors + CLRNet 640x256): preflight/lock/smoke/train/val/ONNX/TFLite fp16/overlap/package + lane anchor/train/val/export |
| `object/machine-1-light-yolov10s` | `object/train-m1-yolov10s` | `archive/object/machine-1-light-yolov10s` | `e0d16f08` | 2026-10-17 | Merge branch 'object/machines-light-medium-heavy-20261003' into object/machine-1-light-yolov10s |
| `object/machine-2-medium-yolo11s` | `object/train-m2-yolo11s` | `archive/object/machine-2-medium-yolo11s` | `c1fc9620` | 2026-10-17 | Merge branch 'object/machines-light-medium-heavy-20261003' into object/machine-2-medium-yolo11s |
| `object/machine-3-heavy-yolov8s` | `object/train-m3-yolov8s` | `archive/object/machine-3-heavy-yolov8s` | `7d0be9cc` | 2026-10-17 | Merge branch 'object/machines-light-medium-heavy-20261003' into object/machine-3-heavy-yolov8s |
| `object/machines-light-medium-heavy-20261003` | `object/dev-machines-root` | `archive/object/machines-light-medium-heavy-20261003` | `5e5601fc` | 2026-10-20 | fix(a73-eval): score merges clusters judged as the same object (same true class, IoU>=0.5; --dedup-iou) so a model's double detection from class-wise NMS earns one TP, not two |
| `quan/metric3d-baseline` | `đã xoá, còn tag` | `archive/quan/metric3d-baseline` | `bcf79489` | 2026-10-12 | feat(geodepth): Depth baseline 2 - Metric3D v2 ViT-S scored like the DAv2 box-median baseline |
| `quan/rv2-lane-object-20261002` | `quan/rv2-lane-object-20261002` | `archive/quan/rv2-lane-object-20261002` | `2d40bb6d` | 2026-10-02 | feat(lane): pre-registered predictor v2 (tracked far-field) -> fresh Town05 road9/20 one-shot NO-GO; decision co_goal_decision_20261002 |

## File đã chuyển bằng git mv

- `docs/reports/2026-10-02-lane-rv2-object-rv2-status.md` → `docs/reports/status/2026-10-02-lane-rv2-object-rv2-status.md`
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Lane/.gitattributes` → `docs/reports/task2/Task2_Lane/.gitattributes`
- `docs/reports/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md` → `docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md`
- `docs/reports/Task2_Lane/README.md` → `docs/reports/task2/Task2_Lane/README.md`
- `docs/reports/Task2_Lane/REFERENCES_LANE.md` → `docs/reports/task2/Task2_Lane/REFERENCES_LANE.md`
- `docs/reports/Task2_Lane/analysis/bdd_near_dup.json` → `docs/reports/task2/Task2_Lane/analysis/bdd_near_dup.json`
- `docs/reports/Task2_Lane/analysis/bdd_near_dup.py` → `docs/reports/task2/Task2_Lane/analysis/bdd_near_dup.py`
- `docs/reports/Task2_Lane/analysis/carla_event_f1.json` → `docs/reports/task2/Task2_Lane/analysis/carla_event_f1.json`
- `docs/reports/Task2_Lane/analysis/carla_event_f1.py` → `docs/reports/task2/Task2_Lane/analysis/carla_event_f1.py`
- `docs/reports/Task2_Lane/analysis/carla_map_ci.json` → `docs/reports/task2/Task2_Lane/analysis/carla_map_ci.json`
- `docs/reports/Task2_Lane/analysis/carla_map_ci.py` → `docs/reports/task2/Task2_Lane/analysis/carla_map_ci.py`
- `docs/reports/Task2_Lane/analysis/culane_near_dup.json` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup.json`
- `docs/reports/Task2_Lane/analysis/culane_near_dup.py` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup.py`
- `docs/reports/Task2_Lane/analysis/culane_near_dup_verify.json` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup_verify.json`
- `docs/reports/Task2_Lane/analysis/culane_near_dup_verify.py` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup_verify.py`
- `docs/reports/Task2_Lane/analysis/fill_lane_seeds.py` → `docs/reports/task2/Task2_Lane/analysis/fill_lane_seeds.py`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.json` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.json`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.png` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.png`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.py` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.py`
- `docs/reports/Task2_Lane/analysis/lane_failure_groups.json` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_groups.json`
- `docs/reports/Task2_Lane/analysis/lane_failure_groups.png` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_groups.png`
- `docs/reports/Task2_Lane/analysis/lane_failure_groups.py` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_groups.py`
- `docs/reports/Task2_Lane/analysis/lane_imbalance_before_after.json` → `docs/reports/task2/Task2_Lane/analysis/lane_imbalance_before_after.json`
- `docs/reports/Task2_Lane/analysis/lane_imbalance_before_after.png` → `docs/reports/task2/Task2_Lane/analysis/lane_imbalance_before_after.png`
- `docs/reports/Task2_Lane/analysis/lane_imbalance_before_after.py` → `docs/reports/task2/Task2_Lane/analysis/lane_imbalance_before_after.py`
- `docs/reports/Task2_Lane/analysis/lane_loss_curves.json` → `docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.json`
- `docs/reports/Task2_Lane/analysis/lane_loss_curves.png` → `docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.png`
- `docs/reports/Task2_Lane/analysis/lane_loss_curves.py` → `docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.py`
- `docs/reports/Task2_Lane/analysis/lane_seed_results.json` → `docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json`
- `docs/reports/Task2_Lane/analysis/md_to_docx.py` → `docs/reports/task2/Task2_Lane/analysis/md_to_docx.py`
- `docs/reports/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Lane/h3v2_scoring/decision_h3v2_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/decision_h3v2_v1.json`
- `docs/reports/Task2_Lane/h3v2_scoring/h3v2_protocol_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/h3v2_protocol_v1.json`
- `docs/reports/Task2_Lane/h3v2_scoring/stage1_geometry.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/stage1_geometry.py`
- `docs/reports/Task2_Lane/h3v2_scoring/stage2_score.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/stage2_score.py`
- `docs/reports/Task2_Lane/posthoc_c14_a73/c14_h3v2_posthoc_v1.json` → `docs/reports/task2/Task2_Lane/posthoc_c14_a73/c14_h3v2_posthoc_v1.json`
- `docs/reports/Task2_Lane/posthoc_c14_a73/run.log` → `docs/reports/task2/Task2_Lane/posthoc_c14_a73/run.log`
- `docs/reports/Task2_Lane/posthoc_c14_a73/score_c14_h3v2.py` → `docs/reports/task2/Task2_Lane/posthoc_c14_a73/score_c14_h3v2.py`
- `docs/reports/Task2_Lane/posthoc_c16u_a73/c16u_h3v2_posthoc_v1.json` → `docs/reports/task2/Task2_Lane/posthoc_c16u_a73/c16u_h3v2_posthoc_v1.json`
- `docs/reports/Task2_Lane/posthoc_c16u_a73/run.log` → `docs/reports/task2/Task2_Lane/posthoc_c16u_a73/run.log`
- `docs/reports/Task2_Lane/posthoc_c16u_a73/score_c16u_h3v2.py` → `docs/reports/task2/Task2_Lane/posthoc_c16u_a73/score_c16u_h3v2.py`
- `docs/reports/Task2_Lane/provenance/collect_lane_provenance.py` → `docs/reports/task2/Task2_Lane/provenance/collect_lane_provenance.py`
- `docs/reports/Task2_Lane/provenance/configs/clrnet_confirm_seed17/config.py` → `docs/reports/task2/Task2_Lane/provenance/configs/clrnet_confirm_seed17/config.py`
- `docs/reports/Task2_Lane/provenance/configs/clrnet_confirm_seed29/config.py` → `docs/reports/task2/Task2_Lane/provenance/configs/clrnet_confirm_seed29/config.py`
- `docs/reports/Task2_Lane/provenance/configs/clrnet_confirm_seed43/config.py` → `docs/reports/task2/Task2_Lane/provenance/configs/clrnet_confirm_seed43/config.py`
- `docs/reports/Task2_Lane/provenance/configs/laneatt_confirm_seed29/laneatt_culane_resnet18.yml` → `docs/reports/task2/Task2_Lane/provenance/configs/laneatt_confirm_seed29/laneatt_culane_resnet18.yml`
- `docs/reports/Task2_Lane/provenance/configs/laneatt_confirm_seed43/laneatt_culane_resnet18.yml` → `docs/reports/task2/Task2_Lane/provenance/configs/laneatt_confirm_seed43/laneatt_culane_resnet18.yml`
- `docs/reports/Task2_Lane/provenance/configs/laneatt_screen_seed17/config.yaml` → `docs/reports/task2/Task2_Lane/provenance/configs/laneatt_screen_seed17/config.yaml`
- `docs/reports/Task2_Lane/provenance/configs/ufld_confirm_seed29/culane.py` → `docs/reports/task2/Task2_Lane/provenance/configs/ufld_confirm_seed29/culane.py`
- `docs/reports/Task2_Lane/provenance/configs/ufld_confirm_seed43/culane.py` → `docs/reports/task2/Task2_Lane/provenance/configs/ufld_confirm_seed43/culane.py`
- `docs/reports/Task2_Lane/provenance/configs/ufld_screen_seed17/culane.py` → `docs/reports/task2/Task2_Lane/provenance/configs/ufld_screen_seed17/culane.py`
- `docs/reports/Task2_Lane/provenance/lane_run_provenance.json` → `docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.json`
- `docs/reports/Task2_Lane/provenance/lane_run_provenance.md` → `docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.md`
- `docs/reports/Task2_Lane/train_scripts/lane_pipeline.sh` → `docs/reports/task2/Task2_Lane/train_scripts/lane_pipeline.sh`
- `docs/reports/Task2_Lane/train_scripts/lane_test_seeds.sh` → `docs/reports/task2/Task2_Lane/train_scripts/lane_test_seeds.sh`
- `docs/reports/Task2_Lane/train_scripts/ufld_prune.py` → `docs/reports/task2/Task2_Lane/train_scripts/ufld_prune.py`
- `docs/reports/Task2_Lane/train_scripts/ufld_seed.sh` → `docs/reports/task2/Task2_Lane/train_scripts/ufld_seed.sh`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d4_pc_violation_solid_left.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_violation_solid_left.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d4_phone_crossing_left.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_phone_crossing_left.png`
- `docs/reports/Task2_Report_charts/ch5_assets/int01_4060_gpu_diag.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int01_4060_gpu_diag.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int01_4060_gpu_diag_smi.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int01_4060_gpu_diag_smi.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/int01_a73_30fps_4060.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int01_a73_30fps_4060.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int01_a73_30fps_pc.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int01_a73_30fps_pc.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/analyse_b5.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/analyse_b5.py`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/b5_a73_latency_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/b5_a73_latency_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/b5_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/b5_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_interleaved_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_interleaved_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_v3.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/cpu_latency_v3.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/decision_int8_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/decision_int8_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/diag_out.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/diag_out.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_3.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_clrnet_protocol_v1_amendment_3.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_selection_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_selection_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/int8_selection_v3.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/int8_selection_v3.json`
- `docs/reports/Task2_Report_charts/ch5_assets/int8_clrnet/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/int8_clrnet/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/kappa_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/kappa_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/labels/h3v2_claude_prelabels.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/labels/h3v2_claude_prelabels.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/labels/h3v2_labels_final.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/labels/h3v2_labels_final.json`
- `docs/reports/Task2_Report_charts/ch5_assets/labels/le_silver_labels.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/labels/le_silver_labels.json`
- `docs/reports/Task2_Report_charts/ch5_assets/labels/le_user_spotcheck.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/labels/le_user_spotcheck.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/g5_parity_before_after.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/g5_parity_before_after.png`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/gates_g1_g4.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/gates_g1_g4.png`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/lane_events_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/lane_events_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/make_charts.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/make_charts.py`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/metrics_test_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/metrics_test_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/parity_20261004_094055.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/parity_20261004_094055.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/parity_20261004_132657.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/parity_20261004_132657.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/parity_v2_20261004_094055.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/parity_v2_20261004_094055.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/parity_v2_20261004_132657.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/parity_v2_20261004_132657.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/per_session_counts.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/per_session_counts.png`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/silver_relabel_log.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/silver_relabel_log.json`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/summary.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/summary.md`
- `docs/reports/Task2_Report_charts/ch5_assets/lane_events/user_spotcheck.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/user_spotcheck.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/gpu_clocks_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/gpu_clocks_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_balanced.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_balanced.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_bestperf.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_pytorch_bestperf.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_tensorrt_fp16.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/latency_tensorrt_fp16.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_deploy_960.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_deploy_960.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_power_modes.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rt01_power_modes.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/trt_parity.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/latency_final_rtx4060/trt_parity.json`
- `docs/reports/Task2_Report_charts/ch5_assets/model_sizes_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/model_sizes_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_detectors.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_detectors.py`
- `docs/reports/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/p1_detector/bootstrap_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/phone_vs_pc.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/phone_vs_pc.json`
- `docs/reports/Task2_Report_charts/ch5_assets/pipeline/kitti_tracking.yaml` → `docs/reports/task2/Task2_Report_charts/ch5_assets/pipeline/kitti_tracking.yaml`
- `docs/reports/Task2_Report_charts/ch5_assets/pipeline_modules.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/pipeline_modules.json`
- `docs/reports/Task2_Report_charts/ch5_assets/protocol_timeline_20261016.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/protocol_timeline_20261016.py`
- `docs/reports/Task2_Report_charts/ch5_assets/protocol_timeline_extra_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/protocol_timeline_extra_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/protocol_timeline_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/protocol_timeline_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/a73_test_extract.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/a73_test_extract.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/brake_calib_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/brake_calib_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/brake_check.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/brake_check.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_brake_calib_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_brake_calib_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_closed_loop_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_closed_loop_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_highway_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_ped_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_fa_test_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_fa_test_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_predict.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_predict.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_runtime.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_runtime.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_runtime_test.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_runtime_test.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_score.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_score.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_score_v2.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_score_v2.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_highway_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_ped_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_summary.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_summary_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_test_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_test_highway_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/crash_test_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_test_ped_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/determinism_check.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/determinism_check.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/determinism_hw_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/determinism_hw_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/dev_select.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/dev_select.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/dev_select_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/dev_select_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/dev_select_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/dev_select_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/diag_ped.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/diag_ped.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/diag_ped_v1.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/diag_ped_v1.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/fa_test_score.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/fa_test_score.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/fa_test_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/fa_test_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/labels_test_a73.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/labels_test_a73.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/labels_test_make.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/labels_test_make.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/make_protocols.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/make_protocols.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/make_sched.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/make_sched.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/make_sched2.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/make_sched2.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/onsets_test_a73.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/onsets_test_a73.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/pass2_chain.ps1` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/pass2_chain.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/probe_urban.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/probe_urban.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/probe_urban_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/probe_urban_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_highway_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_highway_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_highway_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_highway_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_ped_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_ped_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_ped_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_dev_ped_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_test_highway_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_test_highway_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_test_highway_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_test_highway_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_test_ped_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_test_ped_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score2_test_ped_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score2_test_ped_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_dev_highway_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_dev_highway_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_dev_highway_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_dev_highway_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_dev_ped_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_dev_ped_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_dev_ped_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_dev_ped_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_test_highway_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_test_highway_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_test_highway_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_test_highway_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_test_ped_b0.4.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_test_ped_b0.4.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/score_test_ped_b1.0.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/score_test_ped_b1.0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/test_chain.ps1` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/test_chain.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_crash/warn_times.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/warn_times.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/dev_lead_coverage.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/dev_lead_coverage.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/dev_lead_coverage_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/dev_lead_coverage_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/labels_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/labels_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/labels_v2_make.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/labels_v2_make.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets_fcwa73v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets_fcwa73v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/onsets_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/protocol_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/protocol_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/run.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/run.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/run_v2.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/run_v2.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/sanity.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/sanity.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/sanity_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/sanity_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_a73/tiles.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_a73/tiles.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/fa_two_defs.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/fa_two_defs.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/fa_two_defs_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/fa_two_defs_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/gate_grid.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/gate_grid.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/gate_grid_dev_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/gate_grid_dev_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_gate/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_gate/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_klt/klt_dev_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_klt/klt_dev_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_klt/klt_ttc_dev.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_klt/klt_ttc_dev.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_klt/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_klt/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_lead/lead_grid.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_lead/lead_grid.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_lead/lead_grid_dev_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_lead/lead_grid_dev_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_lead/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_lead/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fcw_lead/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fcw_lead/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town03_ci_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town03_ci_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town03_metrics_FT1r4_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town03_metrics_FT1r4_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town07_ci_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town07_ci_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town07_metrics_FT1r4_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ft1r4_dev/town07_metrics_FT1r4_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_ablation_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/fusion_intersection.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_intersection.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/fusion_intersection_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/fusion_intersection_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/run.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/run.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_fusion/run_intersection.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_fusion/run_intersection.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/d1_ladder_results.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/d1_ladder_results.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/d1_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/d1_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_ablation.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_ablation.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_ablation_dev.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_ablation_dev.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_cost_4060.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_cost_4060.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_filtered.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_filtered.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W240.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W240.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W320.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W320.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W480.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_W480.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_protocol.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_dev_protocol.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_filtered_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_filtered_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_heldout_W240.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_heldout_W240.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_heldout_protocol.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_heldout_protocol.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_int01_runs.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_int01_runs.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_kitti.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_kitti.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_selection_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmc_scale_selection_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmcpatch/gmc_scale_patch.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmcpatch/gmc_scale_patch.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/gmcpatch/sitecustomize.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/gmcpatch/sitecustomize.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/int01_abab.log` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/int01_abab.log`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/int01_laptop_abab.ps1` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/int01_laptop_abab.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/laptop_abab_gate.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/laptop_abab_gate.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/laptop_abab_gate_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/laptop_abab_gate_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/laptop_procs_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/laptop_procs_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab.log` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab.log`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_attempt1_engine_load_fail.log` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_attempt1_engine_load_fail.log`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_gate_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_gate_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_abab_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pc_procs_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/procs_eq_check.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/procs_eq_check.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/procs_eq_check_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/procs_eq_check_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pyspy_summary.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pyspy_summary.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/pyspy_summary_bytetrack.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/pyspy_summary_bytetrack.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/rgbfix_int01_runs.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/rgbfix_int01_runs.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/speedup_eq_check.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/speedup_eq_check.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/speedup_eq_check_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/speedup_eq_check_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/speedup_int01_machine_state.log` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/speedup_int01_machine_state.log`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/speedup_int01_runs.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/speedup_int01_runs.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/speedup_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/speedup_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_int01/tracker_cost_4060.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_int01/tracker_cost_4060.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pc_deploy_on_phone_set.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pc_deploy_on_phone_set.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pc_deploy_on_phone_set_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pc_deploy_on_phone_set_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_phone_vs_pc/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/capture_fa_v1_report.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/capture_fa_v1_report.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/capture_fcw_v1_report.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/capture_fcw_v1_report.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/capture_fcw_v2_report.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/capture_fcw_v2_report.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/carla_fa_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fa_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/carla_unknown_share.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_unknown_share.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/carla_unknown_share_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_unknown_share_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_capture_chain.ps1` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_capture_chain.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_events.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_events.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_events.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_events.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_events_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_events_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_heldout_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_heldout_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fa_pipeline.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fa_pipeline.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw2_pipeline.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw2_pipeline.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_drop_locate.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_drop_locate.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_pipeline.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_pipeline.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime51.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime51.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime51_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime51_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime_check.sh` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime_check.sh`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime_check_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_runtime_check_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_warn_timing.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_warn_timing.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/fcw_warn_timing_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/fcw_warn_timing_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/kitti_ttc_eval_v22_pkg10.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/kitti_ttc_eval_v22_pkg10.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/pre_run_lock_sha256.txt` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/pre_run_lock_sha256.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/probe_count.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/probe_count.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/probe_count_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/probe_count_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_safegap_test.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_safegap_test.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_v6_dev.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/scale_ttc_v6_dev.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/score_ttc.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/score_ttc.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/spawn_compare_v1_v2.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/spawn_compare_v1_v2.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra_safegap.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra_safegap.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra_v6.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_extra_v6.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_fcw1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_fcw1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_safegap.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_safegap.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_v6.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_fcw_v6.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_fcw1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_fcw1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_safegap_test.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_safegap_test.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_selection_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_selection_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_v6_dev.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/ttc_v2_v6_dev.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid_dev_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid_dev_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid_test_fcw2_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_grid_test_fcw2_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_selection_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_selection_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_test_result_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/warn_rule_test_result_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/build_validation_report.py` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/build_validation_report.py`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/depth_range_absrel.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/depth_range_absrel.png`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/lane_culane_f1.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/lane_culane_f1.png`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/object_bdd_map.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/object_bdd_map.png`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/phone_parity.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/phone_parity.png`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/summary.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/summary.md`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/validation_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/validation_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v1/validation_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v1/validation_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/int8_accuracy_parity.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/int8_accuracy_parity.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/int8_accuracy_parity_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/int8_accuracy_parity_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/phone_vehicle_type_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/phone_vehicle_type_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/summary.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/summary.md`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/ufld_culane_test_local1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/ufld_culane_test_local1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/ufld_decode_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/ufld_decode_protocol_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/ufld_selection.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/ufld_selection.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/ufld_test_parity.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/ufld_test_parity.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/vtype_decision.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/vtype_decision.json`
- `docs/reports/Task2_Report_charts/ch5_assets/validation_v2/vtype_g4_parity.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/validation_v2/vtype_g4_parity.json`
- `docs/reports/Task2_Report_charts/figures/.gitignore` → `docs/reports/task2/Task2_Report_charts/figures/.gitignore`
- `docs/reports/Task2_Report_charts/figures/a_architecture.png` → `docs/reports/task2/Task2_Report_charts/figures/a_architecture.png`
- `docs/reports/Task2_Report_charts/figures/b_flow.png` → `docs/reports/task2/Task2_Report_charts/figures/b_flow.png`
- `docs/reports/Task2_Report_charts/figures/c5_a_proto_arch.png` → `docs/reports/task2/Task2_Report_charts/figures/c5_a_proto_arch.png`
- `docs/reports/Task2_Report_charts/figures/c5_b_demo.png` → `docs/reports/task2/Task2_Report_charts/figures/c5_b_demo.png`
- `docs/reports/Task2_Report_charts/figures/c5_c_val1.png` → `docs/reports/task2/Task2_Report_charts/figures/c5_c_val1.png`
- `docs/reports/Task2_Report_charts/figures/c5_g_d4.png` → `docs/reports/task2/Task2_Report_charts/figures/c5_g_d4.png`
- `docs/reports/Task2_Report_charts/figures/c5_h_phone_vs_pc.png` → `docs/reports/task2/Task2_Report_charts/figures/c5_h_phone_vs_pc.png`
- `docs/reports/Task2_Report_charts/figures/c_culane.png` → `docs/reports/task2/Task2_Report_charts/figures/c_culane.png`
- `docs/reports/Task2_Report_charts/figures/d_bdd.png` → `docs/reports/task2/Task2_Report_charts/figures/d_bdd.png`
- `docs/reports/Task2_Report_charts/figures/e_kitti.png` → `docs/reports/task2/Task2_Report_charts/figures/e_kitti.png`
- `docs/reports/Task2_Report_charts/figures/f_a73.png` → `docs/reports/task2/Task2_Report_charts/figures/f_a73.png`
- `docs/reports/Task2_Report_charts/figures/g_imbalance.png` → `docs/reports/task2/Task2_Report_charts/figures/g_imbalance.png`
- `docs/reports/Task2_Report_charts/figures/h_lane_paper.png` → `docs/reports/task2/Task2_Report_charts/figures/h_lane_paper.png`
- `docs/reports/Task2_Report_charts/figures/i_lane_acclat.png` → `docs/reports/task2/Task2_Report_charts/figures/i_lane_acclat.png`
- `docs/reports/Task2_Report_charts/figures/j_lane_scen.png` → `docs/reports/task2/Task2_Report_charts/figures/j_lane_scen.png`
- `docs/reports/Task2_Report_charts/figures/k_lane_method.png` → `docs/reports/task2/Task2_Report_charts/figures/k_lane_method.png`
- `docs/reports/Task2_Report_charts/figures/l_carla.png` → `docs/reports/task2/Task2_Report_charts/figures/l_carla.png`
- `docs/reports/Task2_Report_charts/figures/m_marking_real.png` → `docs/reports/task2/Task2_Report_charts/figures/m_marking_real.png`
- `docs/reports/Task2_Report_charts/figures/n_marking_curves.png` → `docs/reports/task2/Task2_Report_charts/figures/n_marking_curves.png`
- `docs/reports/Task2_Report_charts/figures/o_det_map.png` → `docs/reports/task2/Task2_Report_charts/figures/o_det_map.png`
- `docs/reports/Task2_Report_charts/figures/p_det_curves.png` → `docs/reports/task2/Task2_Report_charts/figures/p_det_curves.png`
- `docs/reports/Task2_Report_charts/figures/q_det_versions.png` → `docs/reports/task2/Task2_Report_charts/figures/q_det_versions.png`
- `docs/reports/Task2_Report_charts/figures/r_trackers.png` → `docs/reports/task2/Task2_Report_charts/figures/r_trackers.png`
- `docs/reports/Task2_Report_charts/figures/s_latency_size.png` → `docs/reports/task2/Task2_Report_charts/figures/s_latency_size.png`
- `docs/reports/Task2_Report_charts/figures/t_crash_closed_loop.png` → `docs/reports/task2/Task2_Report_charts/figures/t_crash_closed_loop.png`
- `docs/reports/Task2_Report_charts/figures/t_depth.png` → `docs/reports/task2/Task2_Report_charts/figures/t_depth.png`
- `docs/reports/Task2_Report_charts/figures/v_e2e.png` → `docs/reports/task2/Task2_Report_charts/figures/v_e2e.png`
- `docs/reports/Task2_Report_charts/figures/x_fail03.png` → `docs/reports/task2/Task2_Report_charts/figures/x_fail03.png`
- `docs/reports/Task2_Report_charts/make_report.py` → `docs/reports/task2/Task2_Report_charts/make_report.py`
- `docs/reports/Task2_Report_charts/pytest_gates.txt` → `docs/reports/task2/Task2_Report_charts/pytest_gates.txt`
- `docs/reports/Task2_Report_charts/t2_ch5.py` → `docs/reports/task2/Task2_Report_charts/t2_ch5.py`
- `docs/reports/Task2_Report_charts/t2_data.py` → `docs/reports/task2/Task2_Report_charts/t2_data.py`
- `docs/reports/Task2_Report_charts/t2_figs.py` → `docs/reports/task2/Task2_Report_charts/t2_figs.py`
- `docs/reports/Task2_Report_charts/t2_kappa.py` → `docs/reports/task2/Task2_Report_charts/t2_kappa.py`
- `docs/reports/Task2_Report_charts/t2_model_sizes.py` → `docs/reports/task2/Task2_Report_charts/t2_model_sizes.py`
- `docs/reports/Task2_Report_charts/tools/a73_stats.py` → `docs/reports/task2/Task2_Report_charts/tools/a73_stats.py`
- `docs/reports/Task2_Report_charts/tools/bdd_stats.py` → `docs/reports/task2/Task2_Report_charts/tools/bdd_stats.py`
- `docs/reports/Task2_Report_charts/tools/integrity.py` → `docs/reports/task2/Task2_Report_charts/tools/integrity.py`
- `docs/reports/Task2_Report_charts/tools/model_sizes.py` → `docs/reports/task2/Task2_Report_charts/tools/model_sizes.py`
- `docs/reports/Task2_Review_Professor_20261016.md` → `docs/reports/task2/Task2_Review_Professor_20261016.md`
- `docs/reports/Task2_Review_Professor_round2_20261016.md` → `docs/reports/task2/Task2_Review_Professor_round2_20261016.md`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/INVALID.txt` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/INVALID.txt`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/gpu.csv` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/gpu.csv`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/pip_freeze.txt` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/pip_freeze.txt`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/pretrained_weights.sha256` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/pretrained_weights.sha256`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/B_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/SUPERSEDED.txt` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/SUPERSEDED.txt`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v2_SUPERSEDED_partial/gpu.csv` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v2_SUPERSEDED_partial/gpu.csv`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/B_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/C_yolo11s_depth_pipeline.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/C_yolo11s_depth_pipeline.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/C_yolo11s_depth_pipeline.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/C_yolo11s_depth_pipeline.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/D_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/SUPERSEDED.txt` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/SUPERSEDED.txt`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/gpu.csv` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/gpu.csv`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/pip_freeze.txt` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/pip_freeze.txt`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/pretrained_weights.sha256` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/pretrained_weights.sha256`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/runner.sha256` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v3_SUPERSEDED_rgb_to_yolo/runner.sha256`

## Chi tiết từng nhánh

### `cursor/d4-native-runner`

1295 file giữ nguyên, 419 chuyển chỗ, 28 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 23, `(gốc)` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/d4-vn-finetune`

1294 file giữ nguyên, 419 chuyển chỗ, 26 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 20, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/drop-degenerate-boxes`

1264 file giữ nguyên, 86 chuyển chỗ, 21 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 15, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/fcw-capture`

1196 file giữ nguyên, 99 chuyển chỗ, 39 khác nội dung, 70 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `configs/risk/carla_fa_probe_count_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/probe_count_v1.json`
- `configs/risk/carla_fa_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fa_protocol_v1.json`
- `configs/risk/carla_fcw_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v1.json`
- `configs/risk/carla_fcw_protocol_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_ttc/carla_fcw_protocol_v2.json`
- `configs/risk/crash_brake_calib_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_brake_calib_v1.json`
- `configs/risk/crash_closed_loop_protocol_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_closed_loop_protocol_v1.json`
- `configs/risk/crash_dev_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_highway_v1.json`
- `configs/risk/crash_dev_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_dev_ped_v1.json`
- `configs/risk/crash_fa_test_v2.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_fa_test_v2.json`
- `configs/risk/crash_smoke_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_highway_v1.json`
- `configs/risk/crash_smoke_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_smoke_ped_v1.json`
- `configs/risk/crash_test_highway_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_test_highway_v1.json`
- `configs/risk/crash_test_ped_v1.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/t3_crash/crash_test_ped_v1.json`
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `scripts/risk` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `configs/risk` 22, `tests/risk` 22, `docs/reports` 9, `docs/superpowers` 8, `scripts/risk` 7, `docs/plans` 2

Danh sách (70 file chưa liệt kê ở nhánh trước):
- `configs/risk/carla_safe_gap_protocol_v6.json`
- `configs/risk/crash_v21_fa_town03.json`
- `configs/risk/crash_v21_fa_town10hd.json`
- `configs/risk/crash_v21_fa_town13.json`
- `configs/risk/crash_v21_smoke_fa_town13.json`
- `configs/risk/crash_v21_smoke_highway.json`
- `configs/risk/crash_v21_smoke_ped_town01.json`
- `configs/risk/crash_v21_smoke_ped_town02.json`
- `configs/risk/crash_v21_smoke_ped_town05.json`
- `configs/risk/crash_v21_test_highway.json`
- `configs/risk/crash_v21_test_ped_town01.json`
- `configs/risk/crash_v21_test_ped_town02.json`
- `configs/risk/crash_v21_test_ped_town05.json`
- `configs/risk/crash_v2_fa_town06.json`
- `configs/risk/crash_v2_fa_town10hd.json`
- `configs/risk/crash_v2_smoke_highway.json`
- `configs/risk/crash_v2_smoke_ped.json`
- `configs/risk/crash_v2_test_highway.json`
- `configs/risk/crash_v2_test_ped_town01.json`
- `configs/risk/crash_v2_test_ped_town02.json`
- `configs/risk/crash_v2_test_ped_town05.json`
- `configs/risk/dav2_input_size_protocol_v1.json`
- `docs/plans/2026-09-26-adas-week3-week10-execution.md`
- `docs/plans/2026-10-02-lane-quan-simulator-demo-goal.md`
- `docs/reports/README_CRASH_REPORT_PACKS.md`
- `docs/reports/crash_v21_gap_close_20261019/README.md`
- `docs/reports/crash_v21_gap_close_20261019/figures/fig_C_ep000_brake.png`
- `docs/reports/crash_v21_gap_close_20261019/figures/fig_C_ep050_brake.png`
- `docs/reports/crash_v21_gap_close_20261019/figures/fig_C_ep095_brake.png`
- `docs/reports/crash_v21_gap_close_20261019/figures/fig_C_ep140_brake.png`
- `docs/reports/crash_v21_gap_close_20261019/figures/fig_C_ep144_brake.png`
- `docs/reports/crash_v21_gap_close_20261019/make_fig_C_brake_plots.py`
- `docs/reports/crash_v21_gap_close_20261019/numbers.json`
- `docs/superpowers/plans/2026-09-20-lane-legal-machine-provisional-plan.md`
- `docs/superpowers/plans/2026-09-20-vietnam-lane-legal-hybrid-workflow.md`
- `docs/superpowers/plans/2026-09-21-lane-dataset-drive-report-plan.md`
- `docs/superpowers/plans/2026-09-21-vietnam-lane-legal-public-ensemble.md`
- `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`
- `docs/superpowers/specs/2026-09-15-assignment-bundles-design.md`
- `docs/superpowers/specs/2026-09-20-lane-legal-machine-provisional-design.md`
- `docs/superpowers/specs/2026-09-21-lane-dataset-drive-report-design.md`
- `scripts/risk/carla_determinism.py`
- `scripts/risk/carla_fa_capture.py`
- `scripts/risk/carla_fcw_capture.py`
- `scripts/risk/carla_segment_probe.py`
- `scripts/risk/carla_segment_pure.py`
- `scripts/risk/carla_validity_gate.py`
- `scripts/risk/dav2_input_size_eval.py`
- `tests/risk/fixtures/crash_plan_fixture.json`
- `tests/risk/fixtures/fcw_plan_golden/carla_fcw_protocol_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/carla_fcw_protocol_v2.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_brake_calib_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_dev_highway_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_dev_ped_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_smoke_highway_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_smoke_ped_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_test_highway_v1.json`
- `tests/risk/fixtures/fcw_plan_golden/crash_test_ped_v1.json`
- `tests/risk/test_carla_capture_v6_plan.py`
- `tests/risk/test_carla_determinism.py`
- `tests/risk/test_carla_fa_plan.py`
- `tests/risk/test_carla_fcw_capture_v2.py`
- `tests/risk/test_carla_fcw_plan.py`
- `tests/risk/test_carla_fcw_pure_pursuit.py`
- `tests/risk/test_carla_fcw_stanley.py`
- `tests/risk/test_carla_segment_probe.py`
- `tests/risk/test_carla_validity_gate.py`
- `tests/risk/test_cv_scale_hold.py`
- `tests/risk/test_dav2_input_size_eval.py`
- `tests/risk/test_ego_brake_disables_cv.py`

### `cursor/fcw-corridor-lead`

1281 file giữ nguyên, 299 chuyển chỗ, 23 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 11, `docs/reports` 7, `(gốc)` 3, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/fcw-runtime`

1278 file giữ nguyên, 299 chuyển chỗ, 26 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d2_phone_t60s.png`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d3_carla_dashboard.jpg`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d4_pc_lane_change_right.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 14, `docs/reports` 7, `(gốc)` 3, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/lane-runtime`

1259 file giữ nguyên, 86 chuyển chỗ, 26 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 20, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `cursor/safe-gap`

1196 file giữ nguyên, 86 chuyển chỗ, 39 khác nội dung, 15 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `scripts/risk` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 8, `configs/risk` 2, `docs/plans` 2, `tests/risk` 2, `scripts/risk` 1

### `cursor/self-calib`

1182 file giữ nguyên, 87 chuyển chỗ, 42 khác nội dung, 18 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `scripts/risk` 4, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 8, `src/adas_baselines` 3, `docs/plans` 2, `scripts/calib` 2, `configs/calib` 1, `docs/self_calib_app.md` 1

Danh sách (8 file chưa liệt kê ở nhánh trước):
- `configs/calib/self_calib_validation_v1.json`
- `docs/self_calib_app.md`
- `scripts/calib/diagnose_real.py`
- `scripts/calib/run_self_calib.py`
- `src/adas_baselines/calib/__init__.py`
- `src/adas_baselines/calib/self_calib.py`
- `src/adas_baselines/calib/validate.py`
- `tests/calib/test_self_calib.py`

### `exp/lily-research`

1281 file giữ nguyên, 419 chuyển chỗ, 17 khác nội dung, 41 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 11, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/reports` 21, `Phân chia/Integration_Triet_Khang` 20

Danh sách (41 file chưa liệt kê ở nhánh trước):
- `Phân chia/Integration_Triet_Khang/gates/tests/test_ttc_proof.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/a73_fa_second_annotator/README.md`
- `Phân chia/Integration_Triet_Khang/machine/exp/a73_fa_second_annotator/label_ui.html`
- `Phân chia/Integration_Triet_Khang/machine/exp/a73_fa_second_annotator/make_blind_pack.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/a73_fa_second_annotator/score_kappa.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/a73_fa_second_annotator/tests_smoke_kappa.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/tracking_compare_p2_protocol_v1.json`
- `Phân chia/Integration_Triet_Khang/machine/exp/tracking_compare_p2_protocol_v1.json.sha256`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/README.md`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/__init__.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/c1_accuracy.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/ccd_eval.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/counterfactual.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/fa.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/fixtures.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/io_util.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/replay.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/rules.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/run_ttc_proof.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/stats.py`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/WAITING_FINAL_RERUN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rerun_20261017/DONE.txt`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rerun_20261017/latency_yolov10s_final.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rerun_20261017/post_state.json`
- `docs/reports/Task2_Report_charts/ch5_assets/latency_final_rtx4060/rerun_20261017/pre_state.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_lily/LILY_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A0A5_MAPPING.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/TTC_PROOF_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/TTC_ablation_section.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/calibration_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/DEFERRED.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/c1_accuracy_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/calibration_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ccd_pilot_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/repro_gate.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/sensitivity_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/test_once_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/ttc_internal_ablation_stub_v0.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/ttc_proof_protocol_v1.json`
- `docs/reports/lily_adas_research/LILY_RESEARCH.md`

### `exp/mono-ranging-papers`

1281 file giữ nguyên, 419 chuyển chỗ, 17 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 11, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `exp/tracking-p2`

1280 file giữ nguyên, 419 chuyển chỗ, 18 khác nội dung, 43 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/reports` 22, `Phân chia/Integration_Triet_Khang` 21

Danh sách (3 file chưa liệt kê ở nhánh trước):
- `Phân chia/Integration_Triet_Khang/machine/exp/tracking_compare_p2_SELECTION_RESULT.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_tracking_p2/P2_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/tracking_p2_selection_decision_v1.json`

### `exp/ttc-proof`

1279 file giữ nguyên, 419 chuyển chỗ, 19 khác nội dung, 268 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 11, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1, `src/adas_baselines` 1

Chỉ còn trong tag, theo thư mục: `docs/reports` 240, `Phân chia/Integration_Triet_Khang` 22, `docs/superpowers` 6

Danh sách (228 file chưa liệt kê ở nhánh trước):
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/scripts/stage_data.ps1`
- `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/scripts/verify_crash_pack.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/A22_DECISION_PACK.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/A22_HELDOUT_PED_EVAL.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/A22_REINFER_DEPLOY_SNAPSHOT.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/AFK6_SUMMARY.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/AFK_SUMMARY_4060.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/ARTIFACT_INDEX.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/BRANCH_MAP_4060.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/BRANCH_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/CLAIMS_MAP.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/CROSS_BRANCH_STATUS/A73_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/CROSS_BRANCH_STATUS/LILY_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/CROSS_BRANCH_STATUS/P2_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/DATA_REQUEST_PED_RGB_REINFER.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/DATA_REQUEST_SOFTAIN_FCW.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/DESIGN_seal_a22_pack_2026-10-18.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/DISK_STAGED_WORKFLOW.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/DISK_STAGE_LOG.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/HARD_BLOCK_RESOLUTION.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/HEAVY48_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/HOW_TO_RUN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/IMPROVEMENTS_4060.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/IMPROVE_ROADMAP_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/LATENCY_ADMIN_SOP.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/LATENCY_OPERATIONAL_NOTE.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/MEDIA_PROOF_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/MERGE_REVIEW_NOTE.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PLAN_seal_a22_pack_2026-10-18.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A10_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A11_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A12_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A13_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A14_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A15_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A16_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A17_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A18_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A19_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A20_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A21_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A22_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A23_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A6_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A73_FILTER_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A73_FILTER_v2.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_A8_DESIGN.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_EP006_MECHANISM.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_HARDBLOCK_HYGIENE_v10.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_MET_WETCLOUDY.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_NEXT_RQ_CHARTER.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_PED_CF_FAIL_HARDBLOCK.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_PED_EARLIER_DET_SPEC_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_PED_TRAIN_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_REACTION_DISCLOSURE_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/PROTOCOL_NOTE_SOFTAIN_FCW_CAPTURE_SPEC_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/RIE_LOOP_STATUS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/SECTION_4_11_TTC_PROOF_DRAFT.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/UNBLOCK_HARD_BLOCKS.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/a4_replay_highway_test.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/a6_holdout_ped14_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/a6_holdout_preregister_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/a6_ped_dev_explore_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/c1_accuracy_real_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/c1_e3_audit_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/c1_e3_audit_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/calibration_real_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ccd_e4_crash_pilot.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ccd_e4_normal_pilot.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/crash_pack_verify.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/decision_pack_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/disk_stage_action_log_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/fa_a4_test_v2_real.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/RERUN_DELTA.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/a73_inventory_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/a73_score_singlepass_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/a8_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/a8_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/c1_rerun_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/crash_pack_verify_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/decision_pack_rerun_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/fa_a4_remeasure_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/latency_status_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/latency_status_48h.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/ped_deep_diag_48h.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/sensitivity_rerun_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/test_once_by_split_rerun_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/heavy48/test_once_rerun_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/latency_status_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/latency_status_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/latency_status_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/latency_status_v2.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ped_gap_failure_modes_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ped_gap_failure_modes_v1.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ped_test_n16_vs_protocol14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ped_test_n16_vs_protocol14.md`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/repro_gate_real_layout.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a10_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a10_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a73_filter_grid_rie.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a73_filter_research.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a73_filtered_score_rie.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/a8_fail_postmortem.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v1/latency_blocked_rie.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a11_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a11_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a12_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a12_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a13_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a13_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a14_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a14_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a15_fusion_coverage_silent.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a15_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a15_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a16_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a16_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a17_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a17_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a18_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a18_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a19_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a19_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a19_sandwich_highway_per_episode.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a19_sandwich_ped14_per_episode.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a19_sandwich_validation.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a20_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a20_holdout_sandwich.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a21_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a21_holdout_sandwich.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a21_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_decision_pack_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_heldout_ped_eval_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_holdout_ped14.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_holdout_sandwich.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_pack_verify_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_ped_dev_explore.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_reinfer_holdout_sandwich_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_reinfer_train_sandwich_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_sandwich_recheck_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a22_stats_harden_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a23_residual_sweep_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a73_far_precision_score_rie_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a73_filter_grid_rie_v2.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/a8_hurt_timing.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/afk10h_heartbeat.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/afk10h_hybrid_decision_pack_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/afk10h_preflight_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/carla_heldout_ped_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/carla_media_upload_20261018T152114Z.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/carla_media_upload_20261019T033940Z.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/carla_media_upload_latest.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ep006_a22_suppress_trace_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ep006_mechanism_decision_pack_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/g_ped_result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/g_wx_closure.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/gap_register.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/gap_register_a15.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/gap_register_closure.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/gap_register_unblock.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/hardblock_claim_hygiene_v10.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/hardblock_reconfirm_v8.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/hardblock_reconfirm_v9.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/hardblock_unblock_check_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/latency_admin_retry.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/latency_blocked_or_final.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/latency_status_FINAL_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/latency_status_operational_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/latency_yolov10s_FINAL.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ledger_sync_v10b.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/next_all_tracks_summary_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_any_person_ceiling.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_cf_fail_hardblock_proof.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_lead_timing_ceiling.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_reinfer_cf_merge_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_reinfer_train_cf_merge_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_reinfer_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_remaining_cf_fail_ceiling.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_size_prior_ceiling_probe.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_train_run_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/ped_train_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/reaction_sensitivity_disclosure_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/runtime_fcw_softrain_fog_export_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_lighting_clearnight_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_met_softrain_blocked_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_met_softrain_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_met_softrain_v1_per_episode.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_met_wetcloudy_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/sensitivity_met_wetcloudy_v1_per_episode.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/stretch_dry_run_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/t0_data_find_report_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/t0_data_gate_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2/try_unblock_when_ready_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/sensitivity_real_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/sensitivity_weather_note_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/test_once_by_split_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/test_once_real_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/ttc_power_curve_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/backfill_carla_media.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/build_a22_decision_pack.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/build_a22_stats_harden.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/build_reaction_sensitivity_disclosure.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/capture_fcw_softrain_fog.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/capture_lib.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/capture_ped_fail_eps.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/capture_ped_heldout_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/ped_fail_ep_params.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/carla_capture/ped_heldout_ep_params.json`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/check_hardblock_unblock.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/request_latency_final_elevation.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_a22_heldout_ped_eval_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_a22_reinfer_sandwich_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_a23_residual_sweep.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_afk10h_eval_sandwich_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_afk10h_hybrid_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_ep006_a22_suppress_trace_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_latency_final_admin.ps1`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_next_all_tracks_gates.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_ped_reinfer_cf_merge_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_ped_train_yolov10s_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_softrain_runtime_met_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/try_unblock_when_ready.ps1`
- `docs/superpowers/plans/2026-10-18-ttc-proof-seal-a22-pack.md`
- `docs/superpowers/specs/2026-10-18-ttc-proof-carla-capture-gather-design.md`
- `docs/superpowers/specs/2026-10-18-ttc-proof-next-all-tracks-design.md`
- `docs/superpowers/specs/2026-10-18-ttc-proof-phased-p0-p4-design.md`
- `docs/superpowers/specs/2026-10-18-ttc-proof-post-capture-cf-softrain-design.md`
- `docs/superpowers/specs/2026-10-18-ttc-proof-seal-a22-pack-design.md`

### `exp/ttc-proof-afk-bundle`

1280 file giữ nguyên, 419 chuyển chỗ, 18 khác nội dung, 53 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/reports` 32, `Phân chia/Integration_Triet_Khang` 21

### `feature/adas-proto-android`

1305 file giữ nguyên, 88 chuyển chỗ, 54 khác nội dung, 39 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `apps/android/app/src/proto/assets/camera/a73_20261004_084053.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73/20261004_084053.json`
- `apps/android/app/src/testProto/resources/lane_events_sequences_v1.json` → `tests/validation/fixtures/lane_events_sequences_v1.json`
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `apps/android` 13, `(gốc)` 3, `scripts/risk` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1

Chỉ còn trong tag, theo thư mục: `apps/android` 29, `docs/superpowers` 8, `docs/plans` 2

Danh sách (29 file chưa liệt kê ở nhánh trước):
- `apps/android/app/src/main/java/com/fa26ai71/adas/inference/Cv2BilinearResize.kt`
- `apps/android/app/src/main/java/com/fa26ai71/adas/inference/UfldDecodeMode.kt`
- `apps/android/app/src/proto/assets/models/vehicle_type_manifest.json`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchActivity.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchExtras.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchManifest.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchResultWriter.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchRunner.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/BenchThermalGuard.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/CameraProfileIo.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneEvents.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/StreamVideoGps.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VehicleTypeClassifier.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VehicleTypeCropV1.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VehicleTypeDecide.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VehicleTypeManifest.kt`
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VehicleTypeTrackVoter.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/BenchExtrasTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/BenchManifestTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/BenchResultWriterTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/BenchThermalGuardTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/Cv2BilinearResizeTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/LaneEventsTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/RangeSizePriorTypeTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/StreamVideoGpsTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/UfldDecodeModesTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/VehicleTypeCropV1Test.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/VehicleTypeDecideTest.kt`
- `apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/VehicleTypeTrackVoterTest.kt`

### `feature/adas-prototype-v1`

1422 file giữ nguyên, 86 chuyển chỗ, 37 khác nội dung, 10 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 8, `docs/plans` 2

### `khang/pipeline-handoff-20261007`

1262 file giữ nguyên, 86 chuyển chỗ, 23 khác nội dung, 1 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 17, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `HANDOFF_KHANG/README.md` 1

Danh sách (1 file chưa liệt kê ở nhánh trước):
- `HANDOFF_KHANG/README.md`

### `khang/prototype-pipeline-v1`

1259 file giữ nguyên, 115 chuyển chỗ, 26 khác nội dung, 157 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `Phân chia/Integration_Triet_Khang/khang/__init__.py` → `Phân chia/Integration_Triet_Khang/dataset/a73/__init__.py`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0000.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0000.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0001.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0001.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0002.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0002.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0003.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0003.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0004.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0004.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0005.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0005.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0006.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0006.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0007.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0007.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0008.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0008.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0009.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0009.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0010.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0010.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0011.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0011.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0012.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0012.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0013.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0013.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0014.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0014.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0015.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0015.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0016.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0016.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0017.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0017.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0018.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0018.json`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 20, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `Phân chia/Khang` 152, `(gốc)` 2, `Phân chia/Integration_Triet_Khang` 2, `HANDOFF_KHANG/README.md` 1

Danh sách (156 file chưa liệt kê ở nhánh trước):
- `HANDOFF_KHANG_PROTOTYPE_V1.md`
- `Phân chia/Integration_Triet_Khang/khang/fusion_hook.py`
- `Phân chia/Integration_Triet_Khang/khang/tests/test_fusion_hook.py`
- `Phân chia/Khang/adas-geodepth/.env.example`
- `Phân chia/Khang/adas-geodepth/.gitattributes`
- `Phân chia/Khang/adas-geodepth/.gitignore`
- `Phân chia/Khang/adas-geodepth/README.md`
- `Phân chia/Khang/adas-geodepth/configs/data/carla.yaml`
- `Phân chia/Khang/adas-geodepth/configs/data/kitti_object.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_ablation.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_final.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_final_rt48.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_r4.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_r4_min24.yaml`
- `Phân chia/Khang/adas-geodepth/configs/eval/p_paper.yaml`
- `Phân chia/Khang/adas-geodepth/configs/integration/hook.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/a_type_prior.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/a_type_prior_hard.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/b_residual.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/dav2.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/disnet.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/g1_class_prior.yaml`
- `Phân chia/Khang/adas-geodepth/configs/paths.yaml`
- `Phân chia/Khang/adas-geodepth/configs/runs.yaml`
- `Phân chia/Khang/adas-geodepth/configs/video/kitti_demo.yaml`
- `Phân chia/Khang/adas-geodepth/docs/plans/2026-10-08-geodepth-plan.md`
- `Phân chia/Khang/adas-geodepth/docs/specs/2026-10-08-geodepth-design.md`
- `Phân chia/Khang/adas-geodepth/pyproject.toml`
- `Phân chia/Khang/adas-geodepth/reports/figures/absrel_by_bin_eval_p_day_final_rt48_test.png`
- `Phân chia/Khang/adas-geodepth/reports/figures/height_spread_by_type.png`
- `Phân chia/Khang/adas-geodepth/reports/figures/scatter_eval_p_day_final_rt48_test.png`
- `Phân chia/Khang/adas-geodepth/reports/figures/video_frame_0120.png`
- `Phân chia/Khang/adas-geodepth/reports/figures/video_frame_0400.png`
- `Phân chia/Khang/adas-geodepth/reports/figures/video_frame_0900.png`
- `Phân chia/Khang/adas-geodepth/reports/geodepth_report.md`
- `Phân chia/Khang/adas-geodepth/reports/logs/execution_ledger.md`
- `Phân chia/Khang/adas-geodepth/reports/logs/final_verify.txt`
- `Phân chia/Khang/adas-geodepth/reports/logs/gate_khang.txt`
- `Phân chia/Khang/adas-geodepth/reports/logs/research_log.md`
- `Phân chia/Khang/adas-geodepth/reports/logs/startup_check.txt`
- `Phân chia/Khang/adas-geodepth/results/README.md`
- `Phân chia/Khang/adas-geodepth/results/TEST_OPENED.json`
- `Phân chia/Khang/adas-geodepth/results/carla/capture_camera.json`
- `Phân chia/Khang/adas-geodepth/results/carla/distance_eval.json`
- `Phân chia/Khang/adas-geodepth/results/carla/object_rows.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_ablation_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_ablation_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_ablation_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_ablation_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_rt48_test/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_rt48_test/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_rt48_test/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_rt48_test/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_test/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_test/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_test/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_final_test/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_min24_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_min24_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_min24_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_min24_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_r4_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_paper_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_paper_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_paper_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_paper_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/model/b_shape_ens_48_b_residual.json`
- `Phân chia/Khang/adas-geodepth/results/model/priors_split_day.json`
- `Phân chia/Khang/adas-geodepth/results/objects/objects_summary.json`
- `Phân chia/Khang/adas-geodepth/results/objects/type_probs24_summary.json`
- `Phân chia/Khang/adas-geodepth/results/objects/type_probs48_summary.json`
- `Phân chia/Khang/adas-geodepth/results/runtime_parity/parity.json`
- `Phân chia/Khang/adas-geodepth/results/submission_meta/distance_eval.json`
- `Phân chia/Khang/adas-geodepth/results/submission_meta/gate_report.json`
- `Phân chia/Khang/adas-geodepth/results/submission_meta/manifest.json`
- `Phân chia/Khang/adas-geodepth/results/tracking/ttc_eval_final2_0000_0003.json`
- `Phân chia/Khang/adas-geodepth/results/tracking/ttc_eval_ttc2_test_0018_0020.json`
- `Phân chia/Khang/adas-geodepth/results/video_stats.json`
- `Phân chia/Khang/adas-geodepth/scripts/build_size_prior_json.py`
- `Phân chia/Khang/adas-geodepth/scripts/build_submission.py`
- `Phân chia/Khang/adas-geodepth/scripts/cache_dense_depth.py`
- `Phân chia/Khang/adas-geodepth/scripts/carla/capture_distance_gt.py`
- `Phân chia/Khang/adas-geodepth/scripts/carla/eval_carla.py`
- `Phân chia/Khang/adas-geodepth/scripts/classify_crops.py`
- `Phân chia/Khang/adas-geodepth/scripts/eval_runtime_parity.py`
- `Phân chia/Khang/adas-geodepth/scripts/evaluate.py`
- `Phân chia/Khang/adas-geodepth/scripts/evaluate_ttc.py`
- `Phân chia/Khang/adas-geodepth/scripts/export_residual.py`
- `Phân chia/Khang/adas-geodepth/scripts/fit_priors.py`
- `Phân chia/Khang/adas-geodepth/scripts/make_figures.py`
- `Phân chia/Khang/adas-geodepth/scripts/make_video.py`
- `Phân chia/Khang/adas-geodepth/scripts/prepare_kitti.py`
- `Phân chia/Khang/adas-geodepth/scripts/render_run.py`
- `Phân chia/Khang/adas-geodepth/scripts/run_parallel.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/__init__.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/config.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/data/carla_geometry.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/data/kitti_object.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/data/kitti_tracking.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/data/splits.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/data/table.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/__init__.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/base.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/dense.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/disnet.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/ensemble.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/fusion.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/residual.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/depth/size_prior.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/bins.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/bootstrap.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/metrics.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/report_tables.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/runner.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/eval/temporal.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/integration/handoff_hook.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/integration/size_prior_export.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/integration/submission.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/io.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/perception/dense_depth.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/perception/vehicle_type.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/viz/overlay.py`
- `Phân chia/Khang/adas-geodepth/src/geodepth/viz/render_video.py`
- `Phân chia/Khang/adas-geodepth/tests/test_carla_geometry.py`
- `Phân chia/Khang/adas-geodepth/tests/test_config.py`
- `Phân chia/Khang/adas-geodepth/tests/test_dense.py`
- `Phân chia/Khang/adas-geodepth/tests/test_disnet.py`
- `Phân chia/Khang/adas-geodepth/tests/test_evaluate.py`
- `Phân chia/Khang/adas-geodepth/tests/test_fusion.py`
- `Phân chia/Khang/adas-geodepth/tests/test_handoff_hook.py`
- `Phân chia/Khang/adas-geodepth/tests/test_io.py`
- `Phân chia/Khang/adas-geodepth/tests/test_kitti_object.py`
- `Phân chia/Khang/adas-geodepth/tests/test_kitti_tracking.py`
- `Phân chia/Khang/adas-geodepth/tests/test_metrics.py`
- `Phân chia/Khang/adas-geodepth/tests/test_overlay.py`
- `Phân chia/Khang/adas-geodepth/tests/test_render_video.py`
- `Phân chia/Khang/adas-geodepth/tests/test_residual.py`
- `Phân chia/Khang/adas-geodepth/tests/test_residual_export.py`
- `Phân chia/Khang/adas-geodepth/tests/test_size_prior.py`
- `Phân chia/Khang/adas-geodepth/tests/test_size_prior_json.py`
- `Phân chia/Khang/adas-geodepth/tests/test_splits.py`
- `Phân chia/Khang/adas-geodepth/tests/test_submission.py`
- `Phân chia/Khang/adas-geodepth/tests/test_table.py`
- `Phân chia/Khang/adas-geodepth/tests/test_table_key.py`
- `Phân chia/Khang/adas-geodepth/tests/test_temporal_eval.py`
- `Phân chia/Khang/adas-geodepth/tests/test_vehicle_type.py`
- `Phân chia/Khang/adas-geodepth/tests/test_vehicle_type_rule.py`
- `REPORT_PIPELINE_V1.md`

### `lane/rv3-h4v2`

1144 file giữ nguyên, 87 chuyển chỗ, 37 khác nội dung, 24 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `scripts/lane` 10, `docs/superpowers` 8, `tests/lane` 4, `docs/plans` 2

Danh sách (14 file chưa liệt kê ở nhánh trước):
- `scripts/lane/rv3_h4v2/eval_h4v2.py`
- `scripts/lane/rv3_h4v2/gt_marking_h4v2.py`
- `scripts/lane/rv3_h4v2/h4v2_lib.py`
- `scripts/lane/rv3_h4v2/infer_h4v2_wsl.sh`
- `scripts/lane/rv3_h4v2/make_protocol.py`
- `scripts/lane/rv3_h4v2/route_probe.py`
- `scripts/lane/rv3_h4v2/run_post.sh`
- `scripts/lane/rv3_h4v2/run_sessions.sh`
- `scripts/lane/rv3_h4v2/t6_probe_lite.py`
- `scripts/lane/rv3_h4v2/t6_snap.py`
- `tests/lane/rv3_h4v2/conftest.py`
- `tests/lane/rv3_h4v2/test_cli_help.py`
- `tests/lane/rv3_h4v2/test_gates_and_decision.py`
- `tests/lane/rv3_h4v2/test_route_filter.py`

### `lane/task2-repro-20261025`

1422 file giữ nguyên, 142 chuyển chỗ, 38 khác nội dung, 10 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Lane/.gitattributes` → `docs/reports/task2/Task2_Lane/.gitattributes`
- `docs/reports/Task2_Lane/README.md` → `docs/reports/task2/Task2_Lane/README.md`
- `docs/reports/Task2_Lane/REFERENCES_LANE.md` → `docs/reports/task2/Task2_Lane/REFERENCES_LANE.md`
- `docs/reports/Task2_Lane/analysis/bdd_near_dup.json` → `docs/reports/task2/Task2_Lane/analysis/bdd_near_dup.json`
- `docs/reports/Task2_Lane/analysis/bdd_near_dup.py` → `docs/reports/task2/Task2_Lane/analysis/bdd_near_dup.py`
- `docs/reports/Task2_Lane/analysis/carla_event_f1.json` → `docs/reports/task2/Task2_Lane/analysis/carla_event_f1.json`
- `docs/reports/Task2_Lane/analysis/carla_event_f1.py` → `docs/reports/task2/Task2_Lane/analysis/carla_event_f1.py`
- `docs/reports/Task2_Lane/analysis/carla_map_ci.json` → `docs/reports/task2/Task2_Lane/analysis/carla_map_ci.json`
- `docs/reports/Task2_Lane/analysis/carla_map_ci.py` → `docs/reports/task2/Task2_Lane/analysis/carla_map_ci.py`
- `docs/reports/Task2_Lane/analysis/culane_near_dup.json` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup.json`
- `docs/reports/Task2_Lane/analysis/culane_near_dup.py` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup.py`
- `docs/reports/Task2_Lane/analysis/culane_near_dup_verify.json` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup_verify.json`
- `docs/reports/Task2_Lane/analysis/culane_near_dup_verify.py` → `docs/reports/task2/Task2_Lane/analysis/culane_near_dup_verify.py`
- `docs/reports/Task2_Lane/analysis/fill_lane_seeds.py` → `docs/reports/task2/Task2_Lane/analysis/fill_lane_seeds.py`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.json` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.json`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.png` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.png`
- `docs/reports/Task2_Lane/analysis/lane_failure_examples.py` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_examples.py`
- `docs/reports/Task2_Lane/analysis/lane_failure_groups.json` → `docs/reports/task2/Task2_Lane/analysis/lane_failure_groups.json`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `docs/reports` 2, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 8, `docs/plans` 2

### `lane/validation-v1`

1142 file giữ nguyên, 87 chuyển chỗ, 39 khác nội dung, 31 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 31, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1, `scripts/lane` 1

Chỉ còn trong tag, theo thư mục: `scripts/lane` 13, `docs/superpowers` 8, `tests/lane` 7, `docs/plans` 2, `src/adas_baselines` 1

Danh sách (7 file chưa liệt kê ở nhánh trước):
- `scripts/lane/phone_lane_bdd_eval.py`
- `scripts/lane/phone_lane_culane_eval.py`
- `scripts/lane/ufld_decode_select.py`
- `src/adas_baselines/lane/app_crop.py`
- `tests/lane/test_phone_lane_bdd_eval.py`
- `tests/lane/test_phone_lane_culane_eval.py`
- `tests/lane/test_ufld_decode.py`

### `main`

321 file giữ nguyên, 3 chuyển chỗ, 10 khác nội dung, 7 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `src/adas_baselines/depth/__init__.py` → `Phân chia/Khang/src/adas_baselines/depth/__init__.py`
- `src/adas_baselines/manifests.py` → `Phân chia/Khang/src/adas_baselines/manifests.py`
- `tests/test_manifests_cli.py` → `Phân chia/Khang/tests/test_manifests_cli.py`

Khác nội dung theo thư mục: `(gốc)` 4, `Phân chia/Quân` 2, `configs/lane` 1, `scripts/train_lstr_culane.py` 1, `src/adas_baselines` 1, `tests/lane` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 7

### `object/d4-20261020-base`

1551 file giữ nguyên, 419 chuyển chỗ, 23 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `docs/reports` 3, `object_rv2/d5_labels` 3, `(gốc)` 2, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/export` 1

### `object/d4-20261020-m1-quan-foldA`

1307 file giữ nguyên, 419 chuyển chỗ, 24 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 20, `(gốc)` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1

### `object/d4-20261020-m2-friend-foldB`

1307 file giữ nguyên, 419 chuyển chỗ, 24 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 20, `(gốc)` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1

### `object/d420261022-m2-friend-foldB`

1297 file giữ nguyên, 419 chuyển chỗ, 34 khác nội dung, 54 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 29, `(gốc)` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `results/d4_20261022_m2_friend_foldB` 54

Danh sách (54 file chưa liệt kê ở nhánh trước):
- `results/d4_20261022_m2_friend_foldB/README.md`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskoff/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskoff/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskoff/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskoff/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskoff/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskon/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskon/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskon/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskon/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s17_maskon/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskoff/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskoff/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskoff/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskoff/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskoff/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskon/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskon/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskon/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskon/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s29_maskon/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskoff/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskoff/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskoff/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskoff/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskoff/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskon/args.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskon/data.yaml`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskon/result.json`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskon/results.csv`
- `results/d4_20261022_m2_friend_foldB/jobs/d4_foldB_s43_maskon/train_list.txt`
- `results/d4_20261022_m2_friend_foldB/logs/build_20261021_135229.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/build_20261021_151141.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_135206.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_140901.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_140935.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_142525.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_151135.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_151146.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_151233.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/host_20261021_151706.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/preflight_20261021_140903.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/preflight_20261021_151147.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s17_maskoff_20261021_193730.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s17_maskon_20261021_151707.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s29_maskoff_20261022_041919.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s29_maskon_20261022_000357.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s43_maskoff_20261022_124003.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/run_d4_foldB_s43_maskon_20261022_082814.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/setup-pack_20261021_151237.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/setup_20261021_140936.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/setup_20261021_151234.log.gz`
- `results/d4_20261022_m2_friend_foldB/logs/smoke_20261021_142526.log.gz`
- `results/d4_20261022_m2_friend_foldB/smoke/smoke_result.json`

### `object/e1-truck-prior-20261022`

1297 file giữ nguyên, 419 chuyển chỗ, 34 khác nội dung, 5 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 29, `(gốc)` 2, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `Phân chia/Integration_Triet_Khang` 5

Danh sách (5 file chưa liệt kê ở nhánh trước):
- `Phân chia/Integration_Triet_Khang/gates/tests/test_truck_prior.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/carla_truck_detect.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/carla_truck_scenarios.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/truck_prior_eval.py`
- `Phân chia/Integration_Triet_Khang/machine/exp/truck_size_stats.py`

### `object/e5-phone-students`

1548 file giữ nguyên, 419 chuyển chỗ, 28 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 14, `object_rv2/e5` 4, `object_rv2/d5_labels` 3, `(gốc)` 2, `docs/reports` 2, `object_rv2/PACKAGE_MANIFEST.json` 1

### `object/machine-1-light-yolov10s`

1280 file giữ nguyên, 419 chuyển chỗ, 18 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `object/machine-2-medium-yolo11s`

1280 file giữ nguyên, 419 chuyển chỗ, 18 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `object/machine-3-heavy-yolov8s`

1280 file giữ nguyên, 419 chuyển chỗ, 18 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 12, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `object/machines-light-medium-heavy-20261003`

1282 file giữ nguyên, 419 chuyển chỗ, 16 khác nội dung, 0 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `docs/reports/Task2_Report_FA26AI71.docx` → `docs/reports/task2/Task2_Report_FA26AI71.docx`
- `docs/reports/Task2_Report_FA26AI71.manifest.json` → `docs/reports/task2/Task2_Report_FA26AI71.manifest.json`
- `docs/reports/Task2_Report_FA26AI71.pdf` → `docs/reports/task2/Task2_Report_FA26AI71.pdf`
- `docs/reports/Task2_Report_charts/README.md` → `docs/reports/task2/Task2_Report_charts/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/baseline_v10n/result_yolov10n_seed17.json` → `docs/reports/review2/repro/run_configs/baseline1_yolov10n/yolov10n_seed17/result.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/D4_README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/D4_README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/README.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/README.md`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d1_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d1_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d2_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d2_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d3_live_ep5_summary.json`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_pc_094055_metrics.jsonl`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/d4_phone_082052_events.csv`
- `docs/reports/Task2_Report_charts/ch5_assets/demo/evidence_index.md` → `docs/reports/task2/Task2_Report_charts/ch5_assets/demo/evidence_index.md`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.json` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.json`
- `docs/reports/Task2_Report_charts/ch5_assets/h3v2_bootstrap_by_clip_v1.py` → `docs/reports/task2/Task2_Lane/h3v2_scoring/bootstrap_by_clip_v1.py`
- `docs/reports/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg` → `docs/reports/task2/Task2_Report_charts/ch5_assets/img/d1_dashboard_too_close.jpg`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 10, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

### `quan/metric3d-baseline`

1262 file giữ nguyên, 115 chuyển chỗ, 23 khác nội dung, 174 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `Phân chia/Integration_Triet_Khang/khang/__init__.py` → `Phân chia/Integration_Triet_Khang/dataset/a73/__init__.py`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0000.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0000.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0001.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0001.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0002.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0002.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0003.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0003.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0004.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0004.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0005.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0005.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0006.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0006.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0007.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0007.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0008.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0008.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0009.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0009.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0010.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0010.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0011.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0011.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0012.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0012.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0013.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0013.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0014.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0014.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0015.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0015.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0016.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0016.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0017.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0017.json`
- `Phân chia/Khang/adas-geodepth/configs/camera/kitti_tracking/0018.json` → `Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/kitti_tracking/0018.json`

Khác nội dung theo thư mục: `Phân chia/Integration_Triet_Khang` 17, `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `Phân chia/Khang` 169, `(gốc)` 2, `Phân chia/Integration_Triet_Khang` 2, `HANDOFF_KHANG/README.md` 1

Danh sách (17 file chưa liệt kê ở nhánh trước):
- `Phân chia/Khang/adas-geodepth/configs/eval/p_day_dense.yaml`
- `Phân chia/Khang/adas-geodepth/configs/method/metric3d.yaml`
- `Phân chia/Khang/adas-geodepth/reports/metric3d_baseline.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_test/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_test/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_test/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_test/tables.md`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_val/RUN_DIR.txt`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_val/method_states.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_val/results.json`
- `Phân chia/Khang/adas-geodepth/results/eval/eval_p_day_dense_val/tables.md`
- `Phân chia/Khang/adas-geodepth/results/metric3d/TEST_OPENED_p_day_dense.json`
- `Phân chia/Khang/adas-geodepth/results/metric3d/dense_dav2_rerun_meta.json`
- `Phân chia/Khang/adas-geodepth/results/metric3d/dense_metric3d_meta.json`
- `Phân chia/Khang/adas-geodepth/results/metric3d/objects_summary_rebuilt.json`
- `Phân chia/Khang/adas-geodepth/src/geodepth/perception/metric3d.py`
- `Phân chia/Khang/adas-geodepth/tests/test_metric3d.py`

### `quan/rv2-lane-object-20261002`

1038 file giữ nguyên, 86 chuyển chỗ, 6 khác nội dung, 10 chỉ còn trong tag.

Chuyển chỗ (tối đa 20):
- `docs/reports/Quan_Task2_Lane_Report_v2.docx` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.docx`
- `docs/reports/Quan_Task2_Lane_Report_v2.pdf` → `docs/reports/task2/Quan_Task2_Lane_Report_v2.pdf`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov10s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/A_yolov8s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11n.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolo11s.log`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.json`
- `object_rv2/parallel_pipeline/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log` → `object_rv2/parallel_pipeline/_archive/bench_rtx5060ti_v1_INVALID_lane_on_cpu/B_yolov10n.log`

Khác nội dung theo thư mục: `(gốc)` 3, `docs/reports` 1, `object_rv2/PACKAGE_MANIFEST.json` 1, `object_rv2/parallel_pipeline` 1

Chỉ còn trong tag, theo thư mục: `docs/superpowers` 8, `docs/plans` 2
