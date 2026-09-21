# Detection experiment configs

> Baseline configs được khóa. Muốn thay hyperparameter, copy sang file experiment mới và giữ nguyên bản đối chứng.

- `screening.yaml`: YOLOv10n/s/m, tối đa 50 epochs, patience 10, seed 17.
- `confirmation.yaml`: hai ứng viên shortlist; file chuẩn giữ đủ YOLOv10n/s/m để reproducible selection, tối đa 100 epochs, patience 15, seeds 17/29/43.
- Tất cả dùng BDD100K manifests cố định, `imgsz=640`, effective batch 16 và `shared_bdd100k_v1`.
- Không bật auto-download; checkpoint phải là file local có provenance và SHA-256.
- Detector metrics được báo trước ByteTrack. Tracker tuning là experiment riêng và không được thay xếp hạng detector screening.
- Mỗi conversion dùng output directory mới; converter fail-closed nếu artifact cũ có thể gây leakage.

## P.121 specialist pretraining

- `p121_pretraining.yaml` là config riêng, **không thuộc bảng fairness BDD100K**.
- Chỉ dùng `synthetic_train_v2` để pretrain YOLOv10s; `validation_split` và `test_split` bắt buộc là `null`.
- Không báo mAP/precision/recall cuối từ synthetic-only run. Các số dưới cell chỉ là training diagnostics.
- Checkpoint phải tồn tại dưới `ADAS_CHECKPOINT_ROOT`; workflow từ chối auto-download.
- Smoke check: `python scripts/train_p121.py --smoke`.
- Full run sau khi kiểm tra GPU: `python scripts/train_p121.py --run`.

Các `.yaml` dùng JSON-compatible syntax để validation không phụ thuộc PyYAML.
