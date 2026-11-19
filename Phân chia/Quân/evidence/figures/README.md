# Evidence figures

Các hình trong thư mục này được sinh bằng `scripts/generate_lane_evidence_figures.py` chỉ từ artifact CSV/JSON đã có. Script không train, infer hoặc nhập metric thủ công.

`figure_manifest.json` là index máy đọc được, ghi SHA-256 của mọi source được dùng và xác nhận:

- `manual_metric_entry=false`;
- `training_or_inference_run=false`;
- scenario metrics không có trong canonical validation bundle được giữ là `unavailable`.

## Danh mục

| Figure | Nội dung | Lưu ý diễn giải |
|---|---|---|
| `accuracy_latency_pareto` | Local validation F1 và p50 latency | Chỉ so sánh các run trong canonical local protocol. |
| `baseline_evidence_heatmap` | Mức hoàn tất evidence theo baseline | Tách canonical completeness khỏi repo-local portability. |
| `published_vs_local` | Published/reference và local reproduced | Không dùng published metric để thay local result hoặc primary ranking. |
| `coverage_robustness` | Prediction coverage và availability của scenario metrics | Missing scenario evidence không được chuyển thành zero. |
| `legal_evidence_funnel` | Trạng thái L0-L2 | Agent annotations luôn giữ `human_verified=false`. |
| `calibration_evidence_ladder` | Trạng thái C0-C4 | C0 là software/protocol evidence, không phải physical accuracy. |
| `reference_coverage` | Phân bố reference theo evidence type và topic | Dữ liệu lấy từ canonical reference census. |

Mỗi figure có cả `.png` và `.svg`; provenance chính xác nằm trong `figure_manifest.json`.
