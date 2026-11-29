# Handoff nghiên cứu Lane - Quân

> **Snapshot:** 2026-09-30 (Phase A software-only addendum; frozen baseline evidence remains unchanged)  
> **Owner:** Quân  
> **Phạm vi tài liệu:** lane baseline, ego-lane geometry, lane-marking legal semantics, physical calibration và các interface bàn giao liên quan.  
> **Giới hạn:** không training lại, không mở test để chọn model/threshold. Phase A kiểm hash, đóng gói hậu kiểm từ frozen predictions và chạy software-only replay/tests; **không** đo A73 hay tạo human ground truth.

## 1. Cách đọc và thứ tự ưu tiên evidence

Tài liệu này không thay thế raw artifact. Khi hai nguồn mâu thuẫn, dùng thứ tự sau:

1. Raw/frozen run artifact, hash, evaluator output và completion audit.
2. Master assignment `C:/Users/Admin/Desktop/Phân công/00-Tong-Hop-He-Thong-ADAS.md` cho phạm vi, trạng thái và thứ tự tích hợp.
3. Machine-readable status trong `artifacts/quan/` và `.artifacts/`.
4. Kế hoạch, notebook và source code chỉ chứng minh protocol/tooling, trừ khi chúng trỏ tới raw evidence đã kiểm tra.

Ba artifact lane canonical hiện được master chỉ định nằm ngoài checkout này, tại `E:/FA26AI71_Quan/artifacts/lane/comparison/validation_review1/`:

- `lane_model_comparison.json`
- `lane_confirmation_runs.csv`
- `completion_audit.json`

Cả ba đường dẫn đã tồn tại và được đối chiếu hash tại thời điểm rà soát. Mapping claim-to-artifact đã được khóa trong `Phân chia/Quân/evidence/CLAIM_TO_EVIDENCE_INDEX.json`; tuy nhiên, raw canonical bundle vẫn nằm ngoà checkout nên repo-local portability chưa hoàn tất.

## 2. Phạm vi Quân

Quân chịu trách nhiệm:

- Bảo toàn và bàn giao benchmark sáu lane baseline: Canny-ROI-Hough, UFLD-R18, LaneATT-R18, RESA-R50, CLRNet-R18 và LSTR Transformer.
- Tách kết quả standalone CULane khỏi downstream ego-boundary, IPM, footprint, intrusion/correction, TLC, ego-lane relation và cut-in.
- Thực hiện export/parity, selection memo và runtime evidence theo đúng domain Desktop/A73; không dùng Desktop GPU timing thay A73 timing.
- Quản lý lane-marking legal semantics như sidecar có `unknown`/abstention, không làm thay đổi frozen lane geometry.
- Quản lý camera/calibration contract, fail-closed state và bằng chứng physical calibration cho lane geometry.
- Tích hợp lane vào HMI/risk path sau khi nhận tracks/timestamps từ Triết B và footprint/range/uncertainty từ Khang.
- Tổng hợp claim scope cho paper/demo nhưng không biến prototype thành certified ADAS claim.

Ngoài phạm vi handoff này:

- Không đề xuất lane architecture hoặc baseline mới.
- Không train lại sáu baseline đã freeze, ngoại trừ clean reproduction được master cho phép.
- Không thay detection/depth/TTC reference stack hoặc shared contract khi chưa có proposal, migration note, regression test và đồng thuận tích hợp.
- Không dùng legal semantics P2 để chặn geometric warning P0.

## 3. Interface và protocol được bảo vệ

Không được âm thầm thay đổi các invariant sau:

- `contract_version = "2.0"`; pixel box/keypoint/lane ở original-image coordinates, kèm resize/letterbox/crop transform.
- Vehicle frame: `x` hướng trước, `y` hướng trái, `z` hướng lên.
- `timestamp_ns` monotonic; phải ghi clock source/alignment. Observation quá `300 ms` là stale và không phát critical warning.
- Unknown/invalid dùng JSON `null`, không dùng `-1`, `NaN` hoặc `inf`; degraded/abstained output phải có `reason_codes`.
- Official CULane train/validation/test lists, evaluator, lane width, IoU threshold, image/coordinate convention và công thức metric là bất biến.
- Model/checkpoint selection chỉ dùng validation. Final test không được dùng để chọn model, threshold hoặc sửa hypothesis.
- Frozen baseline config/checkpoint/raw artifact không bị ghi đè; correction phải tạo run mới và correction note.
- Legal semantics giữ trong sidecar versioned; `style`, `color`, `multiplicity`, `ego_relation`, `direction_role` không được suy ra thành human ground truth.
- Camera profile phải bind với camera ID, resolution, rotation, stabilization, crop và mount. Mismatch phải `CALIBRATION_INVALID`/`UNKNOWN`, không tiếp tục hiển thị số metric.
- Shared files `src/adas_baselines/contracts.py`, `src/adas_baselines/contracts_v2.py` và `src/adas_baselines/pipeline.py` chỉ được thay đổi qua quy trình contract change của nhóm.

## 4. Trạng thái tổng hợp

| Hạng mục | Trạng thái trung thực | Được phép tuyên bố | Chưa được phép tuyên bố |
|---|---|---|---|
| Six-model validation screening | **Complete/frozen trong canonical external evidence**; cả sáu có validation coverage `9,675/9,675` | Benchmark validation cùng protocol đã hoàn tất | Test-set SOTA, Vietnam-domain accuracy, downstream geometry quality |
| CLRNet/LaneATT confirmation | **Complete/frozen**; seeds `17/29/43`, audit `PASS` | Mean/std validation, Desktop/GPU runtime theo artifact | A73 runtime hoặc A73 model selection |
| Notebook bundle | **Protocol/orchestration only**; 7 notebook đều không có executed cell/output | Restart-safe/manual gate và expected artifact schema | Notebook tự nó là bằng chứng run |
| `QU-04` Canny failure gallery | **Complete ở phạm vi hậu kiểm định tính**; 51 record/9 scenario có sample ID và hash | Gallery từ frozen test predictions theo seed/rule cố định; có ca đúng và sai | Per-image CULane score, prevalence hoặc nguyên nhân `false-edge`/`broken-line` chưa được người xem xác nhận |
| `QU-09` ego-path/downstream | **Complete ở phạm vi structural validation proxy**; 6 confirmation runs, coverage `9,675/9,675` mỗi run | Availability, continuity, jitter và tọa độ pixel ảnh gốc theo report | Centimet accuracy, physical IPM, live ego-lane relation với Object/Depth |
| CLRNet/LaneATT/UFLD ONNX và deployment | **Ba export/validation pass** `9,675/9,675`, parity F1 `≤0.5 pp`; Desktop CLRNet và UFLD fallback frozen; LaneATT Android là candidate | Preprocess/decoder/coordinate fixture, Desktop role decision và recorded replay software projection | A73 timing, A73 selection, physical lane accuracy hoặc live end-to-end acceptance |
| L0 legal pilot | **Complete** | Pilot selection/provenance đã freeze | Human annotation quality |
| L1 legal annotation | **Diagnostic/provisional** | Tooling, schema và adjudication queue đã tạo | Legal accuracy hoặc release-grade GT |
| L2 H0/H0-T | **Software complete, data blocked** | Evaluator fail-closed khi không có approved labels | Macro-F1, calibration, temporal gain hoặc false-warning rate |
| C0 calibration protocol | **Software complete** | Protocol/schema/test guard đã có | Intrinsic profile đo thật hoặc centimet accuracy |
| C1-C4 physical calibration | **Chưa thực hiện/blocked** | Blocker và gate đã được nêu | A73 physical accuracy, mount robustness, drift/thermal stability |
| Desktop/Android end-to-end | **Chưa accepted** | Lane research component có phần frozen | End-to-end ready, product safety hoặc certified ADAS |

**Phase A software-only handoff:** `E:/FA26AI71_Quan/artifacts/lane/phase_a/phase_a_20260930_software_ready_v2/phase_a_status.json` là audit tổng hợp mới. Nó trỏ bằng hash tới frozen comparison/`QU-09`/ba ONNX report/deployment/replay và tới packet `QU-04`, legal/calibration, replay verification thuộc `phase_a_20260930_software_ready_v1`. Hai `run_id` tách biệt vì audit nguồn được chạy lại với gate chặt hơn; không artifact frozen nào bị ghi đè. Mốc là `software_ready_external_gates_pending`, **không** phải toàn bộ Lane `complete`.

## 5. Sáu baseline lane và notebook bàn giao

Số trong bảng này là **validation screening seed 17** từ canonical external artifact. Chúng không phải final-test metric và không phải A73 timing.

| Baseline | Notebook | Validation F1 | p50 / p95 | Trạng thái và giới hạn |
|---|---|---:|---:|---|
| Canny-ROI-Hough | `Phân chia/Quân/notebooks/RUN_CANNY_HOUGH_BASELINE.ipynb` | `0.121399` | `3.638 / 5.953 ms` | Evidence pass, coverage `9,675`; kết quả thấp là negative control hợp lệ. `QU-04` gallery đã có, chỉ mang ý nghĩa định tính hậu kiểm. |
| UFLD-R18 | `Phân chia/Quân/notebooks/RUN_UFLD_TRAINING.ipynb` | `0.739896` | `8.017 / 9.924 ms` | Screening evidence pass; ONNX/parity pass và fallback role đã frozen. Author checkpoint trong notebook chỉ là reference. |
| LaneATT-R18 | `Phân chia/Quân/notebooks/RUN_LANEATT_TRAINING.ipynb` | `0.759616` | `6.465 / 8.072 ms` | Screening + confirmation `17/29/43` pass; ONNX/parity pass. Android Balanced vẫn là candidate chờ A73 timing/thermal. |
| RESA-R50 | `Phân chia/Quân/notebooks/RUN_RESA_TRAINING.ipynb` | `0.781383` | `23.705 / 30.359 ms` | Screening evidence pass; không có three-seed confirmation trong master. |
| CLRNet-R18 | `Phân chia/Quân/notebooks/RUN_CLRNET_TRAINING.ipynb` | `0.805592` | `8.472 / 11.602 ms` | Screening pass; confirmation `17/29/43` pass; Desktop Accuracy selection theo validation. Diagnostic upstream `0.790764` không phải final metric. |
| LSTR Transformer | `Phân chia/Quân/notebooks/RUN_LSTR_TRANSFORMER_TRAINING.ipynb` | `0.594667` | `7.390 / 14.129 ms` | Full-coverage validation screening pass. Run cũ chỉ có `30,753/34,680` test predictions bị loại khỏi ranking; không ghi đè artifact cũ. |

Confirmation aggregate đã freeze:

- CLRNet-R18: validation F1 `0.798923 ± 0.003536`, mean p50 `8.488 ms`, mean p95 `10.068 ms`, mean `116.893 FPS`.
- LaneATT-R18: validation F1 `0.767844 ± 0.006296`, mean p50 `6.601 ms`, mean p95 `10.470 ms`, mean `146.410 FPS`.

Giới hạn chung:

- `scenario_metrics_status` trong canonical validation evidence là `unavailable_on_official_validation_split`; không được tự tạo per-scenario claim.
- `Phân chia/Quân/notebooks/COMPARE_LANE_MODELS.ipynb` chỉ đọc `final_summary.json`, tách `PRIMARY`/`REFERENCE`/`INCOMPLETE`, không train, không inference và không điền metric thiếu.
- Tất cả notebook hiện có `execution_count=null` và không có output lưu trong notebook. Kết luận phải truy về artifact, không truy về notebook rendering.
- `Phân chia/Quân/evidence/BASELINE_STATUS_MATRIX.csv` và `Phân chia/Quân/evidence/CLAIM_TO_EVIDENCE_INDEX.json` đã tách rõ `canonical_evidence_status` khỏi `repo_local_availability`: cả sáu canonical validation run là `local_reproduced`, nhưng raw bundle chưa được copy vào release bundle trong checkout.

## 6. Legal semantics: L0-L2

### L0 - Freeze resource ledger và pilot protocol

**Trạng thái: complete.**

- Evidence: `artifacts/quan/lane_legal/pilot_v1/selection_report.json` và `artifacts/quan/lane_legal/pilot_v1/pilot_manifest.jsonl`.
- Pilot gồm `100` frame, split `80 train / 20 val / 0 test`, `45` scene clusters; sealed test không bị chọn/mở.
- Cross-split scene conflict report là rỗng trong selection report.
- Weather, lighting, road geometry, occlusion và paint quality vẫn là human-review fields; machine selection không chứng minh coverage của các condition này.
- Strict-audited machine subset chỉ còn `20` training rows, không đủ để biện minh train semantic head.

### L1 - Independent review và agreement

**Trạng thái: `provisional_agent_review_complete`, không release-grade.**

- Evidence: `artifacts/quan/lane_legal/pilot_v1/independent_agent_annotation_status.json`, `artifacts/quan/lane_legal/pilot_v1/l1_status.json` và `artifacts/quan/lane_legal/pilot_v1/agent_overlap_agreement.json`.
- Agent A có `100` assigned frames; Agent B có `36` overlap frames; `48` matched marking groups; `15` adjudication items.
- Mean normalized polyline disagreement là `0.0`, nhưng semantic kappa chỉ `0.333-0.444`, thấp hơn gate `0.80`.
- Blocker: agent labels không phải human ground truth, semantic agreement không đạt và cần named-human adjudication.
- **Mọi agent annotation/review trong phase này có `human_verified=false`.** Chỉ được dùng cho diagnostic pre-review và adjudication queue; không được dùng để claim legal accuracy, ground truth hoặc release readiness.

### L2 - H0 deterministic và temporal H0-T

**Trạng thái: `software_complete_data_blocked`.**

- Evidence: `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json`.
- Evaluator giữ test access `disabled` và fail closed với `evaluated_markings=0` do không có human-approved validation markings.
- Chưa có macro-F1, per-class precision/recall, reliability, unknown coverage, temporal stability hoặc false legal-warning result hợp lệ.
- Source/tooling đã có tại `src/adas_baselines/lane/legal_style.py` và `scripts/evaluate_lane_style.py`; sự tồn tại của code không thay thế data evidence.

## 7. Physical calibration: C0 và các phase bị chặn

### C0 - Calibration protocol freeze

**Trạng thái: `software_complete`; `physical_accuracy_claimed=false`.**

- Protocol: `configs/lane/a73_calibration_protocol.json`.
- Tooling: `src/adas_baselines/lane/calibration_quality.py` và `scripts/calibrate_a73_camera.py`.
- Protocol pin camera ID, image size, rotation, stabilization, crop, capture metadata, mount ID, diversity bins, deterministic holdout và per-view outlier gate.
- Target `20` valid views; hard minimum trong phase kế tiếp là `8`; target quality `<=0.5 px`, hard gate `<=1.0 px` cho calibration/holdout mean.
- Reprojection pixel error không phải centimet ground-control accuracy.

### C1-C4 - Chưa có acceptance evidence

- **C1 intrinsic:** blocked bởi A73 chưa kết nối/authorize và thiếu checkerboard capture set đo thật.
- **C2 extrinsic/ground plane:** blocked bởi rigid mount, measured mount geometry, thước/laser/level và safe flat test area.
- **C3 physical intrusion:** chưa có measured offsets/raw ground truth; dashcam footage không được coi là metric GT.
- **C4 drift/runtime robustness:** chưa có A73 smoke/stability/recovery/thermal sessions.
- Không hiển thị số centimet nếu P95 uncertainty chưa được chứng minh `<=10 cm` trong operating domain đã khai báo.
- Planned ground-control evidence root là `artifacts/quan/calibration/a73/ground_control/`; đường dẫn này hiện chưa có artifact để tích hợp.

## 8. Negative results và blocker phải giữ trong audit trail

- Canny-ROI-Hough đạt validation F1 `0.121399`: nhanh nhưng accuracy thấp; không được xóa vì đây là sanity/negative-control result.
- LSTR run cũ chỉ có `30,753/34,680` test prediction files: không được xếp hạng, không được coi là full-coverage final test.
- Official validation artifact không có scenario metrics: không được bịa per-scenario robustness table.
- Strict audit thu hẹp machine training-eligible data xuống `20` rows: neural semantic head không có data gate.
- Agent semantic kappa `0.333-0.444` không đạt `0.80`: L1 phải giữ provisional và chờ named-human adjudication.
- L2 có `0` evaluated markings: đây là fail-closed diagnostic, không phải F1 bằng 0 và không phải benchmark hoàn tất.
- C0 chỉ có software/protocol evidence: không có measured intrinsic/extrinsic, ground-control, repeated-mount hoặc A73 thermal evidence.
- `QU-04`, `QU-09`, ONNX export/parity và Desktop/fallback decision đã có external evidence hash-checked; **không** suy ra CARLA downstream, A73 Pareto hoặc physical acceptance từ các kết quả này.

## 9. Threats to validity

### Internal validity

- Chỉ CLRNet và LaneATT có confirmation ba seed; bốn baseline còn lại là screening seed 17 trong bảng canonical.
- Notebook không lưu execution output; việc notebook trông “sẵn sàng” không chứng minh run đã chạy.
- Canonical lane evidence nằm ngoài checkout; release reproducibility phụ thuộc việc copy/index/hash đúng artifact.
- Runtime có thể nhạy với GPU, driver, precision, preprocessing và measurement scope; chỉ so sánh run cùng frozen protocol.
- Agent reviewers có thể chia sẻ cùng machine pre-annotation bias; geometry agreement `0.0` không bù cho semantic disagreement thấp.

### Construct validity

- CULane lane F1 không đo trực tiếp ego-boundary continuity, metric intrusion, TLC, cut-in hoặc false FCW.
- Reprojection error đo image fit, không chứng minh physical lane-offset accuracy.
- Public-model consensus hoặc agent visual acceptance không phải human ground truth.
- Legal appearance classification không tự động xác định legal severity; còn phụ thuộc ego-side, direction role, crossing và rule provenance.

### External validity

- CULane không đại diện đầy đủ cho vạch mòn, sửa đường, curb, glare, xe máy dày đặc và quy ước vạch đường Việt Nam.
- CARLA là simulator evidence; không được trình bày như A73 centimet accuracy.
- Desktop/GPU throughput không đại diện cho A73 latency, sustained throughput, thermal throttling hoặc interruption recovery.
- Pilot `100` frame chưa chứng minh subgroup generalization; chỉ báo subgroup khi support gate được đáp ứng.

### Conclusion validity

- Không so sánh published paper number với local validation number nếu khác split, evaluator, backbone, resolution, checkpoint provenance hoặc timing scope.
- Không biến missing/incomplete thành zero, và không nội suy mean/std cho run thiếu.
- Không chọn threshold/model bằng final test; test chỉ được mở sau freeze.

## 10. Evidence tiers

| Tier | Loại evidence | Claim được phép | Ví dụ hiện có |
|---|---|---|---|
| E0 - Frozen run evidence | Raw predictions/evaluator, measured runtime, hashes, immutable config, completion audit | Local empirical result trong đúng dataset/split/hardware scope | External `validation_review1` comparison/audit và confirmation CSV |
| E1 - Machine-readable execution/status | Status JSON, protocol config, test receipt, manifest/hash | Tooling/protocol/gate status | `artifacts/quan/lane_legal/phase_l0_c0_l1_l2_status.json`, `configs/lane/a73_calibration_protocol.json` |
| E2 - Diagnostic/provisional | Machine labels, public-model ensemble, agent review, incomplete evaluator | Debug, queue, blocker, hypothesis refinement | `.artifacts/lane_legal/public_models/public_ensemble_v1_summary.json`, L1/L2 artifacts |
| E3 - Plan/template/reference | Master plan, research plan, notebooks, literature | Intended method, constraints, rationale | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`, seven notebooks |
| E4 - Missing/blocked | Planned path không có measured evidence | Chỉ được ghi là gap/blocker | C1-C4 ground-control/A73 runtime evidence |

Không nâng claim từ E2/E3 lên E0 chỉ vì unit test pass, notebook có code, report có hình ảnh hoặc demo trông hợp lý.

## 11. Evidence/reference package đã tích hợp

Các entry point sau đã được tạo và parse/consistency-check trong gói bàn giao:

- `Phân chia/Quân/evidence/BASELINE_STATUS_MATRIX.csv`
- `Phân chia/Quân/evidence/CLAIM_TO_EVIDENCE_INDEX.json`
- `Phân chia/Quân/evidence/REFERENCES_MASTER.csv`
- `Phân chia/Quân/evidence/REFERENCE_TRACEABILITY.md`
- `Phân chia/Quân/evidence/references.bib`
- `Phân chia/Quân/evidence/LITERATURE_SEARCH_LOG.md`
- `Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.csv`
- `Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.md`
- `Phân chia/Quân/evidence/ARTIFACT_AUDIT_NOTES.md`
- `Phân chia/Quân/evidence/figures/README.md`
- `Phân chia/Quân/evidence/figures/figure_manifest.json`

`REFERENCE_TRACEABILITY.md` và `SOTA_EVIDENCE_MATRIX.md` là entry point cho source provenance/comparability. `CLAIM_TO_EVIDENCE_INDEX.json` là entry point cho claim-to-run/config/checkpoint/split/evaluator/raw-artifact/hash/reference. `figure_manifest.json` truy ngược mọi hình tới source CSV/JSON và SHA-256.

Reference census hiện có `44` canonical entries, `41` BibTeX entries và `28` SOTA/comparability rows (gồm sáu canonical local validation rows tách biệt). Hai citation defect đã xác minh (LaneATT arXiv sai trong config và BDD100K DOI sai trong source cũ) và một citation ngoài scope được giữ trong audit trail, không âm thầm sửa/xóa lịch sử nguồn.

Bảy figure evidence có cả PNG/SVG: accuracy-latency Pareto, completion heatmap, published-vs-local, coverage/robustness, legal funnel, calibration ladder và reference coverage. Chúng chỉ được sinh từ artifact hiện có; `manual_metric_entry=false` và `training_or_inference_run=false` trong manifest.

## 12. Checklist chống SOTA/claim overreach

Trước khi dùng từ “tốt nhất”, “vượt trội”, “SOTA” hoặc một kết luận tương đương, phải trả lời **có** cho tất cả mục liên quan:

- [ ] Có source bibliographic/official URL và publication metadata đã kiểm tra.
- [ ] Dataset, split, evaluator, metric definition, backbone, resolution và post-processing tương đương.
- [ ] Local result truy về raw evaluator, config, checkpoint hash, source revision và split hash.
- [ ] Published number và local reproduced number được tách cột/rõ provenance.
- [ ] `PRIMARY`, `REFERENCE`, `DIAGNOSTIC` và `INCOMPLETE` không bị trộn trong ranking/Pareto.
- [ ] Selection chỉ dùng validation; final test không tham gia tuning.
- [ ] Missing metric để `null`/incomplete, không thay bằng 0 hoặc số từ paper.
- [ ] Scenario/subgroup claim có đủ support và raw sample IDs; không suy từ overall F1.
- [ ] Desktop GPU timing, CARLA result và A73 result nằm trong bảng/domain riêng.
- [ ] CULane accuracy không bị suy thành Vietnam legal accuracy, ego-path quality hoặc centimet intrusion accuracy.
- [ ] Agent/machine labels luôn ghi `human_verified=false`; không được gọi là ground truth.
- [ ] Reprojection pixel error không bị gọi là metric ground accuracy.
- [ ] Prototype không bị mô tả như certified/production ADAS.
- [ ] Claim đã được đối chiếu với `Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.md` và `Phân chia/Quân/evidence/CLAIM_TO_EVIDENCE_INDEX.json`.

Nếu checklist không pass, wording phải hạ xuống “trong local validation protocol này”, “candidate”, “diagnostic”, “hypothesis” hoặc “chưa xác minh”.

## 13. Open research gaps và acceptance gate còn lại

Không mục nào dưới đây hàm ý cần thêm architecture/baseline mới; đây là các gap của plan đã duyệt:

1. Giữ canonical raw artifact ngoài checkout; Phase A chỉ tạo index có hash. Copy/package corpus lớn chỉ khi cần handoff offline, không thay nguồn/hash canonical.
2. Chỉ mở lại `QU-04` nếu có reviewer xác nhận taxonomy thị giác/causal; gallery hiện là hậu kiểm định tính, không dùng để tune.
3. Đo A73 timing/thermal và camera-contract trên thiết bị thật trước khi ký Android Balanced; Desktop timing không thay được.
4. Chạy lane geometry ablation/CARLA nếu nghiên cứu yêu cầu, tách simulator result khỏi A73 result.
5. Thay L1 agent diagnostic bằng **hai người duyệt nhãn và adjudicator**; giữ `human_verified=false` cho agent output.
6. Chạy L2 H0/H0-T validation chỉ sau human-approved labels; không mở sealed test để tune.
7. Thu C1-C4 physical evidence: A73/checkerboard/mount, intrinsic holdout, ground control, three remount sessions, measured offsets, drift/recovery/thermal.
8. Phase B ghép track Object và range/uncertainty Depth để nghiệm thu ego-lane relation, cut-in và live risk fusion.

## 14. Các path nội bộ đã xác minh tồn tại

- `docs/assignments/assignment_quan_lane.md`
- `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`
- `docs/research/vietnam_lane_legal_operations.md`
- `docs/research/vietnam_lane_legal_v2.md`
- `configs/lane/lane_legal_pilot_protocol.json`
- `configs/lane/a73_calibration_protocol.json`
- `src/adas_baselines/lane/legal.py`
- `src/adas_baselines/lane/legal_style.py`
- `src/adas_baselines/lane/calibration_quality.py`
- `scripts/evaluate_lane_legal_agreement.py`
- `scripts/evaluate_lane_style.py`
- `scripts/calibrate_a73_camera.py`
- `artifacts/quan/lane_legal/phase_l0_c0_l1_l2_status.json`
- `artifacts/quan/lane_legal/pilot_v1/selection_report.json`
- `artifacts/quan/lane_legal/pilot_v1/independent_agent_annotation_status.json`
- `artifacts/quan/lane_legal/pilot_v1/l1_status.json`
- `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json`
- `.artifacts/lane_legal/workflow_status.json`
- `.artifacts/lane_legal/public_models/public_ensemble_v1_summary.json`
- `.artifacts/lane_legal/accuracy_audit/final_audit_report.json`
- Toàn bộ sáu run notebook và `Phân chia/Quân/notebooks/COMPARE_LANE_MODELS.ipynb`.

Evidence index đã xác nhận claim/hashes; các gap sau vẫn chưa resolved:

- Repo-local copy/package của ba canonical external lane artifacts chưa làm; Phase A chỉ giữ index/hash trỏ tới external source.
- `artifacts/quan/calibration/a73/ground_control/` và các C1-C4 measured artifacts.
- CARLA downstream và A73 runtime/thermal acceptance artifacts; L1 human adjudication và L2 approved-label validation.

## 15. Nguồn handoff chính

- Master assignment: `C:/Users/Admin/Desktop/Phân công/00-Tong-Hop-He-Thong-ADAS.md`.
- Scope cũ của Quân: `docs/assignments/assignment_quan_lane.md`; nếu mâu thuẫn về trạng thái, master assignment mới hơn ưu tiên.
- Legal/calibration plan: `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`.
- Legal operations: `docs/research/vietnam_lane_legal_operations.md`.
- Legal/physical measurement semantics: `docs/research/vietnam_lane_legal_v2.md`.
- Phase status: `artifacts/quan/lane_legal/phase_l0_c0_l1_l2_status.json`.
- Reference census: `Phân chia/Quân/evidence/REFERENCES_MASTER.csv` và `Phân chia/Quân/evidence/REFERENCE_TRACEABILITY.md`.
- Claim/artifact index: `Phân chia/Quân/evidence/CLAIM_TO_EVIDENCE_INDEX.json`.
- Comparability: `Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.md`.
- Figures/provenance: `Phân chia/Quân/evidence/figures/README.md` và `Phân chia/Quân/evidence/figures/figure_manifest.json`.
