# SOTA Evidence Matrix

Access date: `2026-09-28`.

## Interpretation

- This is a bounded evidence-positioning matrix, **not** a claim that the listed method is the current global state of the art.
- `direct`: same named dataset/split and metric/evaluator family; model capacity, training recipe, seed count, and implementation can still differ.
- `partial`: task/dataset overlap exists, but protocol or training data prevents an apples-to-apples result claim.
- `not_comparable`: task/domain/metric differs or required local evidence is absent.
- Published/repository-reported values are never merged with local results. `evidence_origin` records the boundary.
- The CSV records task, dataset, evaluation protocol, backbone, input-resolution availability, single-frame/temporal mode, published/local metric fields, checkpoint/code availability, comparability reason and evidence tier. Unknown values are explicit rather than inferred.

## Quantitative lane-detection anchors

| System | Evidence origin | Dataset / metric | Reported value | Comparison | Evidence |
|---|---|---|---:|---|---|
| UFLD ResNet-18 (paper value reported by official repo) | `published_reference` | CULane test; official F1 at IoU 0.5 / F1 (%) | 68.4 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R029` |
| SCNN | `published_reference` | CULane; IoU 0.5 evaluation / F1 (%) | 71.6 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R009` |
| RESA ResNet-34 + RESA | `published_reference` | CULane; IoU 0.5 evaluation / F1 (%) | 74.5 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R006` |
| LaneATT ResNet-18 | `published_reference` | CULane test; official implementation / F1 (%) | 75.13 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R030` |
| CLRNet ResNet-18 | `published_reference` | CULane test / F1@50 (%) | 79.58 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R032` |
| CLRNet DLA-34 | `published_reference` | CULane test / F1@50 (%) | 80.47 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R032` |
| CLRerNet DLA-34 | `published_reference` | CULane test / F1 (%) | 81.12 +/- 0.04 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R035` |
| LSTR CULane branch baseline | `published_reference` | CULane; official branch README / F-measure | 0.64 | `partial` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R033` |
| Local LSTR validation checkpoint 83325 | `local_evidence` | CULane validation; official evaluator / F1 | 0.618041 | `not_comparable` | `artifacts/lane/lstr_screen_seed17/evaluation/val_83325/summary.json` + `R008` |
| Local LSTR frozen checkpoint 83325 | `local_evidence` | CULane official test; official evaluator / F1 | 0.525561 | `direct` | `artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` + `R008` |

The local frozen LSTR test result is `F1=0.525561` on the official CULane test evaluator. It is below every historical CULane reference value transcribed here (`0.64` to `81.12%`), but causal conclusions are not valid because training budgets, backbones, revisions, and seed protocols differ. Validation `F1=0.618041` is checkpoint-selection evidence and is not compared with test values.

## Canonical local validation screening

Các row dưới đây được lấy từ frozen external comparison bundle, không từ paper. Chúng so sánh được với nhau trong local validation protocol, nhưng được gắn `not_comparable` với published test-set rows.

| Local system | Split/protocol | Local F1 | Coverage | Evidence tier |
|---|---|---:|---:|---|
| Canny-ROI-Hough | CULane validation, official evaluator, seed 17 | 0.121399 | 9,675/9,675 | `local_reproduced` |
| UFLD-R18 | CULane validation, official evaluator, seed 17 | 0.739896 | 9,675/9,675 | `local_reproduced` |
| LaneATT-R18 | CULane validation, official evaluator, seed 17 | 0.759616 | 9,675/9,675 | `local_reproduced` |
| RESA-R50 | CULane validation, official evaluator, seed 17 | 0.781383 | 9,675/9,675 | `local_reproduced` |
| CLRNet-R18 | CULane validation, official evaluator, seed 17 | 0.805592 | 9,675/9,675 | `local_reproduced` |
| LSTR Transformer | CULane validation, official evaluator, seed 17 | 0.594667 | 9,675/9,675 | `local_reproduced` |

Checkpoint/config/raw-evaluator paths và hashes không lặp lại trong bảng Markdown; chúng nằm trong `BASELINE_STATUS_MATRIX.csv` và `CLAIM_TO_EVIDENCE_INDEX.json`.

## Non-comparable evidence tracks

| Track | Reference/system | Local status | Why no quantitative position is claimed |
|---|---|---|---|
| Lane-marking semantics | Road lane-marking classification reference (`R011`) | `artifacts/quan/lane_legal/pilot_v1/annotator_a_report.json` | Local annotations are agent-reviewed and not human ground truth; paper dataset/protocol is different. |
| Temporal lane | VIL-100 baseline (`R012`) | `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json` | Local evaluator has zero human-approved validation markings and targets solid/dashed semantics, not VIL-100 instance lanes. |
| Temporal lane | Deep temporal and geometry consistency (`R013`) | `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json` | Different task and no local evaluated markings. |
| Lane-marking semantics | Local H0/H0-T evaluator (`R011`) | `artifacts/quan/lane_legal/l2_h0_software_20260928/evaluation_report.json` | Report status is incomplete with blocker no human-approved val markings; no accuracy/F1 exists. |
| 3D lane / ground plane | 3D-LaneNet (`R010`) | `configs/lane/step_c_recorded_replay_projection.culane_software.json` | Local projection fixture is software-only and explicitly not measured calibration or metric-accuracy evidence. |
| Metric depth support | Depth Anything V2 metric models (`R017`) | `configs/depth/depth_anything_v2_metric.yaml` | A config/reference exists, but no local metric-depth benchmark artifact was found in the lane evidence scope. |
| Metric depth support | Metric3D (`R018`) | `configs/depth/metric3d.yaml` | No local ground-plane metric-depth result or physical ground-control benchmark is present. |
| Metric depth support | UniDepth (`R019`) | `configs/depth/unidepth.yaml` | No local comparable metric-depth result was found. |
| Physical calibration | Camera calibration for lane and obstacle detection (`R020`) | `configs/lane/a73_calibration_protocol.json` | Local evidence is a software protocol; no measured A73 intrinsic/extrinsic or ground-control result exists. |
| Lane legal semantics | QCVN 41:2024/BGTVT rule source (`R021`) | `artifacts/quan/lane_legal/pilot_v1/selection_report.json` | A regulation defines semantics/rules, not model performance; local pilot is not human-approved legal-accuracy evidence. |
| BDD100K support | BDD100K dataset/taxonomy (`R015`) | `configs/detection/confirmation.yaml` | BDD100K supports diversity/pretraining, but lacks project-specific ego-side/QCVN legal labels. |
| Lane departure warning | Personalized driver model (`R043`) | unavailable | Paper evaluates driver-specific temporal warning/TLC behavior; local lane package has no matched driver dataset or false-warning protocol. |

## Defensible positioning

1. **2D CULane lane detection:** local LSTR has a reproducible, frozen, official-evaluator test result, so metric-level comparison to historical CULane F1 references is possible. It is not a controlled reproduction of those methods.
2. **Solid/dashed and legal semantics:** local tooling/data preparation exists, but the current evaluator reports `evaluated_markings=0`; no F1, accuracy, calibration, or temporal-stability claim is valid.
3. **Temporal lane:** VIL-100 and temporal/geometry-consistency papers justify evaluating temporal behavior, but their tasks and datasets are not interchangeable with Vietnam legal-marking classification.
4. **3D/ground-plane and metric depth:** cited models support architecture choices, but local software projection fixtures/configs are not measured metric evidence.
5. **Physical calibration:** protocol/tooling does not establish centimeter accuracy. A measured A73 profile, repeated mount sessions, and physical ground-control errors are still required.
6. **Current SOTA:** unresolved by design. No live, exhaustive 2026 leaderboard/systematic-review search was performed, so no current-SOTA statement is made.

## Local evidence limitations

- LSTR: single seed; no multi-seed uncertainty; final checkpoint rather than a validation sweep; test used once after freeze.
- CULane `crossroad`: local report marks it N/A because the official scenario annotations are empty (`tp=fp=fn=0`).
- Lane legal: agent reviews are explicitly not human ground truth.
- Calibration: software-complete protocol only; no physical A73 measurements in the scoped evidence.
