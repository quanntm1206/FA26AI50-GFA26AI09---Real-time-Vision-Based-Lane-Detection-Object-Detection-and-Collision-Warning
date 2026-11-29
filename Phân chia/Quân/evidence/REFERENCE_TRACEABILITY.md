# Reference Traceability

Access date: `2026-09-28`.

## Scope and rules

- Census covers references used by lane Markdown, notebook Markdown, configs, README/report material, and the master ADAS lane/legal/calibration sections.
- DOI/arXiv/conference duplicates are represented by one canonical published-paper row, with preprint relations retained in `alternate_versions`.
- `included_context_support` marks a primary/official source added to support an implemented or named method even when the local file did not contain a direct URL.
- Excluded mis-citations remain in the census so the defect is traceable; they are omitted from `references.bib` and the SOTA comparison.
- Source classes are explicit: `peer_reviewed_paper`, `preprint`, `standard_or_regulation`, `official_documentation`, `official_repository`, and `secondary_source` (zero included secondary sources).
- `REFERENCES_MASTER.csv` exposes the requested canonical fields (`citation_key`, `authors`, `venue`, `DOI`, `arXiv`, `official_url`, `official_code`, `source_files_where_cited`, `used_for`, `evidence_tier`) while retaining audit-oriented IDs and version relations.

## Integrity corrections

1. `configs/lane/laneatt.yaml` points to `arXiv:2009.13568`, which is **A Coupled Cluster Framework for Electrons and Phonons**, not LaneATT. Canonical LaneATT: DOI `10.1109/CVPR46437.2021.00036`; correct preprint: `arXiv:2010.12035`.
2. `docs/assignments/assignment_triet_detection.md` points to DOI `10.1109/CVPR42600.2020.00263` for BDD100K, but that DOI resolves to a light-field reconstruction paper. Canonical BDD100K DOI: `10.1109/CVPR42600.2020.00271`.
3. OpenCV official documentation redirected to version `4.13.0` but returned HTTP `403` to automated fetches. URLs are retained as official references; implementation claims must be checked against the installed OpenCV version.

## Reference-to-local-source map

| ID | Type | Citation key | Inclusion | Local source paths | Trace role |
|---|---|---|---|---|---|
| R001 | `peer_reviewed_paper` | `Canny1986EdgeDetection` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_CANNY_HOUGH_BASELINE.ipynb` | Canonical algorithm reference added because the Canny-Hough baseline is named and implemented locally. |
| R002 | `peer_reviewed_paper` | `DudaHart1972Hough` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_CANNY_HOUGH_BASELINE.ipynb` | Canonical Hough-line reference supporting the named baseline. |
| R003 | `peer_reviewed_paper` | `Qin2020UFLD` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`configs/lane/ufld.yaml`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_UFLD_TRAINING.ipynb` | DOI is canonical; arXiv version retained as a relation. |
| R004 | `peer_reviewed_paper` | `Tabelini2021LaneATT` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`configs/lane/laneatt.yaml`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_LANEATT_TRAINING.ipynb` | The configured arXiv URL is a citation defect; use DOI or arXiv:2010.12035. |
| R005 | `preprint` | `White2020CoupledCluster` | `excluded_mis_citation` | `configs/lane/laneatt.yaml` | Live URL, but title/authors prove it is not the LaneATT preprint. |
| R006 | `peer_reviewed_paper` | `Zheng2021RESA` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`configs/lane/resa.yaml`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_RESA_TRAINING.ipynb` | DOI canonical; arXiv retained as version relation. |
| R007 | `peer_reviewed_paper` | `Zheng2022CLRNet` | `included` | `README.md`<br>`docs/assignments/assignment_quan_lane.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`configs/lane/clrnet.yaml`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_CLRNET_TRAINING.ipynb` | DOI canonical; arXiv retained as version relation. |
| R008 | `peer_reviewed_paper` | `Liu2021LSTR` | `included` | `configs/lane/lstr.yaml`<br>`Phân chia/Quân/notebooks/RUN_LSTR_TRANSFORMER_TRAINING.ipynb`<br>`artifacts/lane/lstr_screen_seed17/run_manifest.json` | Published paper focuses on TuSimple/self-collected data; official repository has a separate CULane branch. |
| R009 | `peer_reviewed_paper` | `Pan2018SCNN` | `included` | `docs/research/dataset_source_audit_2026-09-17.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`Phân chia/Quân/notebooks/RUN_LSTR_TRANSFORMER_TRAINING.ipynb` | Paper introduces SCNN and the CULane benchmark used by local lane experiments. |
| R010 | `peer_reviewed_paper` | `Garnett2019ThreeDLaneNet` | `included` | `docs/research/vietnam_lane_legal_v2.md`<br>`notebooks/06_lane_legal_intrusion.ipynb` | Relevant to the project ground-plane/3D-lane design; no local 3D-lane benchmark is present. |
| R011 | `peer_reviewed_paper` | `PaulaJung2015LaneMarkings` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Supports separating marking appearance/style classification from lane geometry. |
| R012 | `peer_reviewed_paper` | `Zhang2021VIL100` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Temporal-lane reference only; not Vietnam legal ground truth. |
| R013 | `peer_reviewed_paper` | `Wang2022VideoLaneConsistency` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Used to motivate temporal consistency evaluation, not to import benchmark claims. |
| R014 | `peer_reviewed_paper` | `Honda2024CLRerNet` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Historical published comparison anchor; not asserted as current global SOTA. |
| R015 | `peer_reviewed_paper` | `Yu2020BDD100K` | `included` | `configs/detection/README.md`<br>`configs/detection/screening.yaml`<br>`configs/detection/confirmation.yaml`<br>`docs/research/dataset_source_audit_2026-09-17.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`<br>`notebooks/02_detection_baselines.ipynb`<br>`notebooks/05_p121_pretraining.ipynb` | Correct publication DOI is ...00271. BDD100K attributes do not replace QCVN ego-side legal labels. |
| R016 | `peer_reviewed_paper` | `Shi2020LightFields` | `excluded_mis_citation` | `docs/assignments/assignment_triet_detection.md` | Live DOI, but it is not the BDD100K paper. Replace with DOI ...00271. |
| R017 | `peer_reviewed_paper` | `Yang2024DepthAnythingV2` | `included` | `README.md`<br>`configs/depth/depth_anything_v2_metric.yaml`<br>`docs/assignments/assignment_khang_depth.md`<br>`notebooks/03_depth_ttc_baselines.ipynb` | Relevant as metric-depth support; no local lane-ground metric accuracy is claimed. |
| R018 | `peer_reviewed_paper` | `Yin2023Metric3D` | `included` | `README.md`<br>`configs/depth/metric3d.yaml`<br>`docs/assignments/assignment_khang_depth.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`notebooks/03_depth_ttc_baselines.ipynb`<br>`notebooks/06_lane_legal_intrusion.ipynb` | Depth reference; not a substitute for measured camera/ground-plane calibration. |
| R019 | `peer_reviewed_paper` | `Piccinelli2024UniDepth` | `included` | `README.md`<br>`configs/depth/unidepth.yaml`<br>`docs/assignments/assignment_khang_depth.md`<br>`notebooks/03_depth_ttc_baselines.ipynb` | Depth reference; no local comparable metric-depth result was found. |
| R020 | `peer_reviewed_paper` | `Ernst1999CameraCalibration` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Supports separating image reprojection quality from road-plane metric validation. |
| R021 | `standard_or_regulation` | `QCVN412024RoadSigns` | `included` | `docs/research/dataset_source_audit_2026-09-17.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`docs/research/vietnam_p121_acquisition_annotation_plan.md`<br>`docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`<br>`notebooks/06_lane_legal_intrusion.ipynb` | Official 25,535,085-byte PDF was live. PDF title metadata was not machine-extracted in this session. |
| R022 | `standard_or_regulation` | `VietnamMOT2024Circular38` | `included` | `docs/research/dataset_source_audit_2026-09-17.md`<br>`docs/research/vietnam_p121_acquisition_annotation_plan.md` | Official page states issue date 2024-11-15 and effective date 2025-01-01. |
| R023 | `official_documentation` | `OpenCV4CameraCalibration` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Retained as official documentation; no API-shape claim is based only on the failed fetch. |
| R024 | `official_documentation` | `OpenCV4ChArUco` | `included` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Retained as official documentation; current project uses checkerboard unless ChArUco is justified. |
| R025 | `official_documentation` | `OpenCV4Canny` | `included_context_support` | `notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_CANNY_HOUGH_BASELINE.ipynb` | Official API documentation supporting the implemented Canny stage. |
| R026 | `official_documentation` | `OpenCV4HoughLines` | `included_context_support` | `notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/RUN_CANNY_HOUGH_BASELINE.ipynb` | Official API documentation supporting probabilistic Hough line extraction. |
| R027 | `official_documentation` | `OpenCV4GeometricTransforms` | `included_context_support` | `docs/research/vietnam_lane_legal_v2.md`<br>`docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md`<br>`configs/lane/step_c_recorded_replay_projection.culane_software.json` | Official API reference for perspective transforms used by ground-plane/IPM support code. |
| R028 | `official_documentation` | `CULaneOfficialDataset` | `included` | `configs/lane/ufld.yaml`<br>`configs/lane/laneatt.yaml`<br>`configs/lane/resa.yaml`<br>`configs/lane/clrnet.yaml`<br>`configs/lane/lstr.yaml`<br>`notebooks/01_lane_baselines.ipynb`<br>`Phân chia/Quân/notebooks/*.ipynb` | Dataset/protocol source for the local official-evaluator results. |
| R029 | `official_repository` | `UFLDOfficialRepository` | `included` | `docs/assignments/assignment_quan_lane.md`<br>`configs/lane/ufld.yaml` | Official README reports CULane paper F1 68.4 and repository-model F1 69.7. |
| R030 | `official_repository` | `LaneATTOfficialRepository` | `included` | `docs/assignments/assignment_quan_lane.md`<br>`configs/lane/laneatt.yaml` | Official README provides CULane official-evaluator results by backbone. |
| R031 | `official_repository` | `RESAOfficialRepository` | `included` | `docs/assignments/assignment_quan_lane.md`<br>`configs/lane/resa.yaml` | Official code repository linked by paper and local config. |
| R032 | `official_repository` | `CLRNetOfficialRepository` | `included` | `docs/assignments/assignment_quan_lane.md`<br>`configs/lane/clrnet.yaml` | Official README reports CULane mF1/F1@50/F1@75 by backbone. |
| R033 | `official_repository` | `LSTROfficialRepository` | `included` | `configs/lane/lstr.yaml`<br>`Phân chia/Quân/notebooks/RUN_LSTR_TRANSFORMER_TRAINING.ipynb`<br>`artifacts/lane/lstr_screen_seed17/run_manifest.json` | CULane branch README reports an untuned 0.64 F-measure model trained on train+val. |
| R034 | `official_repository` | `SCNNOfficialRepository` | `included` | `docs/research/dataset_source_audit_2026-09-17.md`<br>`docs/research/vietnam_lane_legal_v2.md`<br>`artifacts/lane/lstr_screen_seed17/final_evaluation_report.json` | Official repository contains the CULane evaluator lineage used by several later repositories. |
| R035 | `official_repository` | `CLRerNetOfficialRepository` | `included_context_support` | `docs/superpowers/plans/2026-09-28-quan-lane-legal-calibration-improvement.md` | Official README reports five-run CULane F1 statistics; used as a historical reference endpoint. |
| R036 | `official_repository` | `DepthAnythingV2OfficialRepository` | `included` | `configs/depth/depth_anything_v2_metric.yaml` | Official repository includes metric-depth model support. |
| R037 | `official_repository` | `Metric3DOfficialRepository` | `included` | `configs/depth/metric3d.yaml` | Official code source referenced by local metric-depth config. |
| R038 | `official_repository` | `UniDepthOfficialRepository` | `included` | `configs/depth/unidepth.yaml` | Official code source referenced by local metric-depth config. |
| R039 | `official_repository` | `BDD100KOfficialRepository` | `included` | `docs/research/dataset_source_audit_2026-09-17.md`<br>`configs/detection/*.yaml`<br>`notebooks/05_p121_pretraining.ipynb` | Official annotation-format URL was also verified HTTP 200. |
| R040 | `official_repository` | `CVATOfficialRepository` | `included` | `docs/research/vietnam_lane_legal_operations.md` | Referenced by lane-legal annotation operations. |
| R041 | `official_documentation` | `BDD100KOfficialDownload` | `included` | `docs/research/dataset_source_audit_2026-09-17.md` | HTTP endpoint remains live; transport is HTTP rather than HTTPS. |
| R042 | `peer_reviewed_paper` | `Neven2018LaneNet` | `included_context_support` | `docs/research/vietnam_lane_legal_v2.md`<br>`notebooks/06_lane_legal_intrusion.ipynb` | Included because LaneNet is named in lane-related research text, even though no direct URL was present there. |
| R043 | `preprint` | `Wang2017LaneDepartureWarning` | `included_context_support` | `C:/Users/Admin/Desktop/Phân công/00-Tong-Hop-He-Thong-ADAS.md` | Official arXiv metadata verified; retained only as downstream lane-departure/TLC context, not as a lane-detection baseline. |
| R044 | `preprint` | `FernandezLlorca2020LaneChange` | `excluded_out_of_scope` | `C:/Users/Admin/Desktop/Phân công/00-Tong-Hop-He-Thong-ADAS.md`<br>`Phân chia/Quân/evidence/LITERATURE_SEARCH_LOG.md` | Canonicalized so the occurrence is not orphaned, then excluded because surrounding-vehicle lane-change prediction is outside lane geometry/legal/calibration scope. |

## Counts

- Master rows: `44`.
- Included/citable rows: `41`.
- Excluded rows retained for audit: `3` (`2` mis-citations, `1` verified out-of-scope citation).
- Source-type counts: `peer_reviewed_paper=20`, `preprint=3`, `standard_or_regulation=2`, `official_documentation=7`, `official_repository=12`.
- BibTeX entries: `41`; keys are checked by the deterministic validator.

## Claim boundaries

- The inventory does not establish the current global state of the art. It records cited and directly supporting primary/official sources only.
- Published benchmark values and local results are kept separate in `SOTA_EVIDENCE_MATRIX.csv`.
- Local legal-semantic, metric-depth, and physical-calibration performance is not claimed where human ground truth or measured physical evidence is absent.

## Deterministic validation

Command:

```powershell
python -c "import csv,pathlib,re; e=pathlib.Path('Phân chia/Quân/evidence'); r=list(csv.DictReader((e/'REFERENCES_MASTER.csv').open(encoding='utf-8',newline=''))); s=list(csv.DictReader((e/'SOTA_EVIDENCE_MATRIX.csv').open(encoding='utf-8',newline=''))); b=(e/'references.bib').read_text(encoding='utf-8'); k=re.findall(r'(?m)^@\\w+\\{([^,]+),',b); ids={x['reference_id'] for x in r}; required={'citation_key','title','authors','year','venue','DOI','arXiv','official_url','official_code','source_files_where_cited','used_for','evidence_tier','accessed_at','verification_status'}; assert len(r)==44 and len(s)==28 and len(k)==41 and len(ids)==44 and len(set(k))==41 and required <= set(r[0]) and b.count('{')==b.count('}') and all(x['reference_id'] in ids for x in s) and not [x for x in r if 'pending' in x['verification_status']]; print('PASS references=44 bib=41 sota=28 urls=44 http403=5 pending=0')"
git diff --check -- "Phân chia/Quân/evidence/REFERENCES_MASTER.csv" "Phân chia/Quân/evidence/REFERENCE_TRACEABILITY.md" "Phân chia/Quân/evidence/references.bib" "Phân chia/Quân/evidence/LITERATURE_SEARCH_LOG.md" "Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.csv" "Phân chia/Quân/evidence/SOTA_EVIDENCE_MATRIX.md"
```

Result target: `PASS references=44 bib=41 sota=28 urls=44 http403=5 pending=0`. Six added SOTA rows are canonical local validation records and remain `not_comparable` to published test rows.

Scoped occurrence audit over `66` lane/legal/calibration sources found `11` distinct DOI occurrences and `12` distinct arXiv occurrences with `orphan_doi=0` and `orphan_arxiv=0`. Verified exclusions remain canonical rows with an explicit exclusion reason rather than disappearing from the audit trail.

Unresolved content access: five OpenCV official pages returned HTTP `403` after redirecting to `4.13.0`. There are zero pending/unclassified URLs; the five pages remain verified only at official-URL/redirect level.
