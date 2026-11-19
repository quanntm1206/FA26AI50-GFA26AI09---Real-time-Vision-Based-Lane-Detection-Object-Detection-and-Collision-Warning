# Artifact Audit Notes

Audit date: 2026-09-28. Read-only evidence audit: no notebook, model, checkpoint, prediction, evaluator, training, or inference job was executed or modified.

## Canonical versus repo-local state

- Canonical evidence bundle: `E:/FA26AI71_Quan/artifacts/lane/comparison/validation_review1/`.
- All six seed-17 validation runs have `evidence_pass=true`, coverage `9,675`, official evaluator output, checkpoint/config provenance where applicable, and standardized RTX 5060 Ti runtime evidence.
- CLRNet-R18 and LaneATT-R18 also have seeds `17/29/43`; `completion_audit.json` is `PASS` and all per-run checks pass.
- The canonical bundle is outside this checkout. Therefore model evidence is `local_reproduced`, while repo-local portability remains incomplete.
- Stored notebooks contain no executed cell output; they are orchestration/protocol documents, not run evidence.

## Primary classification

- Six baselines: `local_reproduced=6`, `diagnostic=0`, `incomplete=0`, `official_reference=0`, `blocked=0` for canonical validation evidence.
- Repo-local public-checkpoint outputs for UFLD/LaneATT/CLRNet remain diagnostic and are excluded from primary ranking.
- An older repo-local LSTR test run remains supplementary historical evidence; the canonical full-coverage validation run is the comparison source.
- Scenario metrics are unavailable on the official validation split and must not be synthesized.
- No standardized A73 runtime exists.
- All agent legal annotations remain `human_verified=false`.

## Canonical integrity checks

- `lane_model_comparison.json` SHA-256: `5aeac189ca71fe2bf068157af92ecb143c769ae709e5414b545d815db5da6fa5`.
- Six raw evaluator outputs, five neural checkpoints, six runtime sources and available configs were checked on disk; all recorded hashes matched.
- `completion_audit.json` reports `status="PASS"`, six confirmation runs, three seeds per confirmed model and validation-only selection.
- Final recursive claim-index audit checked `50` path/SHA-256 pairs with `missing=0` and `mismatch=0`.
- RESA config provenance was resolved by SHA-256 to `E:/FA26AI71_Quan/artifacts/lane/resa/resa_r50_seed17/config/resa_culane.py`; the claim index no longer carries a hash without a path.

## Interpretation controls

- Validation screening is not final-test SOTA evidence.
- Desktop RTX 5060 Ti runtime is not Samsung A73 runtime.
- Published/official checkpoint metrics are not represented as local results.
- Missing scenario/physical metrics stay unavailable; they are not encoded as zero.
- Canonical completeness and portable release-bundle completeness are separate fields in `BASELINE_STATUS_MATRIX.csv`.
