# Lane Legal Machine-Provisional Design

## Goal

Produce a complete agent-assisted Vietnam Lane Legal dataset candidate without representing machine decisions as human review. The existing human-verified workflow remains fail-closed and unchanged.

## Architecture

1. A deterministic machine screener selects exactly 700 train, 150 validation, and 150 sealed-test frames from the existing 1,500-frame candidate pool. It writes a new manifest with `screening_status=machine_approved` and separate machine provenance; it never edits `screening.csv`.
2. Two independently implemented pretrained lane detectors run over the selected images: CLRNet-R18 is primary and UFLD-R18 is reviewer. Exact repository revisions and checkpoint SHA-256 values are recorded.
3. Model geometry is normalized into the Lane Legal schema. Legal semantics that cannot be inferred safely remain `unknown`; geometry is marked `machine_proposed`, never `approved`.
4. A machine agreement stage matches lanes geometrically, accepts high-agreement geometry into a provisional canonical manifest, and sends disagreements or low-confidence frames to a machine adjudication queue. Deterministic fusion may select the primary geometry but cannot manufacture legal semantics.
5. A separate provisional release validator enforces counts, provenance, geometry validity, agreement coverage, and unresolved-queue policy. Its receipt is explicitly `machine-reviewed/provisional` and cannot satisfy the human release validator.

## Safety Boundaries

- Do not write `human_decision`, `reviewer_id`, `review_status=approved`, or `annotation_status=approved` from machine output.
- Do not expose sealed-test images to training or threshold selection. Inference uses frozen checkpoints and frozen thresholds.
- Preserve the original human screening CSV and human release gate.
- Fail closed on missing checkpoints, repository revision drift, malformed geometry, duplicate IDs, wrong counts, or missing provenance.

## Validation

- Unit tests cover deterministic selection, provenance separation, geometry conversion, agreement/fusion, and release labeling.
- Smoke inference runs both checkpoints on local images with CUDA.
- The full test suite and final provisional validator must pass before a receipt is emitted.

