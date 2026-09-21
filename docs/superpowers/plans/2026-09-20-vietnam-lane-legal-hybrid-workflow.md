# Vietnam Lane Legal Hybrid Workflow Implementation Plan

**Goal:** Complete the automation around the human-in-the-loop Vietnam Lane Legal dataset workflow without allowing AI-generated decisions to count as human approval.

**Architecture:** Keep the existing candidate, screening, CVAT packaging, conversion, and validation scripts. Add narrowly scoped tools for CVAT lifecycle operations, safe pending-only pre-annotations, independent-annotation agreement measurement, and a release gate that combines dataset validation with QA evidence.

## Files

- Modify `pyproject.toml`: add a pinned optional CVAT SDK dependency.
- Modify `scripts/prepare_cvat_lane_legal.py`: emit a machine-readable CVAT label schema and task metadata.
- Add `scripts/cvat_lane_legal_sync.py`: create, inspect, import, and export CVAT tasks through the official SDK.
- Add `scripts/preannotate_lane_legal.py`: convert generic lane predictions to CVAT XML while forcing legal attributes to `unknown` and review status to `pending`.
- Add `scripts/evaluate_lane_legal_agreement.py`: compare independent canonical annotations, measure semantic agreement and normalized polyline disagreement, and write an adjudication queue.
- Add `scripts/validate_lane_legal_release.py`: combine canonical validation and agreement reports into a fail-closed release receipt.
- Add focused tests for every new behavior.
- Add `docs/research/vietnam_lane_legal_operations.md`: operator workflow and human gates.

## Task 1: CVAT Package Contract

1. Add a failing test asserting that package generation writes `cvat_labels.json` and records it in `task_index.json`.
2. Define the exact `lane_marking`, `lane_marking_polygon`, `lane_near_edge`, and `lane_far_edge` label/attribute schema.
3. Run the focused test and preserve existing package behavior.

## Task 2: Safe Pre-annotation

1. Add failing tests for generic prediction JSONL to CVAT XML conversion.
2. Require image IDs to exist in the approved candidate manifest.
3. Force `color`, `style`, `multiplicity`, `ego_relation`, and `direction_role` to `unknown`; force `review_status=pending`.
4. Reject unsafe paths, duplicate image IDs, malformed points, and out-of-bounds coordinates.

## Task 3: Agreement QA

1. Add failing tests for independent reviewer enforcement, perfect agreement, semantic disagreement, geometry disagreement, and unmatched markings.
2. Match markings by `ego_relation` and minimum resampled polyline distance.
3. Compute per-field Cohen's kappa and normalized polyline disagreement.
4. Emit pass/fail thresholds plus a machine-readable adjudication queue.

## Task 4: CVAT Lifecycle Integration

1. Add tests around argument validation and SDK import failure without requiring a live server.
2. Use the official `cvat-sdk` API for task creation, annotation import, inspection, and CVAT XML export.
3. Read tokens from `CVAT_ACCESS_TOKEN`; never accept or print them in reports.
4. Support dry-run plans before any remote mutation.

## Task 5: Release Gate

1. Add failing tests for missing/failed agreement reports and valid release evidence.
2. Reuse `validate_lane_legal_dataset` instead of duplicating canonical checks.
3. Require distinct annotator IDs, passing thresholds, exact target counts, and no unresolved conflicts.
4. Write a deterministic JSON receipt and return nonzero on failure.

## Task 6: Documentation And Verification

1. Document the screening, pilot, annotation, review, adjudication, and release commands.
2. Run all lane-legal tests.
3. Run the complete test suite.
4. Run the workflow status against the current 1,500-candidate pool and record the human gate without changing screening decisions.

