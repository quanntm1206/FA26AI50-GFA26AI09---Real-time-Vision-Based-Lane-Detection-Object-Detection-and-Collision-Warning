# Vietnam Lane Legal Public Ensemble Implementation Plan

**Goal:** Replace the existing experimental local lane checkpoints with freshly downloaded, provenance-pinned public checkpoints and run a 50-image failure pilot before changing the 1,000-image machine-provisional release.

**Safety boundary:** The pilot is machine-only. It must never write `human_verified=true`, approved review fields, or expose sealed-test images. The existing provisional manifest remains unchanged until the pilot report passes its promotion criteria.

## Files

- Create `scripts/public_lane_model_registry.py`: pinned repository/checkpoint registry, download verification, SHA-256 receipt.
- Create `scripts/select_lane_failure_pilot.py`: deterministic 50-image low/unresolved selector balanced by split, scene cluster, and failure tier; sealed test excluded.
- Modify `scripts/run_lane_model_predictions.py`: support public CLRNet DLA-34/ResNet-34 and LaneATT ResNet-34 through explicit configs instead of local hard-coded R18 assumptions.
- Create `scripts/run_ufldv2_predictions.py`: official UFLDv2 inference adapter and conversion to the shared prediction JSONL schema.
- Create `scripts/ensemble_lane_public_predictions.py`: multi-model lane clustering, topology checks, consensus tiers, and fail-closed provisional output.
- Create `scripts/render_lane_public_pilot.py`: raw/old/new comparison gallery and summary report.
- Add focused tests under `tests/` for every new registry, selector, adapter decoder, ensemble, topology, sealed-test, and renderer behavior.
- Update `docs/research/vietnam_lane_legal_operations.md` with the public-model pilot commands and provenance rules.

## Task 1: Public model registry and download receipt

1. Add failing tests asserting unique model IDs, pinned 40-character repository revisions, HTTPS sources, SPDX licenses, and rejection of missing/invalid artifacts.
2. Implement registry entries for:
   - `clrnet-dla34-culane`, repository revision `7269e9d1c1c650343b6c7febb8e764be538b1aed`.
   - `ufldv2-r34-culane`, repository revision `c903880678454dfd9b55a63022368db05c00bc6d`.
   - `ufldv2-r34-curvelanes`, same pinned UFLDv2 revision.
   - `laneatt-r34-culane`, repository revision `2f8583ba14eccba05e6779668bc3a38bc751984a`.
3. Download into `E:\Đồ án\checkpoints\lane_public_v2` and clone clean checkouts into `external/lane_public_v2`.
4. Write `.artifacts/lane_legal/public_models/download_receipt.json` containing source URL, repository URL/revision, license, size, and computed SHA-256. Never trust or overwrite the existing checkpoint directories.

## Task 2: Deterministic failure pilot

1. Add a failing test with low/unresolved rows across multiple scene clusters and a sealed-test row.
2. Implement selection of exactly 50 non-test images, prioritizing all available unresolved samples and then low samples, round-robin across scene clusters and train/val.
3. Write `.artifacts/lane_legal/public_models/pilot_manifest.jsonl` and a selection report with source-manifest SHA-256 and tier/split/cluster counts.

## Task 3: Public checkpoint inference adapters

1. Add failing decoder/config tests before changing inference code.
2. Generalize CLRNet loading so model ID selects the matching official config without weakening checkpoint compatibility checks.
3. Generalize LaneATT loading for the official ResNet-34 CULane experiment.
4. Implement UFLDv2 row-anchor decoding for CULane and CurveLanes using repository config values rather than guessed dimensions.
5. Preserve the shared output contract: `image_id`, dimensions, model provenance, and `lanes[{points_px, confidence}]`.
6. Run three-image CUDA smoke inference in the existing `adas-lane-baselines` WSL conda environment before the 50-image pilot.

## Task 4: Four-model ensemble and geometry QC

1. Add failing tests for multi-model matching, minimum unique-model support, lane ordering, vanishing-region direction, road ROI bounds, crossing rejection, and empty predictions.
2. Cluster resampled polylines by normalized distance, allowing at most one lane per model in each cluster.
3. Set tiers:
   - `high`: support from at least three distinct models plus all topology checks.
   - `medium`: support from two distinct models plus all topology checks.
   - `low`: one-model-only or topology-rejected geometry, retained only in the adjudication report.
   - `unresolved`: no valid lane cluster.
4. Do not use the classical/Hough fallback in the public-model pilot.
5. Keep legal attributes `unknown` unless deterministic pixel evidence is available; all markings remain `review_status=pending` and `human_verified=false`.

## Task 5: Pilot gallery and promotion gate

1. Add renderer tests for missing lanes, changed lanes, and metadata labels.
2. Render 50 `raw | old annotation | public ensemble` cards and a contact-sheet index.
3. Report old/new tier counts, frames with geometry, lane count changes, model agreement, topology rejection reasons, runtime, repository revisions, and checkpoint hashes.
4. Promotion criteria:
   - zero sealed-test images;
   - zero fabricated human-review fields;
   - all 50 images processed;
   - fewer unresolved frames than the old annotation;
   - at least 60% of pilot frames achieve two-model-or-better consensus;
   - no validator errors.
5. If the pilot fails, stop without modifying the 1,000-image provisional manifest. If it passes, prepare (but do not silently publish) the full-run command and report.

## Task 6: Verification

Run:

```powershell
python -m compileall -q scripts src
python -m pytest -q tests\test_public_lane_model_registry.py tests\test_select_lane_failure_pilot.py tests\test_run_lane_model_predictions.py tests\test_run_ufldv2_predictions.py tests\test_ensemble_lane_public_predictions.py tests\test_render_lane_public_pilot.py
python -m pytest -q
```

Verify download receipt hashes, clean pinned repositories, pilot row count, split/tier distribution, no test images, gallery image count, and the final pilot promotion decision.
