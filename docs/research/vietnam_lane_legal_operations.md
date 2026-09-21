# Vietnam Lane Legal hybrid operations

This workflow keeps every machine-generated annotation in `pending` state and requires named human reviewers before any frame can enter the canonical dataset.

## 1. Environment

```powershell
$env:ADAS_DATA_ROOT = 'E:\Đồ án\data'
python -m pip install -e '.[cvat]'
```

CVAT can be self-hosted from the official repository at <https://github.com/cvat-ai/cvat>. Keep the CVAT deployment outside the dataset directories. Store the personal access token only in the process environment:

```powershell
$env:CVAT_HOST = 'http://localhost:8080'
$env:CVAT_ACCESS_TOKEN = '<token>'
```

Never write the token into a report, notebook, manifest, or shell script.

### Local CVAT deployment

The pinned local deployment lives in `external/tools/cvat` and uses the official `v2.76.0` tag:

```powershell
git clone --branch v2.76.0 --depth 1 https://github.com/cvat-ai/cvat external/tools/cvat
git -C external/tools/cvat config core.longpaths true
Push-Location external/tools/cvat
docker compose up -d
docker compose ps
Pop-Location
```

The official compose router expects the `localhost` host name. Check the running API with:

```powershell
curl.exe --fail --silent --show-error http://localhost:8080/api/server/about
```

Create the first administrator interactively so no permanent password is stored in repository files or shell history:

```powershell
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

After logging in at `http://localhost:8080`, create a personal access token and expose it only for the current PowerShell process as `CVAT_ACCESS_TOKEN`.

## 2. Human screening gate

The current pool is:

```text
E:\Đồ án\data\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening
```

Human reviewers screen every row in `screening.csv`. Approved rows require `human_decision=approved` and a `reviewer_id`; rejected rows additionally require `rejection_reason`. Agent suggestions may be written to a separate file, but they must never populate the authoritative decision columns. Blank or `pending` rows are never included in the approved manifest.

Finalize only after the CSV contains exactly 700 train, 150 validation, and 150 test approvals:

```powershell
python scripts/screen_lane_legal_candidates.py finalize `
  --manifest "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening\candidate_pool_manifest.jsonl" `
  --screening-csv "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening\screening.csv" `
  --output "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\approved_manifest_v2.jsonl" `
  --train 700 --val 150 --test 150
```

The command fails if an approved/rejected decision lacks its required human evidence, approved counts differ, or approved scene clusters cross splits.

## 3. CVAT packages

```powershell
python scripts/prepare_cvat_lane_legal.py `
  --manifest "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\approved_manifest_v2.jsonl" `
  --data-root "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening" `
  --output-root "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\cvat_packages_v2" `
  --seed 20260920 `
  --train-review-ratio 0.2
```

The package contains `cvat_labels.json`, primary tasks, independent-review tasks, and a separate sealed-test directory.

Preview remote task creation without changing CVAT:

```powershell
python scripts/cvat_lane_legal_sync.py create `
  --package-root "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\cvat_packages_v2" `
  --report artifacts/lane_legal/cvat_create_plan.json
```

Create public tasks only:

```powershell
python scripts/cvat_lane_legal_sync.py create `
  --package-root "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\cvat_packages_v2" `
  --execute `
  --report artifacts/lane_legal/cvat_created_public.json
```

Do not pass `--include-sealed-test` until model/config selection is frozen and the evaluation owner explicitly opens the test split.

## 4. Optional model pre-annotation

Model predictions use JSONL:

```json
{"image_id":"lane-legal-v2-train-0001","lanes":[{"points_px":[[412,719],[430,500],[451,310]],"confidence":0.91}]}
```

Convert predictions to CVAT XML:

```powershell
python scripts/preannotate_lane_legal.py `
  --predictions artifacts/lane_legal/clrnet_predictions.jsonl `
  --candidate-manifest "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\approved_manifest_v2.jsonl" `
  --output artifacts/lane_legal/clrnet_pending.xml `
  --model-id clrnet-r18-local
```

The converter forces all legal semantics to `unknown`, `ego_relation=other`, `ego_side=false`, and `review_status=pending`. It refuses unscreened frames and out-of-bounds geometry.

Import into a CVAT task:

```powershell
python scripts/cvat_lane_legal_sync.py import `
  --task-id <task-id> `
  --annotations artifacts/lane_legal/clrnet_pending.xml `
  --report artifacts/lane_legal/cvat_import.json
```

## 5. Independent annotation QA

Export primary and review tasks as `CVAT for images 1.1`, extract their XML files, and convert each independently:

```powershell
python scripts/convert_cvat_lane_legal.py --xml primary.xml --candidate-manifest approved_manifest_v2.jsonl --output primary.jsonl --report primary-convert.json
python scripts/convert_cvat_lane_legal.py --xml review.xml --candidate-manifest approved_manifest_v2.jsonl --output review.jsonl --report review-convert.json
```

Measure agreement:

```powershell
python scripts/evaluate_lane_legal_agreement.py `
  --primary primary.jsonl `
  --review review.jsonl `
  --primary-id <human-primary-id> `
  --reviewer-id <different-human-reviewer-id> `
  --report agreement.json
```

The default gates are Cohen's kappa at least 0.80 for every semantic field, mean normalized polyline disagreement at most 1%, no unmatched boundary groups, and an empty adjudication queue.

## 6. Final release gate

After adjudication, export the approved canonical manifest and run:

```powershell
python scripts/validate_lane_legal_release.py `
  --manifest lane_legal_canonical.jsonl `
  --data-root <canonical-data-root> `
  --agreement-report train-agreement.json `
  --agreement-report val-agreement.json `
  --agreement-report test-agreement.json `
  --report artifacts/lane_legal/release_receipt.json
```

The release fails unless canonical validation passes, approved counts are exactly 700/150/150, unique independently reviewed coverage is at least 140/150/150, annotators are distinct, and every adjudication queue is empty.

## 7. Machine-only provisional workflow

This workflow is separate from Sections 2-6. It never changes `screening.csv`, never writes a human reviewer ID, and cannot satisfy the human release validator.

Select the deterministic 700/150/150 provisional pool:

```powershell
$candidateRoot = "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening"
$provisionalRoot = "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\machine_provisional_v1"

python scripts/machine_screen_lane_legal.py `
  --manifest "$candidateRoot\candidate_pool_manifest.jsonl" `
  --output "$provisionalRoot\selected_manifest.jsonl" `
  --report .artifacts/lane_legal/machine_screening_report.json `
  --agent-id codex-quality-rank-v1
```

The local WSL inference environment used for this release contains Python 3.12, `torch==2.11.0+cu128`, and `torchvision==0.26.0+cu128`. The GPU smoke check must report CUDA available before inference. Model repositories are pinned to:

- CLRNet: `7269e9d1c1c650343b6c7febb8e764be538b1aed`
- UFLD: `353df107756b8c03c22c27201e33fc63d84ecfe6`
- LaneATT audit: `2f8583ba14eccba05e6779668bc3a38bc751984a`

Run `scripts/run_lane_model_predictions.py` inside that WSL environment for CLRNet and UFLD. The runner verifies the Git revision and checkpoint hash before inference. LaneATT is an optional third-model audit; it is not part of canonical fusion because its frozen-checkpoint coverage was lower on this pool.

Fuse the two independent prediction files and emit both the complete provisional manifest and the safer training-eligible subset:

```powershell
python scripts/fuse_lane_machine_annotations.py `
  --manifest "$provisionalRoot\selected_manifest.jsonl" `
  --primary "$provisionalRoot\clrnet_predictions.jsonl" `
  --review "$provisionalRoot\ufld_predictions.jsonl" `
  --data-root $candidateRoot `
  --output "$provisionalRoot\lane_legal_machine_provisional.jsonl" `
  --eligible-output "$provisionalRoot\lane_legal_machine_training_eligible.jsonl" `
  --report .artifacts/lane_legal/machine_fusion_report.json
```

Validate the complete provisional artifact:

```powershell
python scripts/validate_lane_machine_provisional.py `
  --manifest "$provisionalRoot\lane_legal_machine_provisional.jsonl" `
  --data-root $candidateRoot `
  --report .artifacts/lane_legal/machine_provisional_release_receipt.json
```

Quality tiers are part of every row:

- `high`: two models agree within the strict geometry threshold.
- `medium`: model-derived geometry exists but is not strict dual-model agreement.
- `low`: classical color/Hough fallback only; exclude from training by default.
- `unresolved`: no usable geometry; exclude from training.

Only rows with `machine_annotation.training_eligible=true` belong in the default machine-assisted training subset. All machine markings retain `review_status=pending`, and legal semantics use `unknown` whenever pixel heuristics cannot support a value.

## 6. Public-model failure recovery

Use this path only for `low` and `unresolved` non-test rows. It does not overwrite the canonical 1,000-row manifest, does not use experimental local checkpoints, and never converts machine output into human approval.

Pinned public checkpoints:

- CLRNet DLA-34 CULane at repository revision `7269e9d1c1c650343b6c7febb8e764be538b1aed`.
- UFLDv2 ResNet-34 CULane and CurveLanes at revision `c903880678454dfd9b55a63022368db05c00bc6d`.
- LaneATT ResNet-34 CULane at revision `2f8583ba14eccba05e6779668bc3a38bc751984a`.

Download and hash all checkpoints:

```powershell
python scripts\public_lane_model_registry.py `
  --download-root 'E:\Đồ án\checkpoints\lane_public_v2\downloads' `
  --checkpoint-root 'E:\Đồ án\checkpoints\lane_public_v2' `
  --repository-root external\lane_public_v2 `
  --receipt .artifacts\lane_legal\public_models\download_receipt.json
```

The 50-image gate is selected deterministically with `scripts/select_lane_failure_pilot.py`. Run inference in the WSL `adas-lane-baselines` CUDA environment. The public pilot uses permissive candidate thresholds (`0.05` for CLRNet and `0.20` for LaneATT); final acceptance still requires agreement from at least two distinct models plus topology checks.

Fuse the four prediction files without a classical/Hough fallback:

```powershell
python -m scripts.ensemble_lane_public_predictions `
  --manifest .artifacts\lane_legal\public_models\pilot_manifest.jsonl `
  --prediction .artifacts\lane_legal\public_models\pilot_clrnet.jsonl `
  --prediction .artifacts\lane_legal\public_models\pilot_ufldv2_culane.jsonl `
  --prediction .artifacts\lane_legal\public_models\pilot_ufldv2_curvelanes.jsonl `
  --prediction .artifacts\lane_legal\public_models\pilot_laneatt.jsonl `
  --output .artifacts\lane_legal\public_models\pilot_public_ensemble.jsonl `
  --report .artifacts\lane_legal\public_models\pilot_public_ensemble_report.json
```

Render `raw | old | public ensemble` comparisons and evaluate the promotion gate:

```powershell
python -m scripts.render_lane_public_pilot `
  --old-manifest .artifacts\lane_legal\public_models\pilot_manifest.jsonl `
  --new-manifest .artifacts\lane_legal\public_models\pilot_public_ensemble.jsonl `
  --data-root "$candidateRoot" `
  --output-dir .artifacts\lane_legal\public_models\gallery `
  --report .artifacts\lane_legal\public_models\pilot_report.json `
  --ensemble-report .artifacts\lane_legal\public_models\pilot_public_ensemble_report.json
```

Only `high` and `medium` rows that improve the previous tier may enter a new manifest version. `low`, `unresolved`, and every sealed-test row remain unchanged:

```powershell
python -m scripts.promote_lane_public_ensemble `
  --source-manifest "$provisionalRoot\lane_legal_machine_provisional.jsonl" `
  --candidate-manifest .artifacts\lane_legal\public_models\full_public_ensemble.jsonl `
  --output "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\public_ensemble_v1\lane_legal_machine_provisional.jsonl" `
  --report .artifacts\lane_legal\public_models\full_promotion_report.json
```

The promoted release is still machine-provisional. Keep `color`, `style`, `direction_role`, and other legal semantics `unknown` until a named human reviewer verifies them.

## 7. Strict annotation-accuracy audit

Do not treat public-model agreement as ground truth. Before training, run the independent pixel/edge, geometry, topology, and model-support audit, then record an agent visual decision for every row that passes the automated gate:

```powershell
python scripts/audit_lane_public_annotations.py `
  --source-manifest "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\machine_provisional_v1\lane_legal_machine_provisional.jsonl" `
  --candidate-manifest "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\public_ensemble_v1\lane_legal_machine_provisional.jsonl" `
  --data-root "$candidateRoot" `
  --output "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\public_ensemble_audited_v1\lane_legal_machine_provisional.jsonl" `
  --training-output "$env:ADAS_DATA_ROOT\staging\Vietnam_Lane_Legal_CUSTOM\public_ensemble_audited_v1\lane_legal_machine_training_eligible_trainval.jsonl" `
  --audit .artifacts\lane_legal\accuracy_audit\final_audit.jsonl `
  --review-queue .artifacts\lane_legal\accuracy_audit\final_review_queue.csv `
  --report .artifacts\lane_legal\accuracy_audit\final_audit_report.json `
  --gallery-dir .artifacts\lane_legal\accuracy_audit\gallery_final `
  --manual-decisions .artifacts\lane_legal\accuracy_audit\agent_visual_decisions.json
```

An agent visual acceptance is not human verification. The decision file must keep `human_verified=false`; uncertain rows are rejected or downgraded rather than corrected by guessing. The audited training subset excludes the sealed test split and may be too small to support a reliable validation metric.
