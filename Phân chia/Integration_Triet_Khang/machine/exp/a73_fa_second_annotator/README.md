# A73 FA second annotator (blind)

Purpose: prepare a **human** second pass on A73 false-alarm onsets so Cohen's κ vs existing LLM labels can be reported.

## Status
Scaffold ready. Needs Drive tiles at `results/fcw_a73_fa_*/tiles_test_a73` + `labels_*.json` / `onsets_*.json`.

## Workflow
1. `python make_blind_pack.py --onsets <onsets.json> --tiles <tiles_dir> --out <blind_pack_dir> --seed 17`
   - Shuffles clips; writes `blind_index.csv` with anonymous `clip_id` only (no LLM label).
2. Human opens `label_ui.html` (or fills `labels_human.csv` with columns `clip_id,label,category,notes`).
3. `python score_kappa.py --llm-labels <labels.json> --human-labels <labels_human.csv> --map <blind_map.json> --out kappa.json`

Labels: `TRUE_HAZARD` | `FALSE` | `UNCLEAR` (same as crash FA A73).

## Blindness rule
Human pack must not contain LLM labels or filenames that encode the LLM decision.
