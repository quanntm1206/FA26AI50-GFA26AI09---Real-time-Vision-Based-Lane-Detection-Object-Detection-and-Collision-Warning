Title: Import Do Khang's range/TTC repositories with history; credit shipped V2-M and EKF-h

## What
- Imports Do Khang's two git histories, which had no common root with `main`, under `Phân chia/Khang/` with `merge -s ours --allow-unrelated-histories` + `read-tree --prefix`. Every commit is kept:
  - `Distance_TTC_v2/`: tip 856e08c8, 84 commits, merge commit 15bee478.
  - `ADAS_Pipeline_v1/`: tip 016c4d17, 51 commits, merge commit 66b19416.
- Does not import `results/v13_deploy/*.onnx` (about 11 MB of weights). They stay on tag `archive/khang/ttc-dev-oxs-v13-20261121`, and `.gitignore` covers the path.
- Adds tags `archive/khang/*` for all 11 of Khang's branches (already pushed).
- Adds `Phân chia/Khang/IMPORTED_WORK.md`, which says what the app uses from this work:
  - V2-M comes from range-v4, commit 79225938.
  - EKF-h comes from range-v7, commits d9bd234b and f9689e0e.
  - D5 was ported under amendment 14 and did not pass its gates (ab057a68).
- Adds `CONTRIBUTORS.md` and updates the README "Team and roles" table: Khang = distance/TTC (V2-M, EKF-h shipped); Triet = separate pipeline, not used in the results.

## Why
The thesis source list said Khang's branches "have been merged into the main branch". They had not (`git merge-base --is-ancestor 856e08c8 origin/main` → 1). `main` also showed one author only. Report v11b cites merge commits 15bee478 and 66b19416.

## Reviewer notes
- **Merge with "Create a merge commit"** (not squash or rebase). Otherwise the two hashes cited in the report change.
- Nothing in `tests/`, `src/`, `scripts/` or `apps/` changed, and pytest does not collect anything under `Phân chia/`. `pytest tests/ext75`: 30 passed, 1 skipped.
- Checked before import: no secrets; images are only 5 report charts; no file over 5 MB except the excluded ONNX.
- Some imported docs name paths on Khang's machine (`D:\adas_work`). They are kept as written, as a record.
