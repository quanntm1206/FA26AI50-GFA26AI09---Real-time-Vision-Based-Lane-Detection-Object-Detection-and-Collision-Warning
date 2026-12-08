# Do Khang's own repositories, imported with their history

Do Khang (SE196305) developed the distance and TTC work in two git histories of his own (commit authors `dokang307` and
`Khang`). They had no common root with `main`, so on 2026-12-09 each newest tip was imported with `git merge -s ours
--allow-unrelated-histories` + `git read-tree --prefix`: every commit is now in the history of `main`, and the files sit in
the folders below. Nothing inside them was edited.

| Folder | Source tip | Commits | What it is |
|---|---|---|---|
| `Distance_TTC_v2/` | 856e08c8 (branches `ttc/dev-oxs-v13-20261121`, `depth/dev-math-model-20261121`, 2026-11-21) | 84 | Range and TTC study: audits of V2, range v4 to v13, KITTI/nuScenes/Argoverse 2 evaluations, v13 depth D5, research cues L1, OX-M, OX-S |
| `ADAS_Pipeline_v1/` | 016c4d17 (branch `pipeline/dev-math-vs-model-20261121`, 2026-11-21) | 51 | PC pipeline (detector + tracker + range/TTC modules), E1 protocols, range v4 to v7 merges, math-vs-model runner |

## What the app uses from this work

| Shipped in the app | Origin (Do Khang) | Port to the app (Nguyen Tran Minh Quan) |
|---|---|---|
| Range V2-M with near-face priors | range-v4, commit 79225938 (2026-10-30) | app default S0 (range v2m), commit cc90dc96, amendment 16 |
| TTC filter EKF-h | range-v7, commits d9bd234b and f9689e0e (2026-11-09) | app default S0 (ttc ekf_h), commit cc90dc96, amendment 16 |
| v13 depth D5 | branch `ttc/dev-oxs-v13-20261121` | Kotlin port 13b2aeb3 (amendment 14); **did not pass** its phone gates (ab057a68), so the app keeps V2-M and EKF-h |

## Not imported

- `Distance_TTC_v2/results/v13_deploy/l1_ens_int8.onnx` and `oxm_int8.onnx` (model weights, about 11 MB): weights are not
  kept in git. They remain in tag `archive/khang/ttc-dev-oxs-v13-20261121`.
- His other branches (earlier range versions, `pipeline/feat-task3-product` with the inference gateway and load test) are
  frozen as tags `archive/khang/*`; their commits are copies or earlier states of the two tips above, except
  `pipeline/feat-task3-product`.

Some documents inside the imported folders name paths on Khang's own machine (for example `D:das_work`); they are kept as
written, as a record.
