# D4 fold B results - m2_friend (2026-10-22)

Branch source: object/d4-20261020-m2-friend-foldB @ 4f6098a84487 (image fa26ai71-d4:4f6098a84487).
GPU: NVIDIA GeForce RTX 5060 Ti 16 GB. Pack: d4_pack_foldB.zip (sha256 5e6a8a63...dbf6). No overrides, no batch_override.

Drop 1 smoke: ok=True, wall_s=195.719, batch_override=None (image fa26ai71-d4:3b67374e19b3).

| Job | mAP50 | mAP50-95 | Precision | Recall | Train h |
|---|---|---|---|---|---|
| d4_foldB_s17_maskoff | 0.5817 | 0.3317 | 0.6373 | 0.5338 | 4.44 |
| d4_foldB_s17_maskon | 0.5841 | 0.3335 | 0.6415 | 0.5365 | 4.34 |
| d4_foldB_s29_maskoff | 0.5827 | 0.3326 | 0.6305 | 0.5356 | 4.14 |
| d4_foldB_s29_maskon | 0.5840 | 0.3325 | 0.6389 | 0.5368 | 4.25 |
| d4_foldB_s43_maskoff | 0.5832 | 0.3326 | 0.6424 | 0.5327 | 4.22 |
| d4_foldB_s43_maskon | 0.5827 | 0.3326 | 0.6355 | 0.5366 | 4.19 |

Text only: weights (*.pt), plots/images and data stay on Drive ADAS/jobs/d4_20261020/results/m2_friend/ per AGENTS_D4.md.
Logs are gzip-compressed copies of D:\d4_work\logs.
