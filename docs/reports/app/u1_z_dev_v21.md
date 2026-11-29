# Amendment 21: U1 z selection on KITTI dev. No z qualifies (NO-GO)

Registered in `app_fps_protocol_v1.json` amendment_21 (commit 69402f8) before any number. Owner choice 2026-11-22: U1 with a smaller z,
selected on unused KITTI sequences.

## Dev set
- KITTI Tracking training 0004, 0009, 0013. 0018 / 0019 were excluded because they overlap the Object Test D3 images.
- Clips: `E:/adastest_data/kitti_replay_dev`, built by `kitti_replay_prepare.py --seqs 0004 0009 0013`.
- Phone runs of the default: `E:/adastest_data/runs/amend21_kitti_dev/A21dev_` (3 runs, 0 failed, battery only).
- Mirror check on dev: 10,238 rows, level agreement 1.000, |Δttc| p99 3.4e-5 s.

## Result
Variants from `warn_rules_replay.py --u1-z`, scored by `kitti_replay_score.py`; output in
`D:/FA26AI71_d4/out/amend21/v21_dev.json`.

| variant | GT-positive frames | predicted | recall | false /min | FCW events | missed |
|---|---|---|---|---|---|---|
| base | 34 | 63 | 0.647 | 2.471 | 7 | 1 |
| U1 z 0.25 | 34 | 61 | 0.588 | 2.471 | 7 | 1 |
| U1 z 0.5 | 34 | 48 | 0.471 | 1.647 | 7 | 1 |
| U1 z 0.75 | 34 | 38 | 0.412 | 0.412 | 7 | 1 |

Selection rule: the z with the fewest false warnings among those with recall >= base − 0.02 (0.627) and missed <= 1.
- **No z qualifies.** z 0.25 already loses 0.059 recall and removes no false warning.
- The dev set is informative: it has 7 events (>= 3) and enough false onsets.
- Per the registered rule: stop. No confirmation run on the 16 clips, the app is unchanged.

## Reading
- On the dev clips the EKF lower bound behaves as on the 16: every z that removes false warnings also removes true-warning frames.
- The recall loss is steady (0.647 → 0.588 → 0.471 → 0.412). Recall is counted over warned frames, so U1 shortens every true warning
  episode, not only the noisy ones.
- U1 trades recall for precision with no free region on this phone KITTI data. Together with amendments 15, 17 and 19, no tested
  single warning-rule change reaches <= 1.0 false /min at recall >= 0.70.
