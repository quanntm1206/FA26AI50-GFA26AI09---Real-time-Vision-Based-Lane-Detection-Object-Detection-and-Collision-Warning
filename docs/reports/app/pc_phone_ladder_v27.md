# Amendment 27: PC → phone component ladder on KITTI (16 clips) + A73 ego-lane share

Registered in `app_fps_protocol_v1.json` amendment_27 (commit b927181) before any number. Descriptive, no gate.
Owner approved P1 + P2 + P3 on 2026-11-22.

## Ladder (16 KITTI clips, on40 everywhere, same scorer `kitti_replay_score.py` + `kitti_false_warnings.py`)
Each rung swaps ONE part towards the phone.
- PC runs: `scripts/phone/pc_ttc_kitti.py` in the WSL GPU venv. The on40 lead post-filter is applied as in amendment 23.
- Outputs: `E:/week_runs/pc_ladder/{L0,L1,L2}.json`, `fw_*.json`.

| rung | what changes | TP / predicted | P | R | F1 | false /min | missed | false causes (no_gt / out / near / far) | TTC MAE |
|---|---|---|---|---|---|---|---|---|---|
| L0 | PC: D1 960 + ByteTrack + EKF-h + GeoCorridor | 81 / 113 | **0.717** | 0.743 | 0.730 | **0.935** | **0 / 10** | 3 / 1 / 3 / 1 | 1.426 |
| L1 | L0 with the **phone detector D-d** (Ultralytics, imgsz 960) | 89 / 128 | 0.695 | 0.817 | **0.751** | 1.403 | 1 / 10 | 4 / 1 / 5 / 2 | 1.404 |
| L2 | **phone app** with lead geo_hold (amendment 25) | 91 / 156 | 0.583 | **0.827** | 0.684 | 1.637 | 1 / 10 | 5 / 1 / 4 / 4 | 0.628 |
| L3 | phone default (lead app) | 78 / 153 | 0.510 | 0.709 | 0.593 | 1.637 | 2 / 10 | 6 / 1 / 4 / 3 | 0.628 |

Sources: L3 `D:/FA26AI71_d4/out/amend16/kitti_phone_default.json`, `amend15/fw_phone_on40.json`. L0 reuses the 8 PC runs of
amendment 6c plus 8 new ones (D1 d1_rfs_best.pt). L1 uses D-d best.pt sha bd230d96…. On PC it is not bit-identical to the phone's
TFLite fp16.

## Where the phone loses (observed, single run each)
1. **The PC pipeline already meets the KITTI KPI.** L0 has 0.935 false warnings /min (<= 1.0), recall 0.743 (>= 0.70) and
   0 missed. The KPI is reachable with this data and this scorer.
2. **The detector costs +0.47 false warnings /min** (L0 → L1).
   - More near-threshold TTC onsets (3 → 5), noisy-far onsets (1 → 2) and unmatched onsets (3 → 4).
   - The phone detector finds more objects: recall goes up, 0.743 → 0.817.
   - Precision barely moves (−0.02). The extra onsets come from boxes whose TTC is noisier.
3. **The rest of the phone path costs another +0.23 /min and −0.11 precision** (L1 → L2): the app tracker instead of ByteTrack,
   the EKF on the phone's boxes, the frame timing. Recall is unchanged.
4. **Lead selection costs −0.12 recall and −0.07 precision** (L2 → L3) and no false onsets. This is the geo_hold finding of
   amendment 25.
5. **TTC MAE is lower on the phone** (0.63 vs 1.40 s). The mean TTC error is not what drives the warnings: the false onsets come
   from short TTC dips on particular tracks.

## P3: how often does the A73 have no ego lane? (geo_hold only acts then)
- Method: ego pair (score_g3_frame `ego_pair` at y_ref, `app_crop` 0.17) on `lanes.csv` of the default runs.

| run | both sides | one side | none |
|---|---|---|---|
| G1 A1 / A2 (cool) | 0.975 / 0.975 | 0.008 | 0.017 |
| G3 A1 / A2 (hot) | 0.973 / 0.968 | 0.009–0.013 | 0.017–0.019 |

- On the A73 the ego lane is present on ~97 % of lane frames, so geo_hold can act on only ~3 % of frames.
- Prediction for ABBA G7 (amendment 26): B ≈ A. The app's `egoLaneFromUfld` rule may differ slightly from `ego_pair`.

## What to improve, ranked by the ladder
1. **The detector, worth ~0.47 /min.**
   - The phone D-d (yolo11n) gives noisier TTC than the D1 teacher.
   - Options: distil D-d further on driving data with a box-stability term, or give the TTC filter a per-class box-noise model.
   - Must be selected on dev, never on the 16 clips.
2. **Tracker / phone path, worth ~0.23 /min and 0.11 precision.**
   - Next descriptive step: replay the phone detections through ByteTrack on PC (or the app tracker on PC) to split the tracker
     from the timing.
3. **Lead selection, worth recall and no false warnings.** geo_hold on KITTI; on the A73 the lane corridor already covers ~97 %.
