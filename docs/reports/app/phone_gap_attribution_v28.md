# Phone vs PC false warnings: attribution (amendments 27 follow-up + 28), descriptive

All rows: 16 KITTI clips, the app's own warning logic (warn_rules_replay.py mirror: EKF-h + hysteresis + on40; exact on phone logs).
Scored with kitti_replay_score.py + kitti_false_warnings.py. Single runs, no gate.

| step | pipeline | false /min | P | R | missed | source |
|---|---|---|---|---|---|---|
| 0 | PC D1 (teacher) on PNG + ByteTrack + GeoCorridor | 0.585 | 0.743 | 0.743 | 0 | `E:/week_runs/pc_ladder/L0m.json` |
| 1 | PC **D-d (phone model)** on PNG | 0.935 | 0.744 | 0.826 | 1 | `L1m.json` |
| 2 | PC D-d on the phone's **H.264 clips** | 1.052 | 0.724 | 0.844 | 0 | `L1vm.json` |
| 3 | **phone** detections (TFLite fp16, 544x960) + ByteTrack + geo_hold | 1.403 | 0.611 | 0.827 | 1 | `E:/week_runs/bt/gh_m.json` |
| 4 | phone geo_hold (**SimpleTracker**) | 1.637 | 0.583 | 0.827 | 1 | amendment 25 |
| 5 | phone default (lead app) | 1.637 | 0.510 | 0.709 | 2 | G1def_ |
| 4' | phone default detections + ByteTrack (lead app) | 1.520 | 0.565 | 0.709 | 2 | `E:/week_runs/bt/def_m.json` |

## Contribution of each part to the false warnings (0.585 → 1.637 /min)
| change | Δ false /min | other effect |
|---|---|---|
| model D1 → D-d | +0.35 | recall +0.08 (D-d detects more objects) |
| PNG → H.264 replay clip | +0.12 | box jitter unchanged (MAD 0.52 px) |
| PC PyTorch → phone TFLite fp16 / 544x960 path | **+0.35** | precision −0.11; box jitter 0.52 → 0.75 px; phone vs PC box IoU p50 0.857, height MAD 0.95 px per frame |
| ByteTrack → SimpleTracker | **+0.23** | precision −0.03; 2.7× more tracks, lead-row box jumps 0.8 % → 2.6 % |
| GeoCorridor + hold → app lead | 0 | recall −0.12, precision −0.07 |

## Reading
- **Data and scorer allow the KPI.** With the phone's own model on PC, false warnings are 0.935 /min at recall 0.826, inside the
  KPI.
- **The phone loses it in two places:**
  - its detector runtime path: same weights, but boxes jitter about 45 % more (fp16, preprocessing, YUV conversion);
  - its tracker: greedy IoU 0.3, no motion model.
- **Fixing both on the phone would bring it near the PC-on-clip value** of about 1.05 /min. That is borderline for the KPI.
- Lead selection (geo_hold) is a recall lever on KITTI only (A73: ego lane on ~97 % of frames).

## Next (each a registered amendment with a gate before any number)
1. **Tracker:** port ByteTrack-style association (Kalman motion + two-stage high / low score matching) to the app behind an extra.
   - Offline expectation from step 4 → 3: −0.23 /min.
   - Parity: Kotlin vs Python on recorded detections.
2. **Detector runtime parity:** run the phone's TFLite fp16 model on PC with the app's exact preprocessing (letterbox 544x960, YUV
   path) to find which step adds the jitter. Candidates: fp16 → fp32 output layer, resize interpolation, YUV→RGB matrix.
3. **Lead on A73:** the geo_hold ABBA G7 is pending a charged phone; the prediction is B ≈ A.

Scripts:
- `scripts/phone/retrack_bytetrack.py` (WSL venv, Ultralytics 8.4.171 BYTETracker; rows not output by the tracker get a fresh id,
  17.5 % of rows);
- `scripts/phone/warn_rules_replay.py`;
- `scripts/phone/pc_ttc_kitti.py`.
