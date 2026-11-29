# Phone lane — release protocol v1 (A73): merge + cost cuts + ThermalPolicy v7

Protocol: `phone_lane_release_protocol_v1.json` (pre-registered, amendments 1–5). Data: `phone_lane_release_v1.json`, charts in
`phone_lane_release_v1/` (made by `scripts/phone/lane_release_stats.py` from the pulled logs in `D:\FA26AI71_lane_phone\runs_rel`).
All numbers are **measured** on the A73 (SM-A736B). Runs were on battery (adb over Wi-Fi), 3 runs × 1200 s per configuration, on
the 20-min clip (10-min clip concatenated, amendment 3), interleaved order. Room temperature was not logged per run (limitation).

## Configurations
| Config | APK | Detector | Lane | Policy |
|---|---|---|---|---|
| baseline | release `63a9a60` | yolov8s int8 320 (ONNX CPU) | CLRNet sync, default threads | v1 |
| A | `d932a6a` (merge + yolo11n GPU default) | yolo11n 544×960 fp16 GPU | CLRNet async, xnnpack4 | v4 |
| Aplus | A3–A5 build | as A | as A + direct YUV, buffer reuse, spin off (A7) | v4 |
| Aplus_v7 | as Aplus | as A | as Aplus | v7 (headroom band 0.90/0.95) |

## A7 — lane threads / spin (4 × 600 s, screening, 1 run each)
Selected **xnnpack4, spin off** (rule: lowest mJ/lane with lane/s ≥ 0.95 × xnnpack4 spin on). File: `D:\FA26AI71_lane_phone\a7_choice.json`.

## Results, minutes 5–20 (mean, 95 % CI, n = 3)
| Config | FPS | lane results/s | SEVERE s | SKIN max °C | mJ / lane | L3 |
|---|---|---|---|---|---|---|
| baseline | 2.54 [2.34, 2.73] | 0.56 [0.38, 0.73] | 0 | 40.1 | 5 860 | PASS (3/3) |
| A | 3.83 [0.91, 6.75] | 0.87 [0.62, 1.12] | 307 | 42.8 | 4 045 | PASS (3/3) |
| Aplus | 3.36 [0.64, 6.09] | 0.89 [0.35, 1.44] | 543 | 43.6 | 4 257 | PASS (3/3) |
| Aplus_v7 | 2.04 [1.75, 2.33] | 0.41 [0.35, 0.46] | 947 | 44.2 | 6 347 | PASS (3/3) |

Per run (FPS / lane/s / first SEVERE):
- A: r1 4.54 / 0.96 / none · r2 4.47 / 0.89 / none · r3 2.47 / 0.76 / 288 s
- Aplus: r1 3.12 / 1.10 / 568 s · r2 4.56 / 0.91 / none · r3 2.41 / 0.66 / 227 s
- Aplus_v7: r1 2.17 / 0.43 / 299 s · r2 2.02 / 0.40 / 248 s · r3 1.94 / 0.39 / 237 s

## Gates
| Gate | A | Aplus | Aplus_v7 |
|---|---|---|---|
| R1 (FPS ≥ 3.31 and lane/s ≥ 1.16, means) | FAIL (lane 0.87) | FAIL (lane 0.89) | FAIL |
| R2 (CI above baseline) | not shown (CIs overlap) | not shown | FPS and lane/s **below** baseline |
| L3 (no CRITICAL, battery < 45 °C, full 1200 s, ≥ 1 frame/min) | PASS | PASS | PASS |

## Findings
1. **Run-to-run thermal state dominates.** Runs that never reached SEVERE gave ~4.5 FPS / ~0.9–1.1 lane/s; runs that did gave
   ~2.4 FPS / ~0.7 lane/s. With n = 3 and this bimodality, the CIs are too wide to separate A from Aplus. Ambient temperature
   was not controlled; this is the main limitation.
2. **v7 is worse than v4** in all 3 runs (lane/s 0.41 vs 0.89, SEVERE 947 s vs 543 s). Holding lane/2 at MODERATE while
   headroom < 0.90 pushes the phone into SEVERE earlier (227–300 s) and then the 2.5 FPS cap applies. Not adopted.
3. **Cost cuts (A3–A5) do not show a measurable gain** at the pipeline level here (Aplus ≈ A within noise). Per-stage logs:
   lane copy 3.3 ms, direct YUV 31.5 ms vs JPEG 35.3 ms (90-s smokes), so the saving is a few ms per frame against a ~375 ms lane
   inference — expected to be lost in thermal variance.
4. **Energy:** A/Aplus spend ~4.0–4.3 J per lane result vs 5.9 J for the old release (whose detector is different: yolov8s CPU);
   v7 6.3 J. Measured from host battery current × voltage every 10 s on battery power.
5. Baseline never reached SEVERE in the accepted runs (lighter CPU detector, sync lane), so its v1 SEVERE pause did not trigger
   in them; two earlier attempts on the 10-min clip and first attempts that ended early are kept in `runs_rel/incomplete` and
   `superseded_clip10`.

## Decision
No default change. The release branch keeps async lane + xnnpack4 + ThermalPolicy v4 + yolo11n GPU (from the merge); v7 stays
opt-in (`app_v7`) and is not recommended. The thermal ceiling remains: the next step is the GPU student (stage B) which removes the
~375 ms CPU lane inference (B0 in-app spike: 69.8 ms GPU infer p50 for the FC-512 student, 70/70 nodes on the GPU).
