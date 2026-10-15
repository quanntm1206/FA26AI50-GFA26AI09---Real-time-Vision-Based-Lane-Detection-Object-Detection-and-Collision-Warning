# Validation v2 — phone vehicle type, UFLD decode robustness, int8 accuracy parity

_offline research analysis; not a real-vehicle safety system_

Locked protocols (feature/adas-prototype-v1 7dcda1f): `phone_vehicle_type_protocol_v1.json`, `ufld_decode_protocol_v1.json`, `int8_accuracy_parity_protocol_v1.json`; capture `carla_safe_gap_protocol_v6.json` (cursor/safe-gap f642a37, pre-capture amendment 90d301c). Phone: Samsung A73 (SM-A736B), app proto 0.5.1 (feature/adas-proto-android c12685c).

## 1. Phone range with the PC vehicle-type heads — **G1-G4 PASS**

| Test set | phone class prior (v1) | **phone + type** | PC size cue | PC fused |
| --- | ---: | ---: | ---: | ---: |
| CARLA v6 (new, 8 lead models, 32 ep), lead 0-40 m AbsRel p50 | 0.196 | **0.187** | 0.173 | 0.083 |
| KITTI Object g1 GT boxes, 0-40 m AbsRel p50 | 0.0474 | **0.0455** | 0.0453 | - |

- G1 CARLA better than v1: PASS; G2 <= PC size cue + 0.02 (0.193): PASS; G3 KITTI no regression: PASS.
- G4 on-device classifier parity (200 crops): top-1 identical 168/168 = 1.000, |conf diff| p95 3.6e-7 → PASS (151 boxes < 48 px skipped by the locked decision rule on both sides).
- Dev (sanity, nothing selected): CARLA v4 0.153 → 0.137; KITTI g0 0.065 → 0.057.
- Classifier decision rate on CARLA v6 only 11-37 % per lead model (conf >= 0.7 rule unchanged); labels plausible (sprinter → minibus_van, patrol/wrangler → tall, tt/cooper → low) with errors (mkz → tall, carlacola truck detected as car → tall).
- The remaining CARLA gap to PC fused (0.083) comes from the ground-contact cue the phone does not have.

## 2. UFLD decode robustness — accuracy PASS, on-device parity **FAIL**

Dev selection (200 CULane val on the A73 + full CULane val F1 9,675):

| candidate | device parity | CULane val F1 |
| --- | ---: | ---: |
| D0 full (app v1) | 0.925 | 0.7187 |
| D1 local1 | 0.931 | 0.7236 |
| D2 gate tau 0.2/0.3/0.4/0.5 | 0.935/0.933/0.940/0.930 | 0.641/0.668/0.687/0.700 (below floor) |
| **R1 local1 + cv2-style resize** | **0.977** | 0.7236 |

Test (one shot): CULane test F1 **0.6981** (D0 0.6881, floor 0.6835) → PASS; device parity on 200 new CULane test images **0.935 < 0.95 → FAIL** (v1: 0.883).
Checks: the Kotlin decoder equals the Python decoder on the same device logits (0.994); remaining differences = JPEG decoding (BitmapFactory vs cv2) + ORT backend numerics. Main lever was the input resize (android → cv2: 0.931 → 0.977 on dev).

## 3. Int8 accuracy parity (1,000 new BDD val images) — A, B, C PASS, D **FAIL**

| | device int8 (A73) | PC int8 | PC fp32 |
| --- | ---: | ---: | ---: |
| mAP50 | 0.2679 | 0.2725 | 0.2793 |
| mAP50-95 | 0.1424 | 0.1456 | - |
| P / R at conf 0.30 | 0.725 / 0.401 | 0.722 / 0.399 | - |

- A |ΔmAP| <= 0.01: PASS (0.0046 / 0.0034); B >= fp32 - 0.03: PASS; C |ΔP|, |ΔR| <= 0.02: PASS.
- D detection agreement (IoU >= 0.5, same class, conf >= 0.30): 0.930 < 0.95 → FAIL. IoU >= 0.9 identity 0.628 (v1 metric 0.648).
- Bootstrap (1,000 resamples, seed 0) device - PC int8: ΔmAP50 mean -0.0034, 95 % CI [-0.0098, +0.0025]; ΔmAP50-95 mean -0.0022, CI [-0.0057, +0.0012] — both include 0.

## Artifacts
`vehicle_type/{kitti_dev,kitti_test,carla_v4_dev,carla_v6_test,decision,g4_parity}`, `ufld/{culane_val/*,culane_test_local1,selection.json,test_parity.json}`, `int8/`, `phone/` (device results; dataset images deleted from the phone).
