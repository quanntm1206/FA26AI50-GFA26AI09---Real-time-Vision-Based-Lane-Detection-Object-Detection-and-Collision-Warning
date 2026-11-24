# Kiro spec — amendment 58 step 6 (level 3): openpilot supercombo vs app models on the A73 HTP

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_58` (`level3`, `openpilot_code_facts`) and the existing phone
bench stack first: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/{BenchActivity,BenchRunner,BenchExtras,
BenchManifest,BenchResultWriter,BenchThermalGuard,QnnLaneRuntime}.kt`, `scripts/phone/{push_bench.ps1,e5_phone_bench.py,
qnn_spike.ps1,qnn_dump.ps1,export_student_qdq.py,plot_phone_bench.py}`. Another Kiro job is writing `scripts/oprun/` — do not
edit it; you may import it read-only once `scripts/oprun/op_offline.py` exists. Do not commit. D: read only; outputs under
`E:/week_runs/a58/level3/`. Model files are not committed (sha256 in the report).

## 1. QDQ export of `E:/ext/openpilot/openpilot/selfdrive/modeld/models/driving_supercombo.onnx`
Same recipe as the app lane model (`export_student_qdq.py`: activations u16, weights u8 per-channel, onnxruntime quantization,
QNN-compatible QDQ). Multi-input model: calibration = 200 real input sets dumped from the a58 runner on A73 frames if
`scripts/oprun/op_offline.py` exists with an input-dump option, else 200 sets built with the same warp code from A73 test
frames (`E:/A73_raw/.../LaneTeach_20261004_082052.mp4`) plus the recurrent inputs at zero / runner state; record which.
Check: ORT CPU fp32 vs QDQ output agreement on 20 held sets (max abs diff of lead x / hard-brake probs). Run the ORT QNN EP
HTP context/graph check offline if the SDK supports it (`qnn_dump.ps1` / `qnn_spike.ps1`); list ops that fall back to CPU.

## 2. Bench on the A73 (adb `192.168.101.13:5555`, phone unlocked, USB debugging on)
Use BenchActivity / BenchRunner. If it cannot load a multi-input onnx, add the minimum Kotlin to feed random inputs of the
right shapes/dtypes from the model metadata (keep existing benches byte-identical; unit test; gradle testProtoDebugUnitTest
must stay green). Variants, each: 30 s warm-up then >= 3 timed runs of 300 inferences, order counterbalanced (ABC CBA ...),
battery only (ask the charger state via `dumpsys battery`; if `AC powered: true` STOP and write a note asking the owner to
unplug — do not proceed on the charger), start only when thermal status 0 and battery >= 25 %:
- `op_qdq_htp`: supercombo QDQ on QNN EP HTP,
- `op_fp32_cpu`: supercombo fp32 on ORT CPU (reference),
- `app_lane_htp`: the deployed lane model (`ufldv2s800_a13d2_htp`, as the app ships it),
- `app_det`: the deployed detector D-d exactly as the app runs it (read run.json of a group-T run for the variant / backend).
Report per variant p50 / p95 / mean latency ms, effective Hz, CPU fallback ops, battery drop, max skin / battery temperature;
`E:/week_runs/a58/level3/bench.json` + chart via plot_phone_bench.py.

Tests for any new Python / Kotlin. Reply with diff summary, test counts (pytest + gradle), QDQ agreement numbers, fallback op
list, the bench table, and whether the phone was on battery for every timed run.
