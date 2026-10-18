# ttc_proof

Matched-FA FCW rule ablation (A0–A5) proving scale-TTC (E4 / arm A4).

## Real crash_v2 layout
Expect under `--data-root` (example `D:/adas_rtx4060/ttc_proof/data/crash_v2_20261016`):

- `pass1_highway_{dev,test}/frames.jsonl` — multi-episode JSONL
- `pass1_ped_{dev,test}/frames.jsonl`
- `fa_test_v2/frames.jsonl`
- `runtime/{dev_highway,dev_ped,test_highway,test_ped,test_fa}/<run>/parallel/*.jsonl`
- `analysis/score2_*.json`, `crash_summary_v2.json`
- optional: `optional/capture_fcw_v2` + `optional/runtime_fcw_v2_51` for C1

`find_stem` looks under `parallel/` and prefers **nonzero** files; if both `.jsonl` and `.jsonl.gz` exist, picks the larger.

## Phases
`synth`, `repro-gate` (score2 reaggregate + auto A4 replay on highway_test when runtime mapped; refuses overwrite), `calib`, `test`, `sensitivity`, `c1`, …

## Commands
```powershell
$env:PYTHONPATH = "<repo>/Phân chia/Integration_Triet_Khang/machine/exp;<repo>/Phân chia/Integration_Triet_Khang/../runtime"
python -m ttc_proof.run_ttc_proof --data-root <crash_v2> --out <out> repro-gate
python -m pytest -q "Phân chia/Integration_Triet_Khang/gates/tests/test_ttc_proof.py"
python machine/exp/ttc_proof/scripts/verify_crash_pack.py --root <crash_v2> --out verify.json
```

Agent handoff docs: `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/BRANCH_README.md`.
