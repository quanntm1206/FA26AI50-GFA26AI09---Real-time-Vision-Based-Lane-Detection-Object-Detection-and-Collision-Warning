# How to run — `exp/ttc-proof`

Worktree: `D:\wt_ttc_proof`. Python: `D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe` (or env with scipy/numpy).

```powershell
cd D:\wt_ttc_proof
$py = 'D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe'
$env:PYTHONPATH = "D:\wt_ttc_proof\Phân chia\Integration_Triet_Khang\machine\exp;D:\wt_ttc_proof\Phân chia\Integration_Triet_Khang\runtime"
$data = 'D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016'
$out  = 'D:\adas_rtx4060\ttc_proof\afk_10h\artifacts\ttc_proof_rerun'

# 0) verify pack
& $py "Phân chia\Integration_Triet_Khang\machine\exp\ttc_proof\scripts\verify_crash_pack.py" --root $data --out "$out\crash_pack_verify.json"

# 1) phases (refuse overwrite of existing result JSONs if runner enforces it)
& $py -m ttc_proof.run_ttc_proof --data-root $data --out $out repro-gate
& $py -m ttc_proof.run_ttc_proof --data-root $data --out $out calib
& $py -m ttc_proof.run_ttc_proof --data-root $data --out $out test
& $py -m ttc_proof.run_ttc_proof --data-root $data --out $out sensitivity
& $py -m ttc_proof.run_ttc_proof --data-root $data --out $out c1

# 2) gates
& $py -m pytest -q "Phân chia\Integration_Triet_Khang\gates\tests\test_ttc_proof.py"
```

Copy frozen decision numbers from `docs/.../t3_ttc_proof/results/` — do not retune after test.

## Low disk

See [DISK_STAGED_WORKFLOW.md](DISK_STAGED_WORKFLOW.md). Helper: `scripts/stage_data.ps1 -Action plan -MinFreeGB 15`.
