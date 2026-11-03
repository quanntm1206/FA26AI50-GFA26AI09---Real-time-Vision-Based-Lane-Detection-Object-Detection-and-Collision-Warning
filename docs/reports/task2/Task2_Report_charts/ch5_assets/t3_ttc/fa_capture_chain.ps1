# Wait for A73 v2 (GPU) to finish, then start CARLA 0.9.16 and capture the held-out FA set (carla_fa_protocol_v1, git 05c5bbf; code 198f39c).
$log = "E:\FA26AI71_Quan\artifacts\fcw_a73_fa_20261016\run_v2.log"
while (-not ((Test-Path $log) -and (Select-String -Path $log -Pattern 'FCWA73V2_DONE' -Quiet))) { Start-Sleep 30 }
if (-not (Get-Process CarlaUE4* -ErrorAction SilentlyContinue)) {
    Start-Process "E:\FA26AI71_Quan\tools\carla\0.9.16\CarlaUE4.exe" -ArgumentList "-RenderOffScreen", "-carla-rpc-port=2000"
    Start-Sleep 60
}
Set-Location E:\wt_cursor_safegap
$env:PYTHONPATH = "E:/FA26AI71_Quan/envs/carla_eval_py312"
python scripts/risk/carla_fa_capture.py --protocol configs/risk/carla_fa_protocol_v1.json --out E:\FA26AI71_Quan\carla_captures\capture_fa_v1 *> E:\FA26AI71_Quan\carla_captures\capture_fa_v1.log
"capture exit $LASTEXITCODE"
