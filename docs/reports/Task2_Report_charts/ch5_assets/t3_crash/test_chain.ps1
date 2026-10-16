# crash_closed_loop_v1 TEST pass 1: CARLA captures (highway, PED, FA v2), then stop CARLA and run the runtime on all test inputs.
if (-not (Get-Process CarlaUE4* -ErrorAction SilentlyContinue)) {
    Start-Process "E:\FA26AI71_Quan\tools\carla\0.9.16\CarlaUE4.exe" -ArgumentList "-RenderOffScreen", "-carla-rpc-port=2000"; Start-Sleep 50
}
Set-Location E:\wt_cursor_safegap
$env:PYTHONPATH = "E:/FA26AI71_Quan/envs/carla_eval_py312"
foreach ($p in "crash_test_highway_v1", "crash_test_ped_v1") {
    $out = "D:\FA26AI71_crash\$($p)_p1"
    if (-not (Test-Path "$out\capture_report.json")) { python scripts/risk/carla_fcw_capture.py --protocol "configs/risk/$p.json" --out $out *> "$out.log" }
    "capture $p $(Test-Path "$out\capture_report.json")"
}
$fa = "D:\FA26AI71_crash\crash_fa_test_v2"
if (-not (Test-Path "$fa\capture_report.json")) { python scripts/risk/carla_fa_capture.py --protocol configs/risk/crash_fa_test_v2.json --out $fa *> "$fa.log" }
"capture fa $(Test-Path "$fa\capture_report.json")"
Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force
$S = "/mnt/e/FA26AI71_Quan/artifacts/crash_eval_20261016/crash_runtime_test.sh"
wsl.exe -d Ubuntu-E -- bash $S carla /mnt/d/FA26AI71_crash/crash_test_highway_v1_p1 test_highway 2>&1 | Select -Last 1
wsl.exe -d Ubuntu-E -- bash $S carla /mnt/d/FA26AI71_crash/crash_test_ped_v1_p1 test_ped 2>&1 | Select -Last 1
wsl.exe -d Ubuntu-E -- bash $S carla /mnt/d/FA26AI71_crash/crash_fa_test_v2 test_fa 2>&1 | Select -Last 1
wsl.exe -d Ubuntu-E -- bash $S a73 /mnt/d/FA26AI71_crash/a73_10hz_test test_a73 2>&1 | Select -Last 1
"TEST_CHAIN_DONE"
