# crash_closed_loop_v1: pass-2 captures for one split ($Split = dev|test): system b1.0, system b0.4, oracle b1.0.
param([string]$Split = "dev")
if (-not (Get-Process CarlaUE4* -ErrorAction SilentlyContinue)) {
    Start-Process "E:\FA26AI71_Quan\tools\carla\0.9.16\CarlaUE4.exe" -ArgumentList "-RenderOffScreen", "-carla-rpc-port=2000"; Start-Sleep 50
}
Set-Location E:\wt_cursor_safegap
$env:PYTHONPATH = "E:/FA26AI71_Quan/envs/carla_eval_py312"
foreach ($s in "highway", "ped") {
    foreach ($k in @(@("sys_b1.0", "sched_${Split}_${s}_b1.0"), @("sys_b0.4", "sched_${Split}_${s}_b0.4"), @("oracle_b1.0", "oracle_${Split}_${s}_b1.0"))) {
        $out = "D:\FA26AI71_crash\crash_${Split}_${s}_v1_p2_$($k[0])"
        if (Test-Path "$out\capture_report.json") { "skip $out"; continue }
        python scripts/risk/carla_fcw_capture.py --protocol "configs/risk/crash_${Split}_${s}_v1.json" --out $out --brake-schedule "D:\FA26AI71_crash\$($k[1]).json" *> "$out.log"
        "done $out $(Test-Path "$out\capture_report.json")"
    }
}
"PASS2_CHAIN_DONE"
