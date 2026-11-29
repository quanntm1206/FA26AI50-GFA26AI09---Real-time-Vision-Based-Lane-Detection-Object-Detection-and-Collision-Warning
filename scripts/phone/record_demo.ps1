<#
Demo media for the report (not a timing run: screenrecord costs phone CPU/GPU). For each config: headless AdasProto stream of the
A73 clip, a 180 s screen recording and screenshots at 30 / 90 / 150 s, pulled to <Out>/<label>/. README written by the caller.
  pwsh scripts/phone/record_demo.ps1 -Configs "544x960_fp16:gpu:on,544x960_fp16:gpu:off,deployed::on"
#>
param(
    [string]$Configs = "544x960_fp16:gpu:on,deployed::on",
    [string]$Out = "D:/FA26AI71_d4/phone_e5/media",
    [string]$ClipName = "a73_130656_10min.mp4",
    [ValidateSet("sync", "async")] [string]$LaneMode = "sync",   # phone_lane_fps_protocol_v1
    # app_test_protocol_v1: adb path and app package are parameters (defaults = the old hard-coded values)
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { "E:/Android/Sdk/platform-tools/adb.exe" }),
    [string]$Package = "com.fa26ai71.adasproto",
    [string]$AppDir = "AdasProto",                  # AdasTest for com.fa26ai71.adastest
    [string]$RunExtras = ""                         # e.g. "range=v2m,ttc=ekf_h" (app_test_protocol_v1 BEST)
)
$ErrorActionPreference = "Stop"
$adb = $Adb
$pkg = $Package
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($cfg in ($Configs.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
    $v, $b, $lane, $laneModel = $cfg.Split(":")      # 4th field (optional) = lane_model
    $label = "demo_" + $(if ($v -eq "deployed") { "deployed_yolov8s_int8_320" } else { "e5_${v}_$b" }) + "_lane$lane" + $(if ($laneModel) { "_$laneModel" } else { "" }) + $(if ($LaneMode -eq "async") { "_async" } else { "" })
    $dst = Join-Path $Out $label
    New-Item -ItemType Directory -Force $dst | Out-Null
    $extra = @("--es", "video", "clips/$ClipName", "--ei", "duration_s", "200", "--es", "thermal_policy", "app", "--es", "lane", $lane, "--es", "lane_mode", $LaneMode)
    if ($laneModel) { $extra += @("--es", "lane_model", $laneModel) }
    foreach ($kv in ($RunExtras.Split(",") | Where-Object { $_ })) { $k, $val = $kv.Split("="); $extra += @("--es", $k.Trim(), $val.Trim()) }
    if ($v -ne "deployed") { $extra += @("--es", "det_model", "yolo11n_tflite_544x960", "--es", "det_variant", $v, "--es", "det_backend", $b, "--es", "gpu_opts", "tuned") }
    & $adb shell "rm -f /sdcard/Movies/fa_demo.mp4 /sdcard/Pictures/fa_demo_*.png" | Out-Null
    & $adb shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" | Out-Null   # a locked screen records only the AOD clock
    Write-Output "DEMO $label $(Get-Date -Format HH:mm:ss)"
    & $adb shell am start -S -W -n "$pkg/com.fa26ai71.adas.proto.ProtoActivity" @extra | Out-Null
    Start-Sleep -Seconds 12                              # model load
    $rec = Start-Process -FilePath $adb -ArgumentList "shell", "screenrecord", "--time-limit", "180", "--bit-rate", "8000000", "--size", "1600x720", "/sdcard/Movies/fa_demo.mp4" -PassThru -WindowStyle Hidden
    foreach ($t in 30, 60, 60) { Start-Sleep -Seconds $t; $n = (Get-ChildItem $dst -Filter "screen_*.png").Count; & $adb shell "screencap -p /sdcard/Pictures/fa_demo_$n.png" | Out-Null; & $adb pull "/sdcard/Pictures/fa_demo_$n.png" (Join-Path $dst "screen_$n.png") | Out-Null }
    $rec.WaitForExit(120000) | Out-Null
    Start-Sleep -Seconds 3
    & $adb pull /sdcard/Movies/fa_demo.mp4 (Join-Path $dst "screenrecord_180s.mp4") | Out-Null
    & $adb shell am force-stop $pkg | Out-Null
    & $adb shell "rm -f /sdcard/Movies/fa_demo.mp4 /sdcard/Pictures/fa_demo_*.png" | Out-Null
    $logRoot = "/sdcard/Android/data/$pkg/files/$AppDir"
    $last = ((& $adb shell "ls $logRoot") | Sort-Object | Select-Object -Last 1).Trim()
    & $adb pull "$logRoot/$last/." (Join-Path $dst "run_log") | Out-Null
    Write-Output "  -> $dst ($((Get-ChildItem $dst -Recurse -File).Count) files, run $last)"
    Start-Sleep -Seconds 120
}
Write-Output "DEMO DONE"
