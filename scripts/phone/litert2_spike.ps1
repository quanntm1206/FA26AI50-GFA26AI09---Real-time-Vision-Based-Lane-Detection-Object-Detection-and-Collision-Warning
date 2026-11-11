<#
app_fps_protocol_v1 amendment 1, spike 6: LiteRT 2.3.2 CompiledModel latency matrix on the A73 (apps/android/litert2spike).
Installs the spike APK (package com.fa26ai71.litert2spike, separate from AdasTest), copies the two models into its files/, runs each
configuration (cool-down between runs like the queue) and pulls files/spike/*.json to -Out.
  pwsh scripts/phone/litert2_spike.ps1 -Device 192.168.101.13:5555
Baseline for the go rule (>= 15 % faster on one model): LiteRT 1.4.2 GpuDelegate tuned, same files (bench / group D numbers).
#>
param(
    [string]$Device = "192.168.101.13:5555",
    [string]$Apk = "E:/wt_app_test/apps/android/litert2spike/build/outputs/apk/debug/litert2spike-debug.apk",
    [string]$Det = "E:/adastest_data/models/models/yolo11n_e5_544x960_fp16.tflite",
    [string]$Lane = "E:/adastest_data/models/ufldv2s800_student_float16.tflite",
    [string]$Out = "E:/adastest_data/runs/spike_litert2",
    [double]$CoolSkinC = 34.0,
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { (Get-Command adb).Source })
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.litert2spike"
function Sh([string]$c) { return @(& $Adb -s $Device shell $c 2>$null) }
function Cool {
    $ok = 0
    while ($ok -lt 5) {
        $ts = [int]((@(Sh "dumpsys thermalservice | grep -m1 'Thermal Status:'")[0]) -replace '\D', '')
        $sk = [double]((@(Sh "dumpsys thermalservice | grep -m1 'mName=SKIN'")[0]) -replace '.*mValue=([0-9.]+).*', '$1')
        $ok = if ($ts -eq 0 -and $sk -le $CoolSkinC) { $ok + 1 } else { 0 }
        Start-Sleep -Seconds 30
    }
}
New-Item -ItemType Directory -Force $Out | Out-Null
& $Adb -s $Device install -r $Apk | Out-Null
foreach ($m in @($Det, $Lane)) {
    $n = Split-Path $m -Leaf
    & $Adb -s $Device push $m "/data/local/tmp/$n" | Out-Null
    Sh "run-as $pkg sh -c 'mkdir -p files && cp /data/local/tmp/$n files/$n'" | Out-Null   # files/ does not exist before the first launch
    Sh "rm -f /data/local/tmp/$n" | Out-Null
}
$detN = Split-Path $Det -Leaf; $laneN = Split-Path $Lane -Leaf
$runs = @(
    @($detN, "gpu", "default", "auto"), @($detN, "gpu", "fp16", "auto"), @($detN, "gpu", "fp16", "opencl"), @($detN, "gpu", "fp16", "gl"),
    @($detN, "gpu", "fp16_fp32acc", "auto"), @($detN, "gpu", "fp32", "auto"), @($detN, "npu", "default", "auto"),
    @($laneN, "gpu", "fp16", "auto"), @($laneN, "gpu", "fp16_fp32acc", "auto"), @($laneN, "gpu", "fp32", "auto"), @($laneN, "npu", "default", "auto")
)
foreach ($r in $runs) {
    $tag = "$($r[0].Split('.')[0])_$($r[1])_$($r[2])_$($r[3])"
    if (Test-Path (Join-Path $Out "$tag.json")) { Write-Output "SKIP $tag"; continue }
    Cool
    Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" | Out-Null
    Write-Output "SPIKE $tag $(Get-Date -Format HH:mm:ss)"
    & $Adb -s $Device shell am start -S -W -n "$pkg/.SpikeActivity" --es model $r[0] --es accel $r[1] --es precision $r[2] --es backend $r[3] --es tag $tag | Out-Null
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt 600) {
        Start-Sleep -Seconds 5
        if ((Sh "run-as $pkg ls files/spike/DONE_$tag") -match "DONE") { break }
    }
    Sh "run-as $pkg cat files/spike/$tag.json" | Set-Content (Join-Path $Out "$tag.json") -Encoding utf8NoBOM
    Sh "logcat -d -s Litert2Spike tflite LiteRT" | Select-Object -Last 80 | Set-Content (Join-Path $Out "$tag.logcat.txt") -Encoding utf8NoBOM
    Sh "am force-stop $pkg" | Out-Null
    Write-Output ("  " + ((Get-Content (Join-Path $Out "$tag.json") -Raw | ConvertFrom-Json) | Select-Object ok, create_ms, @{n = "p50"; e = { $_.run_ms.p50 } }, error | ConvertTo-Json -Compress))
}
Write-Output "SPIKE DONE $(Get-Date -Format HH:mm:ss)"
