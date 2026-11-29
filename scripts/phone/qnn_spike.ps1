<#
app_fps_protocol_v1 amendment 1, spike 7: lane student QDQ models on the A73 Hexagon HTP through onnxruntime QNN EP (apps/android/qnnspike).
Go rule: HTP init without CPU fallback, p50 <= 40 ms (then app-path VAL F1 of the same QDQ file >= 0.755368 on the PC).
  pwsh scripts/phone/qnn_spike.ps1 -Device 192.168.101.13:5555
#>
param(
    [string]$Device = "192.168.101.13:5555",
    [string]$Apk = "E:/wt_app_test/apps/android/qnnspike/build/outputs/apk/debug/qnnspike-debug.apk",
    [string[]]$Models = @("E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u16.onnx", "E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u8.onnx"),
    [string]$Out = "E:/adastest_data/runs/spike_qnn",
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { (Get-Command adb).Source })
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.qnnspike"
function Sh([string]$c) { return @(& $Adb -s $Device shell $c 2>$null) }
New-Item -ItemType Directory -Force $Out | Out-Null
& $Adb -s $Device install -r $Apk | Out-Null
foreach ($m in $Models) {
    $n = Split-Path $m -Leaf
    & $Adb -s $Device push $m "/data/local/tmp/$n" | Out-Null
    Sh "run-as $pkg sh -c 'mkdir -p files && cp /data/local/tmp/$n files/$n'" | Out-Null   # files/ does not exist before the first launch
    Sh "rm -f /data/local/tmp/$n" | Out-Null
}
$runs = foreach ($m in $Models) { $n = Split-Path $m -Leaf; @(, @($n, "htp", "off")); @(, @($n, "gpu", "off")) }
foreach ($r in $runs) {
    $tag = "$($r[0].Split('.')[0])_$($r[1])_fb$($r[2])"
    if (Test-Path (Join-Path $Out "$tag.json")) { Write-Output "SKIP $tag"; continue }
    Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
    Write-Output "QNN $tag $(Get-Date -Format HH:mm:ss)"
    & $Adb -s $Device shell am start -S -W -n "$pkg/.QnnSpikeActivity" --es model $r[0] --es backend $r[1] --es fallback $r[2] --es tag $tag | Out-Null
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt 600) {
        Start-Sleep -Seconds 5
        if ((Sh "run-as $pkg ls files/spike/DONE_$tag") -match "DONE") { break }
    }
    Sh "run-as $pkg cat files/spike/$tag.json" | Set-Content (Join-Path $Out "$tag.json") -Encoding utf8NoBOM
    Sh "logcat -d" | Select-String -Pattern "QnnSpike|onnxruntime|QNN|Qnn|fastrpc|adsprpc|cdsp" | Select-Object -Last 120 | ForEach-Object Line |
        Set-Content (Join-Path $Out "$tag.logcat.txt") -Encoding utf8NoBOM
    Sh "am force-stop $pkg" | Out-Null
    Write-Output ("  " + ((Get-Content (Join-Path $Out "$tag.json") -Raw | ConvertFrom-Json) | Select-Object ok, create_ms, @{n = "p50"; e = { $_.run_ms.p50 } }, error | ConvertTo-Json -Compress))
    Start-Sleep -Seconds 60
}
Write-Output "QNN SPIKE DONE $(Get-Date -Format HH:mm:ss)"
