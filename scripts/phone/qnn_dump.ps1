<#
app_fps_protocol_v1 amendment 1, spike 7 G1: push the culane_val330 input tensors (htp_lane_g1.py prep) and a QDQ model to qnnspike,
run mode=dump on the HTP (no CPU fallback) and pull the output tensors. Accuracy only: may run on the charger.
  pwsh scripts/phone/qnn_dump.ps1 -Model E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u16.onnx -Bins D:/FA26AI71_lane_student/htp_g1/bins -Out D:/FA26AI71_lane_student/htp_g1/htp_u16
#>
param(
    [string]$Device = "192.168.101.13:5555",
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [string]$Bins,
    [Parameter(Mandatory)] [string]$Out,
    [string]$Apk = "E:/wt_app_test/apps/android/qnnspike/build/outputs/apk/debug/qnnspike-debug.apk",
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { (Get-Command adb).Source })
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.qnnspike"
function Sh([string]$c) { return @(& $Adb -s $Device shell $c 2>$null) }
& $Adb -s $Device install -r $Apk | Out-Null
$n = Split-Path $Model -Leaf
$tag = "dump_" + $n.Split('.')[0]
& $Adb -s $Device push $Model "/data/local/tmp/$n" | Out-Null
& $Adb -s $Device shell "rm -rf /data/local/tmp/g1bins; mkdir -p /data/local/tmp/g1bins" | Out-Null
& $Adb -s $Device push "$Bins/." /data/local/tmp/g1bins | Out-Null
Sh "run-as $pkg sh -c 'mkdir -p files && rm -rf files/g1bins files/spike/$tag files/spike/DONE_$tag && cp /data/local/tmp/$n files/$n && cp -r /data/local/tmp/g1bins files/g1bins'" | Out-Null
Sh "rm -rf /data/local/tmp/g1bins /data/local/tmp/$n; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" | Out-Null
& $Adb -s $Device shell am start -S -W -n "$pkg/.QnnSpikeActivity" --es model $n --es backend htp --es fallback off --es mode dump --es inputs g1bins --es tag $tag | Out-Null
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt 900) {
    Start-Sleep -Seconds 5
    if ((Sh "run-as $pkg ls files/spike/DONE_$tag") -match "DONE") { break }
}
New-Item -ItemType Directory -Force $Out | Out-Null
Sh "run-as $pkg cat files/spike/$tag.json" | Set-Content (Join-Path $Out "dump.json") -Encoding utf8NoBOM
# exec-out keeps the binary bytes intact; Start-Process redirects raw stdout to the file (PowerShell pipes would re-encode it)
$tar = Join-Path $Out "out.tar"
$p = Start-Process -FilePath $Adb -ArgumentList @("-s", $Device, "exec-out", "run-as", $pkg, "tar", "-cf", "-", "-C", "files/spike/$tag", ".") -RedirectStandardOutput $tar -NoNewWindow -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "pull failed ($($p.ExitCode))" }
tar -xf $tar -C $Out
Remove-Item $tar
Sh "run-as $pkg sh -c 'rm -rf files/g1bins files/spike/$tag'" | Out-Null
Sh "am force-stop $pkg" | Out-Null
Write-Output ("DUMP " + (Get-Content (Join-Path $Out "dump.json") -Raw) + " files=" + (Get-ChildItem $Out -Filter *.bin).Count)
