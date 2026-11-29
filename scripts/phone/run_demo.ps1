<#
prototype_v2_alerts demo: replay one prepared clip (scripts/phone/pick_demo_windows.py output) in the proto app with the full app stack
(demo=1: AppDefaults, alerts on, real time, ends with the clip + 3 s), then pull the run logs next to the clip.
The owner records the screen with Samsung Screen recorder (media sound) - start it before running this script, stop it after "END".

  pwsh -File scripts/phone/run_demo.ps1 -Dir E:/week_runs/demo_v2/demo1_20261004_082052_0025 [-Install]   (adastest build)
#>
param(
    [Parameter(Mandatory = $true)] [string]$Dir,
    [switch]$Install,
    [string]$Apk = "E:/wt_app_test/apps/android/app/build/outputs/apk/adastest/debug/app-adastest-debug.apk",
    [string]$Device = "192.168.101.13:5555"
)
$ErrorActionPreference = "Stop"
$pkg = "com.fa26ai71.adastest"     # the measured build (onnxruntime-android-qnn: lane on the HTP, as the 74 OURS runs)
$logRoot = "/sdcard/Android/data/$pkg/files/AdasTest"
function A([string[]]$a) { & adb -s $Device @a 2>&1 }
function Sh([string]$c) { & adb -s $Device shell $c 2>&1 }
$name = Split-Path $Dir -Leaf
if ($Install) { Write-Output "install $(Split-Path $Apk -Leaf)"; A @("install", "-r", $Apk) | Select-Object -Last 1 }
foreach ($f in @(@("clip.mp4", "$name.mp4"), @("gps.csv", "${name}_gps.csv"))) {
    $src = Join-Path $Dir $f[0]
    $have = (Sh "run-as $pkg ls -l files/clips/$($f[1])") -join " "
    if ($have -notmatch "\s$((Get-Item $src).Length)\s") {
        A @("push", $src, "/data/local/tmp/$($f[1])") | Out-Null
        Sh "run-as $pkg sh -c 'mkdir -p files/clips && cp /data/local/tmp/$($f[1]) files/clips/$($f[1])' && rm -f /data/local/tmp/$($f[1])" | Out-Null
    }
}
$before = (Sh "ls $logRoot") -join " "
Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
Write-Output "START $name $(Get-Date -Format HH:mm:ss)"
A @("shell", "am", "start", "-S", "-W", "-n", "$pkg/com.fa26ai71.adas.proto.ProtoActivity", "--es", "video", "clips/$name.mp4",
    "--es", "gps_csv", "clips/${name}_gps.csv", "--es", "demo", "1", "--es", "alert_stream", "media") | Out-Null   # media: recordable by the screen recorder
$t0 = Get-Date; $new = $null
while (((Get-Date) - $t0).TotalSeconds -lt 300) {
    Start-Sleep -Seconds 5
    $new = (Sh "ls $logRoot") | Where-Object { $_ -and ($before -notmatch [regex]::Escape($_.Trim())) } | Sort-Object | Select-Object -Last 1
    if ($new -and ((Sh "test -f $logRoot/$($new.Trim())/DONE && echo yes") -join "") -eq "yes") { break }
}
Write-Output "END $name $(Get-Date -Format HH:mm:ss)  (stop the screen recorder now)"
if ($new) {
    $dst = Join-Path $Dir "run"
    New-Item -ItemType Directory -Force $dst | Out-Null
    A @("pull", "$logRoot/$($new.Trim())/.", $dst) | Out-Null
    Sh "logcat -d -s AdasProto" | Set-Content (Join-Path $dst "logcat.txt") -Encoding utf8NoBOM
    $ev = Import-Csv (Join-Path $dst "events.csv") | Where-Object { $_.kind -like "alert_*" }
    Write-Output ("alerts: " + (($ev | Group-Object kind | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join " "))
    $s12 = (Get-Content (Join-Path $dst "events.csv") | Select-String "s12").Count
    Write-Output "s12 rows in events.csv: $s12   pulled -> $dst"
} else { Write-Output "no run folder found" }
