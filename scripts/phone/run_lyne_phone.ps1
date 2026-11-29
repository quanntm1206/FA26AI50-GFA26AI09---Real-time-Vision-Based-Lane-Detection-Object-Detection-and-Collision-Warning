<#
addendum 75c: Lyne-ADAS L1 pipeline on the A73 (apps/android/lynebench, LyneBenchActivity) over the 6 segments of amendment 74.

Per segment: copy LaneTeach_<seg>.mp4 + ego speed csv into the app's files/clips (adb push to /data/local/tmp, run-as cp), wait until the
phone runs on battery with >= MinBattery %, start the activity for the whole clip (ends at EOS), pull <external files>/LyneBench/<seg> to
<Out>/<seg>, remove the clip copy from the phone. A run that does not end at EOS is repeated once (attempt folders kept).

  pwsh -File scripts/phone/run_lyne_phone.ps1 [-Ids a,b] [-Out E:/adastest_data/runs/lyne_phone]
#>
param(
    [string]$Out = "E:/adastest_data/runs/lyne_phone",
    [string]$VideoDir = "E:/A73_raw/drive_20261004/raw/Movies/LaneTeach",
    [string]$EgoDir = "E:/week_runs/ego",
    [string]$Calib = "E:/week_runs/a58/calib_a73_t11.json",
    [string[]]$Ids = @("20261004_082052", "20261004_092055", "20261004_105903", "20261004_113904", "20261004_124656", "20261004_132657"),
    [int]$MinBattery = 25,
    [int]$MaxAttempts = 2
)
$ErrorActionPreference = "Stop"
$Ids = @($Ids | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$pkg = "com.fa26ai71.lynebench"
$ext = "/sdcard/Android/data/$pkg/files/LyneBench"
$fy = 2663.15771484375 * 1920 / 4000
$cal = Get-Content -Raw $Calib | ConvertFrom-Json
New-Item -ItemType Directory -Force $Out | Out-Null

function Sh([string]$c) { & adb shell $c 2>&1 }
function Batt {
    $d = (Sh "dumpsys battery") -join "`n"
    [pscustomobject]@{ level = [int]([regex]::Match($d, "level: (\d+)").Groups[1].Value)
                       ac = [regex]::Match($d, "AC powered: (\w+)").Groups[1].Value; usb = [regex]::Match($d, "USB powered: (\w+)").Groups[1].Value
                       temp = [int]([regex]::Match($d, "temperature: (\d+)").Groups[1].Value) / 10.0 }
}
function Wait-Battery {
    $said = $false
    while ($true) {
        $b = Batt
        if ($b.ac -eq "false" -and $b.usb -eq "false" -and $b.level -ge $MinBattery) { return $b }
        if (-not $said) { Write-Output "WAIT battery-only >= $MinBattery % (now $($b.level) % ac=$($b.ac) usb=$($b.usb)) $(Get-Date -Format HH:mm:ss)"; $said = $true }
        Start-Sleep -Seconds 30
    }
}
function Push-Clip([string]$local) {
    $name = Split-Path $local -Leaf
    $have = (Sh "run-as $pkg ls -l files/clips/$name") -join " "
    if ($have -match "\s$((Get-Item $local).Length)\s") { return }
    & adb push $local "/data/local/tmp/$name" | Out-Null
    Sh "run-as $pkg sh -c 'mkdir -p files/clips && cp /data/local/tmp/$name files/clips/$name' && rm -f /data/local/tmp/$name" | Out-Null
}

foreach ($id in $Ids) {
    $dst = Join-Path $Out $id
    if (Test-Path (Join-Path $dst "DONE")) { Write-Output "SKIP $id"; continue }
    $clip = Join-Path $VideoDir "LaneTeach_$id.mp4"
    $ego = Join-Path $EgoDir "a73_$id.csv"
    $tp = Get-Date; Push-Clip $clip; Push-Clip $ego
    Write-Output ("PUSH {0} in {1:n0} s" -f $id, ((Get-Date) - $tp).TotalSeconds)
    $c = $cal.$id
    for ($att = 1; $att -le $MaxAttempts; $att++) {
        $run = "${id}_a$att"
        $b0 = Wait-Battery
        Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
        Write-Output "RUN $run battery=$($b0.level)% temp=$($b0.temp) $(Get-Date -Format HH:mm:ss)"
        & adb shell am start -S -W -n "$pkg/com.fa26ai71.lynebench.LyneBenchActivity" --es video "clips/LaneTeach_$id.mp4" --es speed_csv "clips/a73_$id.csv" `
            --es fy ("{0:F4}" -f $fy) --es v0 "$($c.v0)" --es cam_h "$($c.H)" --es duration_s 0 --es run $run | Out-Null
        $t0 = Get-Date
        while (((Get-Date) - $t0).TotalMinutes -lt 60) {
            Start-Sleep -Seconds 20
            if (@(Sh "ls $ext/$run/DONE") -match "DONE$") { break }
        }
        $tmp = "$dst.attempt$att"
        New-Item -ItemType Directory -Force $tmp | Out-Null
        & adb pull "$ext/$run/." $tmp | Out-Null
        Sh "logcat -d -s LyneBench:* InferenceScheduler:* DetectorProvider:* LiteRtEngine:* AndroidRuntime:E" | Set-Content (Join-Path $tmp "logcat.txt") -Encoding utf8NoBOM
        & adb shell am force-stop $pkg
        $why = if (Test-Path (Join-Path $tmp "DONE")) { (Get-Content (Join-Path $tmp "DONE") -Raw).Trim() } else { "none" }
        $b1 = Batt
        @("when,level,ac,usb,temp_c", "start,$($b0.level),$($b0.ac),$($b0.usb),$($b0.temp)", "end,$($b1.level),$($b1.ac),$($b1.usb),$($b1.temp)") |
            Set-Content (Join-Path $tmp "host_power.csv") -Encoding utf8NoBOM
        Write-Output ("  end={0} battery {1}->{2}% {3:n1} min" -f $why, $b0.level, $b1.level, ((Get-Date) - $t0).TotalMinutes)
        if ($why -eq "eos") { Move-Item $tmp $dst; break }
    }
    Sh "run-as $pkg rm -f files/clips/LaneTeach_$id.mp4 files/clips/a73_$id.csv" | Out-Null     # our own copies, keeps phone storage free
}
Write-Output "ALL DONE $(Get-Date -Format HH:mm:ss)"
