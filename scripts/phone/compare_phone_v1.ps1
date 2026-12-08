<#
amendment 74: on-device comparison OURS vs NAIVE on the A73 evaluation segments (app_fps_protocol_v1 amendment_74).

  OURS  = shipped stack + range v2m, ttc ekf_h, ttc_gate on40, lead geo_hold, onset_gate s12
  NAIVE = same stack + range app, ttc app, ttc_gate off, lead geo_hold, onset_gate off
Per segment the order alternates (odd OURS first, even NAIVE first). Gates before EVERY run (as abba_s12.ps1): unplugged, thermal status 0 and
skin <= 34 C held 120 s, battery >= 25 % (below: the script stops; charge and start again, finished runs are skipped).

  pwsh scripts/phone/compare_phone_v1.ps1 -Device 192.168.101.13:5555
  pwsh scripts/phone/compare_phone_v1.ps1 -DryRun
#>
param(
    [string]$Device = "",
    [string]$DataRoot = $(if ($env:ADAS_DATA_ROOT) { $env:ADAS_DATA_ROOT } else { "E:/adastest_data" }),
    [string]$Out = "",
    [string]$VideoDir = "E:/A73_raw/drive_20261004/raw/Movies/LaneTeach",
    [string[]]$Ids = @("20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
                       "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"),
    [int]$MinBattery = 25,
    [double]$CoolSkinC = 34.0,
    [int]$CoolStableS = 120,
    [int]$CoolMaxMin = 45,
    [int]$MaxAttempts = 2,
    [string]$WaitFlag = "",                     # addendum 74a: a run starts only while this file exists (owner confirms the fan is on)
    [string[]]$OnlyArms = @("OURS", "NAIVE"),   # amendment 77 parity run: -OnlyArms OURS
    [string[]]$ExtraEs = @(),                   # amendment 77 parity run: -ExtraEs two_tier=visual (key=value, added to every arm)
    [switch]$DryRun,
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { (Get-Command adb -ErrorAction SilentlyContinue).Source })
)
$ErrorActionPreference = "Stop"
$Ids = @($Ids | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })   # pwsh -File passes "a,b" as one string
if (-not $Out) { $Out = Join-Path $DataRoot "runs/compare_v1" }
$base = @{ lane_mode = "async"; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16_dd"; det_backend = "gpu"; gpu_opts = "tuned";
           lane_model = "ufldv2s800_a13d2_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_every = "speed";
           lane_smooth = "v2"; lead = "geo_hold" }
$arms = @{
    OURS  = @{ range = "v2m"; ttc = "ekf_h"; ttc_gate = "on40"; onset_gate = "s12" }
    NAIVE = @{ range = "app"; ttc = "app"; ttc_gate = "off"; onset_gate = "off" }
}
foreach ($kv in $ExtraEs) { $k, $v = $kv -split "=", 2; $base[$k] = $v }
$OnlyArms = @($OnlyArms | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$pkg = "com.fa26ai71.adastest"
$logRoot = "/sdcard/Android/data/$pkg/files/AdasTest"
$dev = if ($Device) { @("-s", $Device) } else { @() }
function A([string[]]$a) { $o = & $Adb @dev @a 2>&1; if ($LASTEXITCODE -ne 0) { throw "adb $($a -join ' '): $o" }; return $o }
function Sh([string]$c) { return @(& $Adb @dev shell $c 2>$null) }
function Batt { $b = Sh "dumpsys battery"; $g = { param($k) (($b | Select-String -Pattern "^\s+$k" | Select-Object -First 1).Line -split ":")[-1].Trim() }
    return @{ level = [int](& $g "level"); status = [int](& $g "status"); usb = (& $g "USB powered"); ac = (& $g "AC powered"); temp = [int](& $g "temperature") / 10.0 } }
function Wait-Unpowered {
    $said = $false
    while ($true) {
        $b = Batt
        if ($b.usb -ne "true" -and $b.ac -ne "true") { return }
        if (-not $said) { Write-Output "POWERED usb=$($b.usb) ac=$($b.ac): unplug the charger (checking every 30 s) $(Get-Date -Format HH:mm:ss)"; $said = $true }
        Start-Sleep -Seconds 30
    }
}
function Wait-Cool {
    $tc = Get-Date; $ok = 0
    while ($true) {
        $tsRaw = "$(@(Sh "dumpsys thermalservice | grep -m1 'Thermal Status:'")[0])"
        $skRaw = "$(@(Sh "dumpsys thermalservice | grep -m1 'mName=SKIN'")[0])"
        $valid = ($tsRaw -match '\d') -and ($skRaw -match 'mValue=[0-9.]+')
        $ts = if ($valid) { [int]($tsRaw -replace '\D', '') } else { -1 }
        $sk = if ($valid) { [double]($skRaw -replace '.*mValue=([0-9.]+).*', '$1') } else { [double]::NaN }
        $ok = if ($valid -and $ts -eq 0 -and $sk -le $CoolSkinC) { $ok + 1 } else { 0 }
        if ($ok -ge [math]::Ceiling($CoolStableS / 30) + 1) { return "thermal=$ts skin=$sk" }
        if (((Get-Date) - $tc).TotalMinutes -gt $CoolMaxMin) { throw "cool-down timeout after $CoolMaxMin min (thermal=$ts skin=$sk)" }
        Start-Sleep -Seconds 30
    }
}
function Push-File([string]$local) {
    $name = Split-Path $local -Leaf
    $have = (Sh "run-as $pkg ls -l files/clips/$name") -join " "
    if ($have -match [regex]::Escape($name) -and $have -match "\s$((Get-Item $local).Length)\s") { return $name }
    A @("push", $local, "/data/local/tmp/$name") | Out-Null
    A @("shell", "run-as $pkg sh -c 'mkdir -p files/clips && cp /data/local/tmp/$name files/clips/$name'") | Out-Null
    A @("shell", "rm -f /data/local/tmp/$name") | Out-Null
    return $name
}
function Gps-Csv([string]$id) {
    $src = Join-Path (Split-Path (Split-Path $VideoDir -Parent) -Parent) "Documents/LaneTeach/$id/gps.csv"
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "gps file $src does not exist" }
    $tmp = Join-Path ([IO.Path]::GetTempPath()) "gps_s12_$id.csv"
    $rows = @(Import-Csv -LiteralPath $src | Where-Object { $_.lat -and $_.lon } | ForEach-Object { "$($_.video_ms),$($_.speed_mps),$($_.speed_acc_mps),$($_.lat),$($_.lon),$($_.bearing_deg)" })
    if ($rows.Count -eq 0) { throw "gps file $src has no rows with lat / lon" }
    @("video_ms,speed_mps,speed_acc_mps,lat,lon,bearing_deg") + $rows | Set-Content -LiteralPath $tmp -Encoding utf8NoBOM
    return $tmp
}
function Run-One([string]$id, [string]$arm, [string]$clip, [string]$gpsName, [int]$dur, [string]$PrefetchClip = "") {
    $label = "${id}_$arm"
    $dst = Join-Path $Out $label
    if (Test-Path (Join-Path $dst "DONE")) { Write-Output "SKIP $label"; return }
    $es = @{} + $base
    foreach ($k in $arms[$arm].Keys) { $es[$k] = $arms[$arm][$k] }
    $es["gps_csv"] = "clips/$gpsName"
    $minFrames = [int][math]::Floor($dur * 2000 / 1200)
    for ($att = 1; $att -le $MaxAttempts; $att++) {
        Wait-Unpowered
        # push the next segment's clip while the phone cools down (no measured run is active; the cool gate below still applies)
        if ($PrefetchClip -and $att -eq 1) { $tp = Get-Date; Push-File $PrefetchClip | Out-Null; Write-Output ("  prefetch done in {0:n0} s" -f ((Get-Date) - $tp).TotalSeconds) }
        if ($WaitFlag) { $said = $false; while (-not (Test-Path -LiteralPath $WaitFlag)) { if (-not $said) { Write-Output "WAIT for $WaitFlag $(Get-Date -Format HH:mm:ss)"; $said = $true }; Start-Sleep -Seconds 15 } }
        $cs = Wait-Cool
        $b0 = Batt
        if ($b0.level -lt $MinBattery) { throw "battery $($b0.level) % < $MinBattery % before ${label}: charge the phone, then start again" }
        $before = (Sh "ls $logRoot") -join " "
        $extra = @("--es", "video", "clips/$clip", "--ei", "duration_s", "$dur")
        foreach ($k in $es.Keys) { $extra += @("--es", $k, "$($es[$k])") }
        Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
        Write-Output "RUN $label attempt $att $cs battery=$($b0.level)% $(Get-Date -Format HH:mm:ss)"
        A (@("shell", "am", "start", "-S", "-W", "-n", "$pkg/com.fa26ai71.adas.proto.ProtoActivity") + $extra) | Out-Null
        $t0 = Get-Date; $new = $null
        while (((Get-Date) - $t0).TotalSeconds -lt $dur + 240) {
            Start-Sleep -Seconds 10
            $new = (Sh "ls $logRoot") | Where-Object { $_ -and ($before -notmatch [regex]::Escape($_.Trim())) } | Sort-Object | Select-Object -Last 1
            if ($new -and (@(Sh "ls $logRoot/$($new.Trim())/DONE") -match "DONE")) { break }
        }
        $b1 = Batt
        $tmp = "$dst.attempt$att"
        if ($new) {
            New-Item -ItemType Directory -Force $tmp | Out-Null; A @("pull", "$logRoot/$($new.Trim())/.", $tmp) | Out-Null
            Sh "logcat -d -s tflite AdasProto" | Set-Content (Join-Path $tmp "logcat_tflite.txt") -Encoding utf8NoBOM
        }
        A @("shell", "am", "force-stop", $pkg) | Out-Null
        if ($new) {
            @("when,level,status,usb_powered,ac_powered,temp_c", "start,$($b0.level),$($b0.status),$($b0.usb),$($b0.ac),$($b0.temp)",
              "end,$($b1.level),$($b1.status),$($b1.usb),$($b1.ac),$($b1.temp)") | Set-Content (Join-Path $tmp "host_power.csv") -Encoding utf8NoBOM
        }
        $frames = if ($new -and (Test-Path (Join-Path $tmp "metrics.csv"))) { @(Get-Content (Join-Path $tmp "metrics.csv")).Count - 1 } else { 0 }
        $ok = $new -and (Test-Path (Join-Path $tmp "DONE")) -and $frames -ge $minFrames
        Write-Output ("  pulled {0} frames={1} (need {2}) battery {3}->{4}% complete={5}" -f $new, $frames, $minFrames, $b0.level, $b1.level, $ok)
        if ($ok) { Move-Item $tmp $dst; return }
    }
    Write-Output "  FAILED $label after $MaxAttempts attempts (attempt folders kept)"
}

$plan = @()
for ($i = 0; $i -lt $Ids.Count; $i++) {
    $order = if ($i % 2 -eq 0) { @("OURS", "NAIVE") } else { @("NAIVE", "OURS") }
    foreach ($arm in $order) { if ($arm -in $OnlyArms) { $plan += [pscustomobject]@{ Id = $Ids[$i]; Arm = $arm } } }
}
Write-Output "compare_v1: $($plan.Count) runs -> $Out"
if ($DryRun) {
    foreach ($p in $plan) {
        $es = @{} + $base; foreach ($k in $arms[$p.Arm].Keys) { $es[$k] = $arms[$p.Arm][$k] }
        Write-Output ("  DRY $($p.Id)_$($p.Arm): " + (($es.Keys | Sort-Object | ForEach-Object { "$_=$($es[$_])" }) -join " "))
    }
    exit 0
}
$m = (A @("shell", "getprop ro.product.model")) -join ""
if ($m -notmatch "A73|A736") { throw "device '$m' is not the A73" }
A @("shell", "svc power stayon false") | Out-Null
New-Item -ItemType Directory -Force $Out | Out-Null
for ($i = 0; $i -lt $Ids.Count; $i++) {
    $id = $Ids[$i]
    $clip = Join-Path $VideoDir "LaneTeach_$id.mp4"
    if (-not (Test-Path -LiteralPath $clip)) { throw "missing $clip" }
    $dur = [int][math]::Floor([double]((& ffprobe -v error -show_entries format=duration -of csv=p=0 $clip) -join "").Trim())
    $gps = Gps-Csv $id
    Push-File $clip | Out-Null            # no-op when the clip was prefetched
    $gpsName = Push-File $gps
    $next = if ($i + 1 -lt $Ids.Count) { Join-Path $VideoDir "LaneTeach_$($Ids[$i + 1]).mp4" } else { $null }
    $runs = @($plan | Where-Object { $_.Id -eq $id })
    for ($j = 0; $j -lt $runs.Count; $j++) {
        $pf = if ($next -and $j -eq $runs.Count - 1) { $next } else { "" }
        Run-One $id $runs[$j].Arm (Split-Path $clip -Leaf) $gpsName $dur $pf
    }
    Sh "run-as $pkg rm -f files/clips/LaneTeach_$id.mp4" | Out-Null      # keep phone storage free
    Remove-Item -LiteralPath $gps -Force -ErrorAction SilentlyContinue
}
Write-Output "compare_v1 DONE $(Get-Date -Format HH:mm:ss)"
