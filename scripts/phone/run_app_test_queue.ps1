<#
AdasTest queue for app_test_protocol_v1 (docs/reports/app/app_test_protocol_v1.json): groups A, B, C, E on the A73.
  pwsh scripts/phone/run_app_test_queue.ps1 -Group A -Device 192.168.101.13:5555
  pwsh scripts/phone/run_app_test_queue.ps1 -Group B -Device 192.168.101.13:5555 -Variants R0,R1,R2,T1,T2
  # amendment 4: F16 = F15 + the offline winner combination, passed at run time (F15 control and F16, 3 rounds, round 2 reversed)
  pwsh scripts/phone/run_app_test_queue.ps1 -Group P -Device 192.168.101.13:5555 -Variants F15,F16 -Rounds 3 -F16Extras @{ lane_smooth = "v3"; lane_curve = "on"; lane_source = "hud"; lane_every_max = "4"; box_smooth = "on" }
  # amendment 4b: the lane row filter / occlusion candidates are extras too, e.g. -F16Extras @{ lane_rowfilter = "on"; lane_occlusion = "on" }
  # amendment 5 (S1c): the TTC gate is an extra too, e.g. -F16Extras @{ lead_debounce = "on27"; ttc_gate = "on" } (events.csv gets warning rows in every run)
  # amendment_5c (S1d): ttc_gate = "on40" (range <= 40 m + TTC dropped above a 25 m/s closing speed), e.g. F19 = F17 extras + @{ ttc_gate = "on40"; lead_debounce = "on27" }
  # amendment 5 (CI): the cut-in warning is an extra too, e.g. -F16Extras @{ cutin = "on" } (events.csv gets kind "cutin" rows)
  # amendment 5 (SD, HS): the wider decoder window and the display-only HUD lane smoothing are extras too, e.g. -F16Extras @{ lane_window = "2" } or @{ lane_hud_smooth = "on" }
  # amendment 6 (VP): the vanishing-point lane plausibility filter is an extra too, e.g. -F16Extras @{ lane_vp = "on" } (lanes.csv has the vp_x / vp_y columns in every run with lane_log)
  # amendment 6 (VL, CAL): the virtual-lane display fallback and its calibration are extras too: -F16Extras @{ lane_virtual = "on" } (VL = VP + the fallback, so the lane_vp filter runs too)
  # and @{ lane_vp = "on"; lane_virtual = "on"; vl_cal = '{"vp_x":640,"vp_y":324,"x_left":420,"x_right":880,"image_w":1280,"image_h":720}' } (vl_cal = the json of the setup screen, or the path of a file with it;
  # it overrides the calibration stored on the phone; without it the stored one is used, else the car-width geometry; run.json / headless.json log lane_vp, lane_virtual and the calibration used)
Every run: wait for the battery (>= 20 % or charged back to >= 90 %, asks the user), cool down (thermal NONE + SKIN <= 34 C held
120 s; skipped for group B accuracy runs), launch AdasTest headless, poll DONE, pull the run folder to <Out>/<group>/<label>,
write host_power.csv (dumpsys battery at start / end). Existing labels are skipped, so the queue can be restarted.
#>
param(
    [ValidateSet("A", "A4", "B", "C", "E", "P", "T")] [string]$Group = "A",
    [string]$Device = "",                       # adb serial or ip:port (Wi-Fi); "" = the only device
    # data root (handoff 2026-11-12): $env:ADAS_DATA_ROOT on a new machine, E:/adastest_data on the original PC
    [string]$DataRoot = $(if ($env:ADAS_DATA_ROOT) { $env:ADAS_DATA_ROOT } else { "E:/adastest_data" }),
    [string]$Out = "",
    [string]$Clip20 = "D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4",   # may be absent: the phone copy is used when its sha256 matches
    [string]$Clip10 = "D:/FA26AI71_d4/phone_e5/clips/a73_130656_10min.mp4",
    [string]$KittiDir = "",
    [string[]]$Variants = @("R0", "R1", "R2", "T1", "T2"),
    [string]$LaneWinner = "",                   # A4 / C: lane model chosen by Q1
    [string]$DetWinner = "544x960_fp16",        # C: detector variant chosen by Q1
    [string]$Best = "",                         # B / C: "range=<x>,ttc=<y>" chosen by Q2
    [string[]]$Seqs = @(),                      # B: only these KITTI sequences (protocol v2 dev / eval split)
    [string]$Tag = "",                          # B: label prefix / output sub-folder (e.g. v2dev)
    [double]$CoolSkinC = 34.0,
    [int]$CoolStableS = 120,
    [int]$CoolMaxMin = 45,
    [int]$MaxAttempts = 4,
    [int]$Rounds = 3,                           # P: rounds per variant
    [string]$FpsLane = "",                      # P: lane model replacing the student in F2-F10 (amendment 1 lane_rule), e.g. clrnet800_rfs
    [hashtable]$FpsOverride = @{},              # P: extra keys for F2-F10 (e.g. @{ gpu_backend = "opencl" } once F9 decides)
    [hashtable]$BExtras = @{},                  # B: extra keys added to every KITTI run (e.g. @{ ttc_gate = "on40" }); clip extras still win
    [hashtable]$F16Extras = $null,              # P: F16 = F15 + these extras (keys lane_curve, lane_smooth, lane_source, lane_every_max, box_smooth, lane_rowfilter, lane_occlusion, lead_debounce, ttc_gate, cutin, lane_window, lane_hud_smooth, lane_vp, lane_virtual, vl_cal); required with F16
    [ValidateSet(600, 1200)] [int]$DurationP = 1200,  # P: 1200 = clip_20min (protocol); 600 = clip_10min (amendment 9 screening sweep); not used by T
    [string[]]$Segments = @(),                  # T: local LaneTeach_<id>.mp4 paths (amendment 37 tier 2); gps from <drive>/raw/Documents/LaneTeach/<id>/gps.csv
    [string]$TExtrasJson = "",                  # T: json object of run extras (the default stack), merged on top of the F16 base like the P F16 extras
    [datetime]$StopAt = [datetime]::MaxValue,   # do not start a run that would end after this time (phone needed back); exits the queue
    [string]$Adb = $(if ($env:ADB) { $env:ADB } else { (Get-Command adb).Source })
)
$ErrorActionPreference = "Stop"
# amendment 4: F16 = F15 + the offline winner combination. It is passed at run time and never guessed: refuse to start without it, and
# refuse keys / values the app would ignore or reject (a 20-minute phone run must not be wasted on a typo). Keys and values are case-sensitive.
$F16Keys = @("lane_curve", "lane_smooth", "lane_source", "lane_every_max", "box_smooth", "lane_rowfilter", "lane_occlusion", "lead_debounce", "ttc_gate", "cutin", "lane_window", "lane_hud_smooth", "lane_vp", "lane_virtual", "vl_cal", "range", "ttc", "lead_ext", "fps_cap", "det_schedule", "det_every", "lane_every", "lane_exist_margin", "lane_grow", "lead_hold_recheck", "htp_perf", "gps_csv", "lane_model", "thermal_policy", "lead", "tracker", "det_variant")
$F16Values = @{ lane_curve = @("off", "on"); lane_smooth = @("v1", "v2", "v3"); lane_source = @("last", "hud")
                lane_every_max = @("0", "2", "3", "4", "5", "6", "7", "8"); box_smooth = @("off", "on")
                lane_rowfilter = @("off", "on"); lane_occlusion = @("off", "on"); lead_debounce = @("off", "on", "on27"); ttc_gate = @("off", "on", "on40", "on40e"); cutin = @("off", "on"); lead_ext = @("off", "p1", "p1b")
                lane_window = @("1", "2", "3"); lane_hud_smooth = @("off", "on"); lane_vp = @("off", "on"); lane_virtual = @("off", "on")
                range = @("app", "v2m", "fuc"); ttc = @("app", "ls5", "ekf_h")  # amendment 6c: run_config range / ttc (F22)
                # amendment 9 (frequency sweep): fixed frame cap, detector schedule / interval, lane interval
                fps_cap = @("0", "5", "8", "10", "12", "15"); det_schedule = @("off", "adaptive", "fixed"); det_every = @("1", "2", "3"); lane_every = @("speed", "3", "5", "8")
                lane_exist_margin = @("0", "0.5", "1", "2", "3"); lane_grow = @("0.3", "1"); lead_hold_recheck = @("off", "on"); gps_csv = @("clips/gps_clip20.csv"); lane_model = @("ufldv2s800_htp", "ufldv2s800_a12d1_htp", "ufldv2s800_a13d2_htp"); htp_perf = @("burst", "sustained_high_performance", "high_performance", "balanced"); thermal_policy = @("app_v9", "app_v10"); lead = @("app", "geo", "geo_hold"); tracker = @("simple", "bt", "bt_k"); det_variant = @("544x960_fp16_dd", "448x800_fp16_dd") }  # amendment 35: detector input size
# amendment 6 (CAL): vl_cal is the calibration json of the setup screen (or the path of a file holding it). It is checked here as the app checks it
# (VirtualLaneCalibration.Result.fromJson: the six numbers, vp_y above the bottom row, x_left < x_right; "created" optional) and returned as compact
# single-line json, because the value travels through adb to the phone's shell (see Run-One).
function Resolve-VlCal([string]$value) {
    $text = $value.Trim()
    if (-not $text.StartsWith("{")) {
        if (-not (Test-Path -LiteralPath $text -PathType Leaf)) { throw "-F16Extras vl_cal '$value' is neither a json object nor an existing file" }
        $text = Get-Content -LiteralPath $text -Raw -Encoding utf8
    }
    try { $c = $text | ConvertFrom-Json -ErrorAction Stop } catch { throw "-F16Extras vl_cal is not valid json: $($_.Exception.Message)" }
    $num = @{}
    foreach ($k in @("vp_x", "vp_y", "x_left", "x_right", "image_w", "image_h")) {
        if (-not ($c.PSObject.Properties.Name -contains $k)) { throw "-F16Extras vl_cal lacks '$k'" }
        $v = 0.0
        if (-not [double]::TryParse("$($c.$k)", [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$v) -or [double]::IsNaN($v) -or [double]::IsInfinity($v)) {
            throw "-F16Extras vl_cal '$k' is not a number: $($c.$k)"
        }
        $num[$k] = $v
    }
    if ($num.image_w -le 0 -or $num.image_h -le 0 -or $num.image_w -ne [math]::Floor($num.image_w) -or $num.image_h -ne [math]::Floor($num.image_h)) { throw "-F16Extras vl_cal image_w / image_h must be positive integers" }
    if ($num.vp_y -ge $num.image_h) { throw "-F16Extras vl_cal vp_y $($num.vp_y) is not above the bottom row $($num.image_h)" }
    if ($num.x_left -ge $num.x_right) { throw "-F16Extras vl_cal x_left $($num.x_left) must be left of x_right $($num.x_right)" }
    return ($c | ConvertTo-Json -Compress)
}
$wantF16 = ($Group -eq "P") -and (@(($Variants -join ",").Split(",") | ForEach-Object { $_.Trim() }) -contains "F16")
if ($wantF16) {
    if (-not $F16Extras -or $F16Extras.Count -eq 0) {
        throw "variant F16 needs -F16Extras (the offline winner combination), e.g. -F16Extras @{ lane_smooth = 'v3'; lane_curve = 'on' }; keys: $($F16Keys -join ', ')"
    }
    foreach ($k in @($F16Extras.Keys)) {
        if ($F16Keys -cnotcontains "$k") { throw "-F16Extras key '$k' is not one of: $($F16Keys -join ', ')" }
        if ("$k" -ceq "vl_cal") { $F16Extras[$k] = Resolve-VlCal "$($F16Extras[$k])"; continue }
        $allowed = $F16Values["$k"]
        if ($allowed -cnotcontains "$($F16Extras[$k])") { throw "-F16Extras $k = '$($F16Extras[$k])' is not one of: $($allowed -join ', ')" }
    }
}
# amendment 37 tier 2 (Group T): same key / value checks as the F16 extras; gps_csv is overridden per segment, so it is not checked here
$TExtras = @{}
if ($Group -eq "T") {
    if (-not $Segments -or $Segments.Count -eq 0) { throw "Group T needs -Segments (local LaneTeach_<id>.mp4 paths)" }
    if (-not $TExtrasJson -or -not (Test-Path -LiteralPath $TExtrasJson -PathType Leaf)) { throw "Group T needs -TExtrasJson (an existing json object file), got '$TExtrasJson'" }
    $parsed = Get-Content -LiteralPath $TExtrasJson -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable
    if ($parsed -isnot [hashtable]) { throw "-TExtrasJson $TExtrasJson must hold a json object" }
    foreach ($k in @($parsed.Keys)) {
        if ($F16Keys -cnotcontains "$k") { throw "-TExtrasJson key '$k' is not one of: $($F16Keys -join ', ')" }
        if ("$k" -ceq "gps_csv") { continue }
        if ("$k" -ceq "vl_cal") { $vc = $parsed[$k]; $TExtras[$k] = Resolve-VlCal $(if ($vc -is [string]) { $vc } else { $vc | ConvertTo-Json -Compress }); continue }
        $allowed = $F16Values["$k"]
        if ($allowed -cnotcontains "$($parsed[$k])") { throw "-TExtrasJson $k = '$($parsed[$k])' is not one of: $($allowed -join ', ')" }
        $TExtras[$k] = "$($parsed[$k])"
    }
    $probe = Get-Command ffprobe -ErrorAction SilentlyContinue
    if (-not $probe) { throw "ffprobe not found on PATH (Group T needs it for duration_s)" }
    foreach ($s in $Segments) {
        if (-not (Test-Path -LiteralPath $s -PathType Leaf)) { throw "segment $s does not exist" }
        if ((Split-Path $s -Leaf) -notmatch '^LaneTeach_(.+)\.mp4$') { throw "segment $s is not named LaneTeach_<id>.mp4" }
        $gp = Join-Path (Split-Path (Split-Path (Split-Path $s -Parent) -Parent) -Parent) "Documents/LaneTeach/$($Matches[1])/gps.csv"
        if (-not (Test-Path -LiteralPath $gp -PathType Leaf)) { throw "gps file $gp for segment $s does not exist" }
    }
}
if (-not $Out) { $Out = Join-Path $DataRoot "runs" }
if (-not $KittiDir) { $KittiDir = Join-Path $DataRoot "kitti_replay" }
# sha256 of the clips that travel on the phone (docs/reports/app/data_manifest.json)
$KnownClipSha = @{
    "a73_130656_20min.mp4" = "1d3620103a93b37e310db5c10556d52c5ac2dd7edd080a33562041234b066203"
    "a73_130656_10min.mp4" = "49adab0d6b616232d88534743083dfa11d22f41dce597cdd67538f8d3833b67d"
}
$script:failedRuns = 0
$pkg = "com.fa26ai71.adastest"
$logRoot = "/sdcard/Android/data/$pkg/files/AdasTest"
$dev = if ($Device) { @("-s", $Device) } else { @() }
function A([string[]]$a) { $o = & $Adb @dev @a 2>&1; if ($LASTEXITCODE -ne 0) { throw "adb $($a -join ' '): $o" }; return $o }
function Sh([string]$c) { return @(& $Adb @dev shell $c 2>$null) }
function Batt { $b = Sh "dumpsys battery"; $g = { param($k) (($b | Select-String -Pattern "^\s+$k" | Select-Object -First 1).Line -split ":")[-1].Trim() }
    return @{ level = [int](& $g "level"); status = [int](& $g "status"); usb = (& $g "USB powered"); ac = (& $g "AC powered"); temp = [int](& $g "temperature") / 10.0 } }
$Variant = @{ R0 = @("app", "app"); R1 = @("v2m", "app"); R2 = @("fuc", "app"); T1 = @("app", "ls5"); T2 = @("app", "ekf_h")
              # app_test_protocol_v2 candidates (range, ttc, lead)
              V0 = @("v2m", "ekf_h", "app"); V1 = @("v2m", "ekf_h", "geo"); V2 = @("v2m", "ekf_h", "geo_hold")
              F0 = @("fuc", "ekf_h", "app"); F1 = @("fuc", "ekf_h", "geo"); F2 = @("fuc", "ekf_h", "geo_hold") }

# extras of a run: the base keys, then the variant's keys on top (a variant may replace a base key, e.g. F15 / F16 det_variant)
function Merge-Es([hashtable]$base, [hashtable]$over) {
    $m = @{} + $base
    foreach ($k in $over.Keys) { $m[$k] = $over[$k] }
    return $m
}

function Wait-Battery {
    $b = Batt
    if ($b.level -ge 20) { return }
    Write-Output "BATTERY $($b.level) % < 20 %: plug the charger in (checking every 5 min, resume at >= 90 %) $(Get-Date -Format HH:mm:ss)"
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Seconds 300
        $b = Batt
        if ($b.level -ge 90) { Write-Output "battery $($b.level) %: unplug the charger now; resuming after cool-down"; Start-Sleep -Seconds 60; return }
        if (((Get-Date) - $t0).TotalHours -gt 12) { throw "no charging for 12 h: stopping (report the finished part)" }
        Write-Output "  battery $($b.level) % status $($b.status) (2 = charging)"
    }
}

# measured runs are battery only (protocol conditions.power): never start while USB or a charger powers the phone
function Wait-Unpowered {
    $said = $false
    while ($true) {
        $b = Batt
        if ($b.usb -ne "true" -and $b.ac -ne "true") { return }
        if (-not $said) { Write-Output "POWERED usb=$($b.usb) ac=$($b.ac): unplug the USB cable / charger (checking every 30 s) $(Get-Date -Format HH:mm:ss)"; $said = $true }
        Start-Sleep -Seconds 30
    }
}

function Wait-Cool {
    $tc = Get-Date; $ok = 0
    while ($true) {
        $tsRaw = "$(@(Sh "dumpsys thermalservice | grep -m1 'Thermal Status:'")[0])"
        $skRaw = "$(@(Sh "dumpsys thermalservice | grep -m1 'mName=SKIN'")[0])"
        # an empty reading (adb hiccup) must not count as cool (review 2026-11-12)
        $valid = ($tsRaw -match '\d') -and ($skRaw -match 'mValue=[0-9.]+')
        $ts = if ($valid) { [int]($tsRaw -replace '\D', '') } else { -1 }
        $sk = if ($valid) { [double]($skRaw -replace '.*mValue=([0-9.]+).*', '$1') } else { [double]::NaN }
        $ok = if ($valid -and $ts -eq 0 -and $sk -le $CoolSkinC) { $ok + 1 } else { 0 }
        if ($ok -ge [math]::Ceiling($CoolStableS / 30) + 1) { return "thermal=$ts skin=$sk" }
        if (((Get-Date) - $tc).TotalMinutes -gt $CoolMaxMin) { return "cool-down timeout thermal=$ts skin=$sk" }
        Start-Sleep -Seconds 30
    }
}

function Push-Clip([string]$local) {
    $name = Split-Path $local -Leaf
    if (-not (Test-Path $local)) {
        # new machine without the clip: use the copy inside the app (files/clips) when it is there and, if known, its sha256 matches
        $have = (Sh "run-as $pkg ls files/clips/$name") -join " "
        if ($have -notmatch [regex]::Escape($name)) { throw "clip $name is neither at $local nor on the phone (files/clips)" }
        if ($KnownClipSha.ContainsKey($name)) {
            $sha = ((Sh "run-as $pkg sha256sum files/clips/$name") -join " ").Split(" ")[0]
            if ($sha -ne $KnownClipSha[$name]) { throw "phone clip $name sha256 $sha != $($KnownClipSha[$name])" }
        } else { Write-Output "  WARN phone clip $name used without a known sha256" }
        return $name
    }
    $have = (Sh "run-as $pkg ls -l files/clips/$name") -join " "
    if ($have -match [regex]::Escape($name) -and $have -match "\s$((Get-Item $local).Length)\s") { return $name }
    A @("push", $local, "/data/local/tmp/$name") | Out-Null
    A @("shell", "run-as $pkg sh -c 'mkdir -p files/clips && cp /data/local/tmp/$name files/clips/$name'") | Out-Null
    A @("shell", "rm -f /data/local/tmp/$name") | Out-Null
    return $name
}

function Run-One([string]$label, [string]$clip, [hashtable]$es, [int]$durationS, [bool]$cool, [int]$minFrames) {
    $dst = Join-Path (Join-Path $Out $Group) $label
    if (Test-Path (Join-Path $dst "DONE")) { Write-Output "SKIP $label"; return }
    for ($att = 1; $att -le $MaxAttempts; $att++) {
        Wait-Battery
        Wait-Unpowered
        $cs =if ($cool) { Wait-Cool } else { "no cool-down (accuracy run)" }
        if ((Get-Date).AddSeconds($durationS + 240) -gt $StopAt) { Write-Output "STOPAT $StopAt reached before $label $(Get-Date -Format HH:mm:ss)"; exit 0 }
        $b0 = Batt
        $before = (Sh "ls $logRoot") -join " "
        $extra = @("--es", "video", "clips/$clip", "--ei", "duration_s", "$durationS")
        foreach ($k in $es.Keys) {
            $v = "$($es[$k])"
            # amendment 6 (CAL): vl_cal is json. adb hands the words to the phone's shell, which would strip the double quotes, so the value goes in
            # single quotes; the inner double quotes get a backslash for the Windows command line unless pwsh already escapes them (Standard mode)
            if ($k -ceq "vl_cal") { $v = if ($PSNativeCommandArgumentPassing -eq "Standard") { "'$v'" } else { "'" + ($v -replace '"', '\"') + "'" } }
            $extra += @("--es", $k, $v)
        }
        Sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; logcat -c" | Out-Null
        Write-Output "RUN $label attempt $att $cs battery=$($b0.level)% usb=$($b0.usb) $(Get-Date -Format HH:mm:ss)"
        A (@("shell", "am", "start", "-S", "-W", "-n", "$pkg/com.fa26ai71.adas.proto.ProtoActivity") + $extra) | Out-Null
        $t0 = Get-Date; $new = $null
        while (((Get-Date) - $t0).TotalSeconds -lt $durationS + 240) {
            Start-Sleep -Seconds 10
            $new = (Sh "ls $logRoot") | Where-Object { $_ -and ($before -notmatch [regex]::Escape($_.Trim())) } | Sort-Object | Select-Object -Last 1
            if ($new -and (@(Sh "ls $logRoot/$($new.Trim())/DONE") -match "DONE")) { break }
        }
        $b1 = Batt
        $tmp = "$dst.attempt$att"
        if ($new) {
            New-Item -ItemType Directory -Force $tmp | Out-Null; A @("pull", "$logRoot/$($new.Trim())/.", $tmp) | Out-Null
            # amendment 1: GPU delegate init lines (backend, delegated node count) of this run
            Sh "logcat -d -s tflite" | Set-Content (Join-Path $tmp "logcat_tflite.txt") -Encoding utf8NoBOM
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
    $script:failedRuns++
}

$m = (A @("shell", "getprop ro.product.model")) -join ""
if ($m -notmatch "A73|A736") { throw "device '$m' is not the A73" }
A @("shell", "svc power stayon false") | Out-Null
if ($Tag) { $Out = Join-Path $Out $Tag }
New-Item -ItemType Directory -Force (Join-Path $Out $Group) | Out-Null

switch ($Group) {
    "A" {
        $c = Push-Clip $Clip20
        $cfg = [ordered]@{ A1 = @{ lane = "off" }; A2 = @{ lane_model = "clrnet800_rfs" }; A3 = @{ lane_model = "ufldv2s800_gpu" } }
        $orders = @(@("A1", "A2", "A3"), @("A3", "A2", "A1"), @("A1", "A2", "A3"))
        for ($r = 1; $r -le 3; $r++) {
            foreach ($k in $orders[$r - 1]) {
                $es = @{ thermal_policy = "app"; lane_mode = "async"; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16"; det_backend = "gpu"; gpu_opts = "tuned" } + $cfg[$k]
                Run-One "${k}_r$r" $c $es 1200 $true 2000
            }
        }
    }
    "A4" {
        if (-not $LaneWinner) { throw "-LaneWinner needed" }
        $c = Push-Clip $Clip20
        for ($r = 1; $r -le 3; $r++) {
            Run-One "A4_r$r" $c @{ thermal_policy = "app"; lane_mode = "async"; lane_model = $LaneWinner; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16_dd"; det_backend = "gpu"; gpu_opts = "tuned" } 1200 $true 2000
        }
    }
    "B" {
        $man = Get-Content (Join-Path $KittiDir "kitti_replay_manifest.json") -Raw | ConvertFrom-Json
        # -Seqs 0000,0001 arrives as integers from the command line: compare as 4-digit sequence ids
        $want = @(($Seqs -join ",").Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ } | ForEach-Object { "{0:D4}" -f [int]$_ })
        $clips = @($man.clips | Where-Object { -not $want -or $want -contains $_.seq })
        if (-not $clips) { throw "no KITTI clip matches -Seqs $($Seqs -join ",")" }
        foreach ($clip in $clips) { Push-Clip (Join-Path $KittiDir $clip.file) | Out-Null }
        $vs = @(($Variants -join ",").Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        foreach ($v in $vs) { if (-not $Variant.ContainsKey($v)) { throw "unknown variant $v" } }
        if ($Best) { $vs += "BEST" }
        foreach ($v in $vs) {
            $rt = if ($v -eq "BEST") { $p = @{}; $Best.Split(",") | ForEach-Object { $kv = $_.Split("="); $p[$kv[0]] = $kv[1] }; @($p["range"], $p["ttc"]) } else { $Variant[$v] }
            foreach ($clip in $clips) {
                $es = @{ det_model = "yolo11n_tflite_544x960"; det_variant = $DetWinner; det_backend = "gpu"; gpu_opts = "tuned"; range = $rt[0]; ttc = $rt[1] }  # -DetWinner (default 544x960_fp16 = earlier runs unchanged)
                if ($rt.Count -gt 2) { $es["lead"] = $rt[2] }
                foreach ($k in $BExtras.Keys) { $es[$k] = $BExtras[$k] }
                foreach ($p in $clip.extras.PSObject.Properties) { $es[$p.Name] = $p.Value }
                Run-One "$Tag${v}_$($clip.seq)" $clip.file $es ([int]($clip.n_frames / 2) + 120) $false ([int]($clip.n_frames * 0.99))
            }
        }
    }
    "C" {
        if (-not $LaneWinner -or -not $Best) { throw "-LaneWinner and -Best needed" }
        $c = Push-Clip $Clip10
        foreach ($v in @($Variants) + "BEST") {
            $rt = if ($v -eq "BEST") { $p = @{}; $Best.Split(",") | ForEach-Object { $kv = $_.Split("="); $p[$kv[0]] = $kv[1] }; @($p["range"], $p["ttc"]) } else { $Variant[$v] }
            $es = @{ thermal_policy = "app"; lane_mode = "async"; lane_model = $LaneWinner; det_model = "yolo11n_tflite_544x960"; det_variant = $DetWinner; det_backend = "gpu"; gpu_opts = "tuned"; range = $rt[0]; ttc = $rt[1]; cam_h = "1.5" }
            Run-One "C_$v" $c $es 600 $true 1000
        }
    }
    "P" {
        # app_fps_protocol_v1 variants on clip_20min, 1200 s; -Variants F0,F2,F3,F4 [-Rounds 3]; round 2 reversed
        $c = if ($DurationP -eq 600) { Push-Clip $Clip10 } else { Push-Clip $Clip20 }
        $minP = if ($DurationP -eq 600) { 1000 } else { 2000 }
        $base = @{ lane_mode = "async"; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16"; det_backend = "gpu"; gpu_opts = "tuned" }
        $fps = @{ F0 = @{ lane_model = "clrnet800_rfs"; thermal_policy = "app" }; F1 = @{ lane_model = "clrnet800_rfs"; thermal_policy = "uncapped" }
                  F2 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app" }; F2U = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "uncapped" }
                  F3 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app"; replay_pipeline = "on" }
                  F4 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app_v8"; replay_pipeline = "on" }
                  F4F = @{ lane_model = "ufldv2s800_gpu_fp32"; thermal_policy = "app_v8"; replay_pipeline = "on" }
                  # amendment 1 (lane model of F2-F10 per its lane_rule: -FpsLane replaces ufldv2s800_gpu when the student fails G1)
                  F7 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app_v8"; replay_pipeline = "on"; det_schedule = "adaptive" }
                  F8 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app_v8"; replay_pipeline = "on"; det_schedule = "fixed"; det_every = "3" }
                  F9 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app_v8"; replay_pipeline = "on"; det_schedule = "adaptive"; gpu_backend = "opencl" }
                  F10 = @{ lane_model = "ufldv2s800_gpu"; thermal_policy = "app_v8"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_every = "5" }
                  # amendment 1c: F7 with the student QDQ on the Hexagon HTP (needs the HTP APK, onnxruntime-android-qnn); F11U = same, uncapped
                  F11 = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v8"; replay_pipeline = "on"; det_schedule = "adaptive" }
                  F11U = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "uncapped"; replay_pipeline = "on"; det_schedule = "adaptive" }
                  # amendment 1e: F11 with the raised caps (app_v9 20 / 17 / 12 / 5) and the lane cleaner + smoother APK (1d)
                  F12 = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive" }
                  # amendment 1g: F12 with the lane spaced by ego speed (one lane per ~3 m, N 2..8, policy spacing wins when larger)
                  # amendment 2: F12L = F12 + lanes.csv only (control of the per-frame G3); F13 = F12 + lane_smooth v2 (hold, length smoothing,
                  # HUD interpolation; lanes.csv on) + lane_every speed. Redefines 1g F13 before any F13 run.
                  F12L = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_log = "on" }
                  F13 = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_every = "speed"; lane_smooth = "v2" }
                  # amendment 3: F0L = F0 (CLRNet RFS on the phone) + lanes.csv: app-path ceiling of the per-frame G3;
                  # F12S = F12 + lane_smooth v2 only (lane_every 0): separates the smoother from the speed spacing of F13
                  F0L = @{ lane_model = "clrnet800_rfs"; thermal_policy = "app"; lane_log = "on" }
                  F12S = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_smooth = "v2" }
                  # amendment 4: F15 = F13 + the detector D-d (det_variant 544x960_fp16_dd; replaces the base det_variant), baseline of the
                  # lane / box candidates. F16 = F15 + the offline winner combination from -F16Extras, added below (not a fixed entry).
                  F15 = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_every = "speed"; lane_smooth = "v2"; det_variant = "544x960_fp16_dd" } }
        if ($FpsLane) { foreach ($k in @($fps.Keys)) { if ($k -ne "F0" -and $k -ne "F1" -and $fps[$k].lane_model -like "ufldv2s800_gpu*") { $fps[$k].lane_model = $FpsLane } } }
        foreach ($k in @($fps.Keys)) { foreach ($kv in $FpsOverride.Keys) { if ($k -ne "F0" -and $k -ne "F1") { $fps[$k][$kv] = $FpsOverride[$kv] } } }
        if ($wantF16) {
            # F16 = F15 (as it runs, after -FpsOverride) + the extras of -F16Extras, validated at the top of the script; values as strings
            $f16 = @{} + $fps["F15"]
            foreach ($k in $F16Extras.Keys) { $f16["$k"] = "$($F16Extras[$k])" }
            $fps["F16"] = $f16
            Write-Output ("F16 = F15 + " + (($F16Keys | Where-Object { $f16.ContainsKey($_) } | ForEach-Object { "$_=$($f16[$_])" }) -join " "))
        }
        $vs = @(($Variants -join ",").Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        foreach ($v in $vs) { if (-not $fps.ContainsKey($v)) { throw "unknown P variant $v" } }
        for ($r = 1; $r -le $Rounds; $r++) {
            $order = if ($r % 2 -eq 0) { [array]::Reverse($vs); $vs } else { $vs }
            foreach ($v in $order) { Run-One "$Tag${v}_r$r" $c (Merge-Es $base ($fps[$v])) $DurationP $true $minP }
            if ($r % 2 -eq 0) { [array]::Reverse($vs) }
        }
    }
    "T" {
        # amendment 37 tier 2: default stack (F15 + -TExtrasJson, built like F16) over arbitrary A73 drive segments; duration and gps per segment
        $base = @{ lane_mode = "async"; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16"; det_backend = "gpu"; gpu_opts = "tuned" }
        $f15 = @{ lane_model = "ufldv2s800_htp"; thermal_policy = "app_v9"; replay_pipeline = "on"; det_schedule = "adaptive"; lane_every = "speed"; lane_smooth = "v2"; det_variant = "544x960_fp16_dd" }
        if ($FpsLane) { if ($f15.lane_model -like "ufldv2s800_gpu*") { $f15.lane_model = $FpsLane } }
        foreach ($kv in $FpsOverride.Keys) { $f15[$kv] = $FpsOverride[$kv] }
        $tStack = @{} + $f15
        foreach ($k in $TExtras.Keys) { $tStack["$k"] = "$($TExtras[$k])" }
        foreach ($seg in $Segments) {
            $name = Split-Path $seg -Leaf
            $null = $name -match '^LaneTeach_(.+)\.mp4$'; $id = $Matches[1]
            $label = "T_$id"
            if (Test-Path (Join-Path (Join-Path $Out $Group) "$label/DONE")) { Write-Output "SKIP $label"; continue }
            $gpsSrc = Join-Path (Split-Path (Split-Path (Split-Path $seg -Parent) -Parent) -Parent) "Documents/LaneTeach/$id/gps.csv"
            $gpsName = "gps_$id.csv"
            $gpsTmp = Join-Path ([IO.Path]::GetTempPath()) $gpsName
            $rows = @(Import-Csv -LiteralPath $gpsSrc | ForEach-Object { "$($_.video_ms),$($_.speed_mps),$($_.speed_acc_mps)" })
            if ($rows.Count -eq 0) { throw "gps file $gpsSrc has no rows" }
            @("video_ms,speed_mps,speed_acc_mps") + $rows | Set-Content -LiteralPath $gpsTmp -Encoding utf8NoBOM
            $dur = [int][math]::Floor([double]((& ffprobe -v error -show_entries format=duration -of csv=p=0 $seg) -join "").Trim())
            if ($dur -lt 1) { throw "ffprobe duration of $seg is $dur s" }
            $c = Push-Clip $seg
            Push-Clip $gpsTmp | Out-Null
            $es = Merge-Es $base $tStack
            $es["gps_csv"] = "clips/$gpsName"
            Write-Output "T $label duration_s=$dur gps_rows=$($rows.Count)"
            $minT = [int][math]::Floor($dur * 2000 / 1200)
            $before = $script:failedRuns
            Run-One $label $c $es $dur $true $minT
            Remove-Item -LiteralPath $gpsTmp -Force -ErrorAction SilentlyContinue
            # free the phone storage once the run is pulled (local files stay)
            if ($script:failedRuns -eq $before -and (Test-Path (Join-Path (Join-Path $Out $Group) "$label/DONE"))) {
                foreach ($f in @($name, $gpsName)) {
                    Sh "rm -f /data/local/tmp/$f" | Out-Null
                    Sh "run-as $pkg rm -f files/clips/$f" | Out-Null
                }
            }
        }
    }
    "E" {
        $c = Push-Clip $Clip20
        Run-One "E_ref_clrnet800" $c @{ thermal_policy = "app"; lane_mode = "async"; lane_model = "clrnet800"; det_model = "yolo11n_tflite_544x960"; det_variant = "544x960_fp16"; det_backend = "gpu"; gpu_opts = "tuned" } 1200 $true 2000
    }
}
Write-Output "GROUP $Group DONE $(Get-Date -Format HH:mm:ss) failed runs: $script:failedRuns"
if ($script:failedRuns -gt 0) { exit 1 }
