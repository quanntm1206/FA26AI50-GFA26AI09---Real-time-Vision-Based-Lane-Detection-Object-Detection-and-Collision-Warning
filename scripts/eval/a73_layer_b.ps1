<#
Layer B of the phone-vs-teacher study: every A73 phone run under E:/adastest_data/runs/main/P is scored against the teacher.
A run dir is a directory named main(F12L|F13|F0L|F12S)_r[123] that contains tracks.csv. For each run, outputs go to
E:/week_runs/eval/a73/<run>/ and the steps are (a step is skipped when its output exists):

  1. teacher.json     scripts/eval/teacher_cache.py clip, D1 teacher in WSL (~/adas_object_work/.venv/bin/python), every 1000 ms,
                      imgsz 960, conf-min 0.05. It writes to teacher.partial.json first (resumable) and renames it to teacher.json
                      when it finishes, so an existing teacher.json is always complete.
  2. object.json      scripts/eval/phone_vs_teacher_object.py (--teacher-conf 0.5)
  3. range_ref.json   scripts/eval/fuc_reference.py (--calib scripts/eval/a73_calib.json)
     range_app.json   scripts/eval/phone_vs_teacher_range.py a73 --column range_m
     range_v2m.json   scripts/eval/phone_vs_teacher_range.py a73 --column v2m_m
  4. g3_frame.json    scripts/phone/score_g3_frame.py (Windows venv, PYTHONPATH=<repo>/src, --crop-top-frac 0.17,
                      shared --ref-cache E:/week_runs/eval/a73/g3_ref_cache.json)

Steps 2 and 3 run with -RangePython (Windows python with numpy, scipy and pandas for Distance_TTC_v2; fuc_reference needs git on PATH).
Everything is logged to <OutDir>/run.log. A failing step is logged and the next run is still processed.

Exit code: 0 when every found run has all outputs, 4 when no run dir is found, 1 otherwise.

  pwsh -NoProfile -File scripts/eval/a73_layer_b.ps1
  pwsh -NoProfile -File scripts/eval/a73_layer_b.ps1 -OutDir E:/week_runs/eval/a73 -RunsRoot E:/adastest_data/runs/main/P

WSL paths given as parameters must not contain spaces or single quotes; so must the run dir paths.
#>
param(
    [string]$RunsRoot = "E:/adastest_data/runs/main/P",
    [string]$OutDir = "E:/week_runs/eval/a73",
    [string]$Clip = "D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4",
    [string]$TeacherWeights = "/mnt/d/FA26AI71_d4/d1_rfs_best.pt",   # WSL path
    [string]$RangePython = "E:/venvs/dtt/Scripts/python.exe",         # Windows python for the object and range steps
    [string]$G3Python = "D:/FA26AI71_lane_phone/venv/Scripts/python.exe",
    [string]$G3Src = "E:/wt_eval/src",                               # PYTHONPATH of score_g3_frame.py
    [string]$Clrnet = "E:/adastest_data/models/models/clrnet-r18.onnx",
    [double]$CropTopFrac = 0.17,
    [double]$TeacherConf = 0.5,
    [int]$EveryMs = 1000,
    [string]$RunPattern = '^main(F12L|F13|F0L|F12S)_r[123]$'
)
$ErrorActionPreference = "Stop"

function ConvertTo-WslPath([string]$p) {
    $q = $p -replace '\\', '/'
    if ($q -match '^([A-Za-z]):/(.*)$') { return "/mnt/$($Matches[1].ToLower())/$($Matches[2])" }
    return $q
}

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$RepoW = ConvertTo-WslPath $Repo
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutFull = [IO.Path]::GetFullPath($OutDir)
$LogPath = Join-Path $OutFull "run.log"
$RefCache = Join-Path $OutFull "g3_ref_cache.json"
$Calib = Join-Path $Repo "scripts\eval\a73_calib.json"

function Write-Log([string]$Msg) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}

# Runs a native command, logs its stdout and stderr line by line, returns the exit code (-1 when it could not start).
function Invoke-Logged([string]$What, [string]$Exe, [string[]]$CmdArgs) {
    Write-Log "[$What] START $Exe $($CmdArgs -join ' ')"
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"   # Windows PowerShell 5.1 turns native stderr into errors under Stop
    $code = -1
    try {
        $global:LASTEXITCODE = 0
        & $Exe @CmdArgs 2>&1 | ForEach-Object { Write-Log ("    " + $_.ToString()) }
        $code = $global:LASTEXITCODE
    } catch {
        Write-Log "[$What] could not run: $($_.Exception.Message)"
        $code = -1
    } finally {
        $ErrorActionPreference = $prev
    }
    Write-Log "[$What] exit code $code"
    return $code
}

function Invoke-Wsl([string]$What, [string]$Cmd) {
    return (Invoke-Logged $What "wsl.exe" @("--exec", "bash", "-c", $Cmd))
}

function Test-Output([string]$Path) {
    $f = Get-Item -LiteralPath $Path -ErrorAction SilentlyContinue
    return ($null -ne $f -and -not $f.PSIsContainer -and $f.Length -gt 0)
}

# Skips a step whose output exists; otherwise runs it and requires the output afterwards. Returns $true when the output is there.
function Invoke-Step([string]$What, [string]$Output, [scriptblock]$Run) {
    if (Test-Output $Output) { Write-Log "[$What] $Output exists, skipped"; return $true }
    $code = & $Run
    if ($code -ne 0) { Write-Log "[$What] FAILED (exit $code)"; return $false }
    if (-not (Test-Output $Output)) { Write-Log "[$What] FAILED: $Output was not written"; return $false }
    return $true
}

Write-Log "=== a73_layer_b start: runs under $RunsRoot, outputs in $OutFull ==="

# ---- discover the runs
$runs = @()
if (Test-Path -LiteralPath $RunsRoot -PathType Container) {
    $runs = @(Get-ChildItem -LiteralPath $RunsRoot -Directory -Recurse |
        Where-Object { $_.Name -match $RunPattern -and (Test-Path -LiteralPath (Join-Path $_.FullName "tracks.csv") -PathType Leaf) } |
        Sort-Object Name, FullName)
}
if ($runs.Count -eq 0) {
    Write-Log "no run dir matching $RunPattern with tracks.csv under $RunsRoot"
    exit 4
}
Write-Log "found $($runs.Count) run dir(s): $(($runs | ForEach-Object { $_.Name }) -join ', ')"

# ---- WSL python (GPU venv of the teacher)
$wslHome = (& wsl.exe --exec bash -c 'echo $HOME' | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wslHome) { Write-Log "cannot read the WSL home directory"; exit 1 }
$Py = "$wslHome/adas_object_work/.venv/bin/python"
$ClipW = ConvertTo-WslPath $Clip

$failed = New-Object System.Collections.Generic.List[string]
$seen = @{}
foreach ($r in $runs) {
    $name = $r.Name
    if ($seen.ContainsKey($name)) {
        Write-Log "[$name] second run dir with this name ($($r.FullName)); first was $($seen[$name]). Skipped, its outputs would collide."
        $failed.Add("$name (duplicate name: $($r.FullName))")
        continue
    }
    $seen[$name] = $r.FullName
    $runDir = $r.FullName
    $runW = ConvertTo-WslPath $runDir
    if ($runW -match "[\s']") {
        Write-Log "[$name] run dir path has spaces or quotes, not supported: $runDir"
        $failed.Add("$name (unsupported path)")
        continue
    }
    $o = Join-Path $OutFull $name
    New-Item -ItemType Directory -Force $o | Out-Null
    $oW = ConvertTo-WslPath $o
    $teacher = Join-Path $o "teacher.json"
    $objectJ = Join-Path $o "object.json"
    $refJ = Join-Path $o "range_ref.json"
    $appJ = Join-Path $o "range_app.json"
    $v2mJ = Join-Path $o "range_v2m.json"
    $g3J = Join-Path $o "g3_frame.json"
    Write-Log "=== $name ($runDir) ==="

    # 1. teacher boxes on the clip (resumable through teacher.partial.json)
    $hasTeacher = Invoke-Step "$name teacher" $teacher {
        $part = Join-Path $o "teacher.partial.json"
        $c = Invoke-Wsl "$name teacher" ("cd '$RepoW' && '$Py' scripts/eval/teacher_cache.py clip --run '$runW' --clip '$ClipW' " +
            "--weights '$TeacherWeights' --out '$oW/teacher.partial.json' --every-ms $EveryMs --imgsz 960 --conf-min 0.05")
        if ($c -eq 0) {
            if (Test-Output $part) { Move-Item -LiteralPath $part -Destination $teacher -Force }
            else { Write-Log "[$name teacher] teacher_cache wrote no $part" }
        }
        return $c
    }
    if (-not $hasTeacher) { $failed.Add("$name teacher") }

    # 2. object fidelity
    if ($hasTeacher) {
        $ok = Invoke-Step "$name object" $objectJ {
            Invoke-Logged "$name object" $RangePython @((Join-Path $Repo "scripts\eval\phone_vs_teacher_object.py"),
                "--run", $runDir, "--teacher", $teacher, "--out", $objectJ, "--teacher-conf", "$TeacherConf")
        }
        if (-not $ok) { $failed.Add("$name object") }
    } else {
        Write-Log "[$name object] skipped: no teacher.json"
        $failed.Add("$name object (no teacher.json)")
    }

    # 3. FUc reference, then the two range comparisons
    $hasRef = $false
    if ($hasTeacher) {
        $hasRef = Invoke-Step "$name range_ref" $refJ {
            Invoke-Logged "$name range_ref" $RangePython @((Join-Path $Repo "scripts\eval\fuc_reference.py"),
                "--teacher", $teacher, "--calib", $Calib, "--out", $refJ)
        }
        if (-not $hasRef) { $failed.Add("$name range_ref") }
    } else {
        Write-Log "[$name range_ref] skipped: no teacher.json"
        $failed.Add("$name range_ref (no teacher.json)")
    }
    foreach ($t in @(@{ Col = "range_m"; Out = $appJ; File = "range_app.json" }, @{ Col = "v2m_m"; Out = $v2mJ; File = "range_v2m.json" })) {
        if ($hasRef) {
            $ok = Invoke-Step "$name $($t.File)" $t.Out {
                Invoke-Logged "$name $($t.File)" $RangePython @((Join-Path $Repo "scripts\eval\phone_vs_teacher_range.py"), "a73",
                    "--run", $runDir, "--ref-json", $refJ, "--out", $t.Out, "--column", $t.Col)
            }
            if (-not $ok) { $failed.Add("$name $($t.File)") }
        } else {
            Write-Log "[$name $($t.File)] skipped: no range_ref.json"
            $failed.Add("$name $($t.File) (no range_ref.json)")
        }
    }

    # 4. G3 frame agreement (independent of the teacher)
    $ok = Invoke-Step "$name g3_frame" $g3J {
        $savedPath = $env:PYTHONPATH
        $env:PYTHONPATH = $G3Src
        try {
            Invoke-Logged "$name g3_frame" $G3Python @((Join-Path $Repo "scripts\phone\score_g3_frame.py"),
                "--run", $runDir, "--clip", $Clip, "--clrnet", $Clrnet, "--crop-top-frac", "$CropTopFrac",
                "--out", $g3J, "--ref-cache", $RefCache)
        } finally {
            if ($null -eq $savedPath) { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue } else { $env:PYTHONPATH = $savedPath }
        }
    }
    if (-not $ok) { $failed.Add("$name g3_frame") }
}

# ---- final check: every found run must have all outputs
$required = @("teacher.json", "object.json", "range_ref.json", "range_app.json", "range_v2m.json", "g3_frame.json")
$missing = New-Object System.Collections.Generic.List[string]
foreach ($name in $seen.Keys | Sort-Object) {
    foreach ($f in $required) {
        if (-not (Test-Output (Join-Path (Join-Path $OutFull $name) $f))) { $missing.Add("$name/$f") }
    }
}
if ($failed.Count -gt 0 -or $missing.Count -gt 0 -or $seen.Count -ne $runs.Count) {
    if ($failed.Count -gt 0) { Write-Log "failed steps: $($failed -join '; ')" }
    if ($missing.Count -gt 0) { Write-Log "missing outputs: $($missing -join ', ')" }
    Write-Log "=== a73_layer_b finished with errors ==="
    exit 1
}
Write-Log "=== a73_layer_b done: $($runs.Count) run(s), all outputs present ==="
exit 0
