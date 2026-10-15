# One-command runner for the Object part on THIS machine branch (Windows PowerShell 5.1+ / 7).
# The branch decides the models: machine/THIS_MACHINE.json -> protocol/machine_assignment_v1.json.
#   .\run_machine.ps1 -DetZip E:\data\bdd100k_det_yolo_v2.zip [-SegZip E:\data\bdd100k_insseg_yolo_v1.zip] [-VtCarZip E:\data\car_type_cls_v2.zip -VtTruckZip E:\data\truck_type_cls_v2.zip] [-Kitti E:\data\KITTI\Tracking] -Author "Triet"
#   .\run_machine.ps1 -SetupOnly -Author "x"      # only venv + deps + env gate (common RTX 4060 machine / base branch)
# Steps: preflight -> Python 3.11 venv -> torch 2.11.0 cu128 + pinned deps -> gate_env -> dataset packs (sha check) -> smoke ->
#        train assigned models (resume-safe) -> [machine_3_heavy: KITTI tracking + track export] -> submission folder -> gate.
# Re-run the same command to resume. If PowerShell blocks the script: Set-ExecutionPolicy -Scope Process Bypass
param(
    [string]$DetZip = '',
    [string]$SegZip = '',
    [string]$VtCarZip = '',
    [string]$VtTruckZip = '',
    [string]$Kitti = '',
    [Parameter(Mandatory)] [string]$Author,
    [string]$WorkDir = (Join-Path $HOME 'adas_object_work'),
    [string]$Device = '0',
    [int]$Batch = 0,
    [int]$Workers = 0,
    [switch]$SetupOnly,
    [switch]$SkipSmoke,
    [switch]$SkipInstall,
    [switch]$SkipPreflight,
    [switch]$BaselineV10n
)
# Continue (not Stop): pip/torch write warnings to stderr; every native call is checked via $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$Pkg = Split-Path -Parent $Here
$Machine = (Get-Content (Join-Path $Here 'THIS_MACHINE.json') -Raw -Encoding UTF8 | ConvertFrom-Json).machine
if (-not $Machine -and -not $SetupOnly) { throw 'This branch has no machine. Checkout object/machine-1-light-yolov10s, object/machine-2-medium-yolo11s or object/machine-3-heavy-yolov8s (or use -SetupOnly).' }
if (-not $SetupOnly -and -not $DetZip) { throw '-DetZip <bdd100k_det_yolo_v2.zip> is required (copy it together with its .zip.sha256.json).' }
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
$Results = Join-Path $WorkDir "results_$(if ($Machine) { $Machine } else { 'setup' })"
New-Item -ItemType Directory -Force -Path $Results | Out-Null
Start-Transcript -Path (Join-Path $Results "run_$Stamp.log") | Out-Null
try {
    if (-not $SkipPreflight) {
        $SysPy = if (Get-Command py -ErrorAction SilentlyContinue) { @('py', '-3') } elseif (Get-Command python -ErrorAction SilentlyContinue) { @('python') } else { $null }
        if (-not $SysPy) { throw 'No Python found at all: winget install -e --id Python.Python.3.11 (then open a new terminal).' }
        $pf = @((Join-Path $Here 'preflight.py'), '--work-dir', $WorkDir)
        if ($DetZip) { $pf += @('--det-zip', $DetZip) }
        if ($SegZip) { $pf += @('--seg-zip', $SegZip) }
        if ($Kitti) { $pf += @('--kitti', $Kitti) }
        & $SysPy[0] $SysPy[1..9] @pf
        if ($LASTEXITCODE -ne 0) { throw 'PREFLIGHT FAIL - fix the FAIL lines above (or -SkipPreflight if you know why), then re-run.' }
    }
    $Venv = Join-Path $WorkDir '.venv'
    $Py = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $Py)) {
        & py -3.11 -m venv $Venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 venv creation failed: winget install -e --id Python.Python.3.11' }
    }
    if (-not $SkipInstall) {
        & $Py -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
        & $Py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
        if ($LASTEXITCODE -ne 0) { throw 'torch cu128 install failed (NVIDIA driver >= 570.65 / internet)' }
        & $Py -m pip install -r (Join-Path $Pkg 'env\requirements-integration.txt')
        if ($LASTEXITCODE -ne 0) { throw 'pip install -r requirements-integration.txt failed' }
    }
    $EnvJson = Join-Path $WorkDir "gate_env_$Stamp.json"
    & $Py (Join-Path $Pkg 'gates\gate_env.py') --out $EnvJson
    if ($LASTEXITCODE -ne 0) { throw "ENV-01 failed - see $EnvJson and env\README.md" }
    if ($SetupOnly) {
        if ($DetZip) {
            & $Py (Join-Path $Here 'setup_pack.py') --zip $DetZip --dest (Join-Path $WorkDir 'datasets')
            if ($LASTEXITCODE -ne 0) { throw 'detection pack setup failed' }
        }
        Write-Host "SETUP DONE. Python: $Py  env report: $EnvJson"
        return
    }
    $Assign = (Get-Content (Join-Path $Pkg 'protocol\machine_assignment_v1.json') -Raw -Encoding UTF8 | ConvertFrom-Json).machines.$Machine
    $Models = @($Assign.train)
    Write-Host "Machine: $Machine ($($Assign.tier)) -> models: $($Models -join ', ')"
    $Datasets = Join-Path $WorkDir 'datasets'
    $DetYaml = (& $Py (Join-Path $Here 'setup_pack.py') --zip $DetZip --dest $Datasets | Select-Object -Last 1)
    if ($LASTEXITCODE -ne 0) { throw 'detection pack setup failed' }
    $SegModels = @($Models | Where-Object { $_ -like '*-seg' })
    $SegYaml = $null
    if ($SegModels.Count -gt 0) {
        if ($SegZip -and (Test-Path $SegZip)) {
            $SegYaml = (& $Py (Join-Path $Here 'setup_pack.py') --zip $SegZip --dest $Datasets | Select-Object -Last 1)
            if ($LASTEXITCODE -ne 0) { throw 'ins_seg pack setup failed' }
        } else {
            Write-Warning "No -SegZip: $($SegModels -join ', ') skipped (SEG-01/02 stay PENDING). See dataset\BDD100K_INSSEG.md."
        }
    }
    $VtZips = @{ car = $VtCarZip; truck = $VtTruckZip }
    $VtRoot = @{}
    foreach ($h in @('car', 'truck')) {
        if (@($Models | Where-Object { $_ -like "*-cls-$h" }).Count -eq 0) { continue }
        if ($VtZips[$h] -and (Test-Path $VtZips[$h])) {
            $VtRoot[$h] = (& $Py (Join-Path $Here 'setup_pack.py') --zip $VtZips[$h] --dest $Datasets | Select-Object -Last 1)
            if ($LASTEXITCODE -ne 0) { throw "$h vehicle-type pack setup failed" }
        } else {
            Write-Warning "No -Vt$((Get-Culture).TextInfo.ToTitleCase($h))Zip: $h vehicle-type classifier skipped (VTC-01 stays PENDING). See dataset\VEHICLE_TYPE.md."
        }
    }
    $extra = @('--device', $Device)
    if ($Batch -gt 0) { $extra += @('--batch', $Batch) }
    if ($Workers -gt 0) { $extra += @('--workers', $Workers) }  # allowed override (e.g. 4 when RAM is short; recorded in the result JSON)
    $Train = Join-Path $Here 'train_handoff.py'
    Push-Location $Results   # official pretrained weights download here; their sha256 goes into the result JSON
    try {
        if (-not $SkipSmoke) {
            & $Py $Train --model $Models[0] --data $DetYaml --pack-zip $DetZip --out $Results --smoke @extra
            if ($LASTEXITCODE -ne 0) { throw 'smoke run failed' }
        }
        foreach ($m in $Models) {
            if ($m -like '*-cls-*') {
                $h = $m.Substring($m.LastIndexOf('-') + 1)
                if (-not $VtRoot[$h]) { continue }
                & $Py (Join-Path $Here 'train_vehicle_type.py') --head $h --data $VtRoot[$h] --pack-zip $VtZips[$h] --out $Results --resume @extra
            } elseif ($m -like '*-seg') {
                if (-not $SegYaml) { continue }
                & $Py $Train --model $m --data $SegYaml --pack-zip $SegZip --out $Results --resume @extra
            } else {
                & $Py $Train --model $m --data $DetYaml --pack-zip $DetZip --out $Results --resume @extra
            }
            if ($LASTEXITCODE -ne 0) { throw "training failed for $m (re-run the same command to resume)" }
        }
        if ($BaselineV10n) {
            $Bp = Join-Path $Pkg 'baselines\yolov10n_baseline_protocol_v1.json'
            & $Py $Train --model yolov10n --baseline-protocol $Bp --data $DetYaml --pack-zip $DetZip --out $Results --resume @extra
            if ($LASTEXITCODE -ne 0) { throw 'baseline yolov10n training failed (re-run the same command to resume)' }
        }
    } finally { Pop-Location }

    $mk = @('make', '--machine', $Machine, '--results', $Results, '--env-json', $EnvJson, '--author', $Author)
    if ($Machine -eq 'machine_3_heavy') {
        if ($Kitti) {
            $Tools = Join-Path $Here 'track_tools.py'
            # tracking_protocol_v2: detect yolov8s + report_split -> tracking_v2_$Machine (never touch tracking_$Machine)
            $TrkDir = Join-Path $WorkDir "tracking_v2_$Machine"
            $TrkSrc = Join-Path $Results 'result_yolov8s_seed17.json'
            $Proto = Join-Path $Pkg 'protocol/tracking_protocol_v2.json'
            $ReportSeqs = & $Py -c "import json,pathlib; p=pathlib.Path(r'$Proto'); print(' '.join(json.loads(p.read_text(encoding='utf-8'))['evaluation']['report_split']))"
            if (Test-Path $TrkSrc) {
                if (-not (Test-Path (Join-Path $TrkDir 'tracking_metrics.json'))) {
                    & $Py $Tools kitti-eval --result $TrkSrc --kitti $Kitti --out $TrkDir --device $Device --sequences ($ReportSeqs -split ' ')
                    if ($LASTEXITCODE -ne 0) { throw 'KITTI tracking evaluation failed (re-run the same command to resume)' }
                }
                foreach ($m in @('yolov8s', 'yolov8s-seg')) {
                    $rj = Join-Path $Results "result_$($m)_seed17.json"
                    if ((Test-Path $rj) -and -not (Test-Path (Join-Path $TrkDir ("tracks/" + $m + "/track_frames.jsonl")))) {
                        & $Py $Tools export --result $rj --images (Join-Path $Kitti 'training/image_02/0000') --sequence-id kitti_0000 --fps 10 --out (Join-Path $TrkDir ("tracks/" + $m + "/track_frames.jsonl")) --device $Device
                        if ($LASTEXITCODE -ne 0) { throw "track export failed for $m" }
                    }
                }
                $mk += @('--tracking', $TrkDir, '--tracks', (Join-Path $TrkDir 'tracks'))
            }
        } else {
            Write-Warning 'No -Kitti: TRK-01 / OUT-01..03 stay PENDING (KITTI Tracking is in 00_SHARED_INTEGRATION.zip -> canonical/KITTI/Tracking).'
        }
    }

    $Sub = Join-Path $WorkDir "handoff_${Machine}_$Stamp"
    & $Py (Join-Path $Here 'submission_tools.py') @mk --out $Sub
    if ($LASTEXITCODE -ne 0) { throw 'submission assembly failed' }
    & $Py (Join-Path $Pkg 'gates\gate_handoff.py') --role $Machine --submission $Sub --out "$Sub.gate_report.json"
    Write-Host "DONE. Send: $Sub (+ $Sub.gate_report.json) and the best.pt files listed in its manifest external_files."
} finally { Stop-Transcript | Out-Null }
