# One-command runner for the Object part on THIS machine branch (Windows PowerShell 5.1+ / 7).
# The branch decides the models: machine/THIS_MACHINE.json -> protocol/machine_assignment_v1.json.
#   .\run_machine.ps1 -DetZip D:\data\bdd100k_det_yolo_v1.zip [-SegZip D:\data\bdd100k_insseg_yolo_v1.zip] -Author "Triet"
# Steps: Python 3.11 venv -> torch 2.11.0 cu128 + pinned deps -> gate_env -> dataset packs (sha check) -> smoke ->
#        train assigned models (resume-safe) -> submission folder -> gate report. Re-run the same command to resume.
param(
    [Parameter(Mandatory)] [string]$DetZip,
    [string]$SegZip = '',
    [Parameter(Mandatory)] [string]$Author,
    [string]$WorkDir = (Join-Path $HOME 'adas_object_work'),
    [string]$Device = '0',
    [int]$Batch = 0,
    [switch]$SkipSmoke,
    [switch]$SkipInstall
)
# Continue (not Stop): pip/torch write warnings to stderr; every native call is checked via $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$Pkg = Split-Path -Parent $Here
$Machine = (Get-Content (Join-Path $Here 'THIS_MACHINE.json') -Raw -Encoding UTF8 | ConvertFrom-Json).machine
if (-not $Machine) { throw 'This branch has no machine. Checkout object/machine-1-light-yolov10s, object/machine-2-medium-yolo11s or object/machine-3-heavy-yolov8s.' }
$Assign = (Get-Content (Join-Path $Pkg 'protocol\machine_assignment_v1.json') -Raw -Encoding UTF8 | ConvertFrom-Json).machines.$Machine
$Models = @($Assign.train)
Write-Host "Machine: $Machine ($($Assign.tier)) -> models: $($Models -join ', ')"
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$Results = Join-Path $WorkDir "results_$Machine"
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
Start-Transcript -Path (Join-Path $Results "run_$Stamp.log") | Out-Null
try {
    $Venv = Join-Path $WorkDir '.venv'
    $Py = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $Py)) {
        if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python launcher "py" not found: install Python 3.11 from python.org (with the py launcher).' }
        & py -3.11 -m venv $Venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 not found: install it (py launcher must list -3.11), then re-run.' }
    }
    if (-not $SkipInstall) {
        & $Py -m pip install --upgrade pip
        & $Py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
        & $Py -m pip install -r (Join-Path $Pkg 'env\requirements-integration.txt')
        if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    }
    $EnvJson = Join-Path $WorkDir "gate_env_$Stamp.json"
    & $Py (Join-Path $Pkg 'gates\gate_env.py') --out $EnvJson
    if ($LASTEXITCODE -ne 0) { throw "ENV-01 failed - see $EnvJson and env\README.md" }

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
            Write-Warning "No -SegZip: $($SegModels -join ', ') will be skipped (SEG-01/02 stay PENDING). See dataset\BDD100K_INSSEG.md."
        }
    }
    $extra = @('--device', $Device)
    if ($Batch -gt 0) { $extra += @('--batch', $Batch) }
    Push-Location $Results   # official pretrained weights download here; their sha256 goes into the result JSON
    try {
        $Train = Join-Path $Here 'train_handoff.py'
        if (-not $SkipSmoke) {
            & $Py $Train --model $Models[0] --data $DetYaml --pack-zip $DetZip --out $Results --smoke @extra
            if ($LASTEXITCODE -ne 0) { throw 'smoke run failed' }
        }
        foreach ($m in $Models) {
            if ($m -like '*-seg') {
                if (-not $SegYaml) { continue }
                & $Py $Train --model $m --data $SegYaml --pack-zip $SegZip --out $Results --resume @extra
            } else {
                & $Py $Train --model $m --data $DetYaml --pack-zip $DetZip --out $Results --resume @extra
            }
            if ($LASTEXITCODE -ne 0) { throw "training failed for $m (re-run the same command to resume)" }
        }
    } finally { Pop-Location }

    $Sub = Join-Path $WorkDir "handoff_${Machine}_$Stamp"
    & $Py (Join-Path $Here 'submission_tools.py') make --machine $Machine --results $Results --env-json $EnvJson --out $Sub --author $Author
    if ($LASTEXITCODE -ne 0) { throw 'submission assembly failed' }
    & $Py (Join-Path $Pkg 'gates\gate_handoff.py') --role $Machine --submission $Sub --out "$Sub.gate_report.json"
    Write-Host "DONE. Send: $Sub (+ $Sub.gate_report.json) and the best.pt files listed in its manifest external_files."
} finally { Stop-Transcript | Out-Null }
