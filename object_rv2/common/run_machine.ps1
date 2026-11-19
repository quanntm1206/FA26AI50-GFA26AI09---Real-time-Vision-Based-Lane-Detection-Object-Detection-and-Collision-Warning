# Generic machine runner (Windows PowerShell 5.1+/7). Called by machine_*/run.ps1.
# Steps: venv -> deps -> dataset setup (hash check) -> smoke -> train n then s -> results folder.
param(
    [Parameter(Mandatory)] [ValidateSet('machine_1_light', 'machine_2_medium', 'machine_3_heavy')] [string]$Machine,
    [Parameter(Mandatory)] [string]$DatasetZip,
    [string]$DatasetDest = "$PSScriptRoot\..\_dataset",
    [string]$Device = '0',
    [int]$Batch = 0,
    [switch]$SkipSmoke,
    [switch]$SkipInstall
)
$ErrorActionPreference = 'Stop'
$Common = $PSScriptRoot
$Root = Split-Path -Parent $Common
$Protocol = Get-Content (Join-Path $Common 'protocol.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$Weights = $Protocol.machines.$Machine.weights
$Out = Join-Path $Root "results_$Machine"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Log = Join-Path $Out "run_$(Get-Date -Format yyyyMMdd_HHmmss).log"
Start-Transcript -Path $Log | Out-Null
try {
    $Venv = Join-Path $Root '.venv'
    if (-not (Test-Path (Join-Path $Venv 'Scripts\python.exe'))) { python -m venv $Venv }
    $Py = Join-Path $Venv 'Scripts\python.exe'
    if (-not $SkipInstall) {
        & $Py -m pip install --upgrade pip
        & $Py -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'PyTorch CUDA not found in venv. Installing CUDA 12.8 wheels (edit if your driver needs another index).'
            & $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        }
        & $Py -m pip install -r (Join-Path $Common 'requirements.txt')
    }
    & $Py (Join-Path $Common 'setup_dataset.py') --zip $DatasetZip --dest $DatasetDest
    if ($LASTEXITCODE -ne 0) { throw 'dataset setup failed' }
    $DataYaml = Join-Path (Resolve-Path $DatasetDest) 'bdd100k_det_yolo\data.yaml'
    $extra = @('--device', $Device)
    if ($Batch -gt 0) { $extra += @('--batch', $Batch) }
    Push-Location $Out   # pretrained weights download here; their SHA-256 goes into the result JSON
    try {
        if (-not $SkipSmoke) {
            & $Py (Join-Path $Common 'train_one.py') --weights $Weights[0] --data $DataYaml --out $Out --smoke @extra
            if ($LASTEXITCODE -ne 0) { throw 'smoke run failed' }
        }
        foreach ($w in $Weights) {
            & $Py (Join-Path $Common 'train_one.py') --weights $w --data $DataYaml --out $Out --resume @extra
            if ($LASTEXITCODE -ne 0) { throw "training failed for $w (rerun the same command to resume)" }
        }
    } finally { Pop-Location }
    Write-Host "DONE. Send folder back: $Out (result_*.json + runs/*/weights/best.pt + runs/*/results.csv)"
} finally { Stop-Transcript | Out-Null }
