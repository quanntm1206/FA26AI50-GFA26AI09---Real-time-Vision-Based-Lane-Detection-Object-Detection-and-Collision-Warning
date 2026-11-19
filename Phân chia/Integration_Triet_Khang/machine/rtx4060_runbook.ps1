# RTX 4060 laptop runbook: GPU check -> ENV gate -> latency (RT-01) -> parallel config D (INT-01) -> manifest.
# Usage:
#   .\rtx4060_runbook.ps1 -Results <dir> -Data <data.yaml> -Out <dir> -Source <video.mp4>
#   .\rtx4060_runbook.ps1 ... -DryRun          # print resolved commands; only step 1 runs (-AllowOtherGpu implied)
#   .\rtx4060_runbook.ps1 ... -AllowOtherGpu   # skip the "4060" name check (non-final machines)
param(
    [Parameter(Mandatory = $true)] [string]$Results,
    [Parameter(Mandatory = $true)] [string]$Data,
    [Parameter(Mandatory = $true)] [string]$Out,
    [Parameter(Mandatory = $true)] [string]$Source,
    [switch]$DryRun,
    [switch]$AllowOtherGpu
)

$ErrorActionPreference = 'Stop'
if ($DryRun) { $AllowOtherGpu = $true }

$Here = $PSScriptRoot
$Pkg = Split-Path -Parent $Here
$RepoRoot = Split-Path -Parent (Split-Path -Parent $Pkg)

function Resolve-Full([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $Path }
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Path))
}

$Results = Resolve-Full $Results
$Data = Resolve-Full $Data
$Out = Resolve-Full $Out
$Source = Resolve-Full $Source

New-Item -ItemType Directory -Force -Path $Out | Out-Null
$LogPath = Join-Path $Out 'runbook.log'
$StartUtc = [DateTime]::UtcNow.ToString('o')

function Write-Log([string]$Message) {
    $line = ('[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message)
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
    Write-Host $line
}

function Find-Python {
    $candidates = @(
        (Join-Path $HOME 'adas_object_work\.venv\Scripts\python.exe'),
        (Join-Path $Out '..\.venv\Scripts\python.exe')
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return @($c) }
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @('py', '-3.11')
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @('python')
    }
    throw 'No Python found (expected adas_object_work\.venv or py -3.11 / python).'
}

function Invoke-Python([string]$Label, [string[]]$PyCmd, [string[]]$ArgList) {
    $all = @($PyCmd) + @($ArgList)
    $quoted = foreach ($a in $all) {
        if ($null -eq $a) { continue }
        if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
    }
    $shown = ($quoted -join ' ')
    Write-Log "$Label : $shown"
    if ($DryRun -and $Label -ne 'step1') {
        return
    }
    if ($PyCmd.Count -ge 2) {
        & $PyCmd[0] $PyCmd[1..($PyCmd.Count - 1)] @ArgList
    } else {
        & $PyCmd[0] @ArgList
    }
    if ($LASTEXITCODE -ne 0) {
        throw ("{0} failed with exit code {1}" -f $Label, $LASTEXITCODE)
    }
}

function Get-FileSha256([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            $bytes = $sha.ComputeHash($fs)
        } finally {
            $fs.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
    return ([BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
}

$PyCmd = @(Find-Python)

$GateEnv = Join-Path $Pkg 'gates\gate_env.py'
$Benchmark = Join-Path $RepoRoot 'object_rv2\common\benchmark_latency.py'
$Parallel = Join-Path $RepoRoot 'object_rv2\parallel_pipeline\parallel_runner.py'
$GpuJson = Join-Path $Out 'gpu.json'
$EnvOut = Join-Path $Out 'gate_env.json'
$LatencyOut = Join-Path $Out 'latency.json'
$PipelineOut = Join-Path $Out 'pipeline_D.json'
$ManifestOut = Join-Path $Out 'manifest.json'

Write-Log "=== RTX 4060 runbook start (DryRun=$DryRun) ==="
Write-Log "Results=$Results Data=$Data Out=$Out Source=$Source"

# --- Step 1: GPU probe ---
Write-Host 'STEP 1/5: nvidia-smi -> gpu.json'
$smiArgs = @('--query-gpu=name,driver_version,memory.total', '--format=csv')
Write-Log ("step1 : nvidia-smi {0}" -f ($smiArgs -join ' '))
$smiRaw = & nvidia-smi @smiArgs 2>&1
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed: $smiRaw" }
$smiText = ($smiRaw | Out-String).Trim()
Write-Log "nvidia-smi output:`n$smiText"
$lines = @($smiText -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($lines.Count -lt 2) { throw "unexpected nvidia-smi CSV: $smiText" }
$cols = @($lines[1] -split ',' | ForEach-Object { $_.Trim() })
$gpuObj = [ordered]@{
    name            = $cols[0]
    driver_version  = $(if ($cols.Count -gt 1) { $cols[1] } else { $null })
    memory_total    = $(if ($cols.Count -gt 2) { $cols[2] } else { $null })
    raw_csv         = $smiText
}
($gpuObj | ConvertTo-Json -Depth 5) + [Environment]::NewLine |
    Set-Content -LiteralPath $GpuJson -Encoding UTF8
if (-not $AllowOtherGpu -and ($gpuObj.name -notmatch '4060')) {
    throw ("GPU name '{0}' does not contain '4060' (pass -AllowOtherGpu for provisional runs)" -f $gpuObj.name)
}
Write-Log ("GPU OK: {0}" -f $gpuObj.name)

# --- Step 2: ENV gate ---
Write-Host 'STEP 2/5: gate_env.py (must print ENV PASS)'
if (-not $DryRun -and (Test-Path -LiteralPath $EnvOut)) {
    throw "refusing to overwrite $EnvOut"
}
Invoke-Python 'step2' $PyCmd @($GateEnv, '--out', $EnvOut)
if (-not $DryRun) {
    $envReport = Get-Content -LiteralPath $EnvOut -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($envReport.status -ne 'PASS') {
        throw 'ENV FAIL (gate_env.py did not report ENV PASS)'
    }
    Write-Log 'ENV PASS'
}

# --- Step 3: latency ---
Write-Host 'STEP 3/5: benchmark_latency.py -> latency.json'
if (-not $DryRun -and (Test-Path -LiteralPath $LatencyOut)) {
    throw "refusing to overwrite $LatencyOut"
}
Invoke-Python 'step3' $PyCmd @($Benchmark, '--results', $Results, '--data', $Data, '--out', $LatencyOut)

# --- Step 4: parallel config D ---
Write-Host 'STEP 4/5: parallel_runner.py config D -> pipeline_D.json'
if (-not $DryRun -and (Test-Path -LiteralPath $PipelineOut)) {
    throw "refusing to overwrite $PipelineOut"
}
$step4Args = @(
    $Parallel,
    '--mode', 'both',
    '--source', $Source,
    '--every', 'depth_da2_small=3',
    '--source-fps', '30',
    '--max-inflight', '2',
    '--stale-ms', '300',
    '--out', $PipelineOut
)
$bestPt = $null
if (Test-Path -LiteralPath $Results) {
    $hit = Get-ChildItem -LiteralPath $Results -Recurse -Filter 'best.pt' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($hit) { $bestPt = $hit.FullName }
}
if ($bestPt) {
    $step4Args += @('--yolo', $bestPt)
}
$laneOnnx = Join-Path $RepoRoot 'models\lane_onnx\ufld-r18.onnx'
if (Test-Path -LiteralPath $laneOnnx) {
    $step4Args += @('--lane-onnx', $laneOnnx)
}
Invoke-Python 'step4' $PyCmd $step4Args

# --- Step 5: manifest ---
Write-Host 'STEP 5/5: write manifest.json'
$EndUtc = [DateTime]::UtcNow.ToString('o')
$gitCommit = $null
try {
    Push-Location $RepoRoot
    $gitCommit = (& git rev-parse HEAD 2>$null)
    if ($LASTEXITCODE -ne 0) { $gitCommit = $null } else { $gitCommit = [string]$gitCommit.Trim() }
} finally {
    Pop-Location
}

Write-Log ("step5 : write {0} (GPU + git_commit={1} + sha256 of inputs/outputs)" -f $ManifestOut, $gitCommit)
if ($DryRun) {
    Write-Log '(DryRun) skipped writing manifest.json'
} else {
    $hashMap = [ordered]@{}
    function Add-Hash([string]$Path) {
        if ([string]::IsNullOrWhiteSpace($Path)) { return }
        if (Test-Path -LiteralPath $Path -PathType Leaf) {
            $hashMap[$Path] = Get-FileSha256 $Path
        }
    }
    Add-Hash $Data
    Add-Hash $Source
    Add-Hash $GpuJson
    Add-Hash $EnvOut
    Add-Hash $LatencyOut
    Add-Hash $PipelineOut
    Add-Hash $LogPath
    if (Test-Path -LiteralPath $Results) {
        Get-ChildItem -LiteralPath $Results -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like 'result_*.json' -or $_.Name -eq 'best.pt' } |
            ForEach-Object { Add-Hash $_.FullName }
    }
    $manifest = [ordered]@{
        schema       = 'rtx4060-runbook-manifest-v1'
        start_utc    = $StartUtc
        end_utc      = $EndUtc
        git_commit   = $gitCommit
        gpu          = $gpuObj
        inputs       = [ordered]@{ results = $Results; data = $Data; source = $Source }
        outputs      = [ordered]@{
            gpu_json     = $GpuJson
            gate_env     = $EnvOut
            latency_json = $LatencyOut
            pipeline_D   = $PipelineOut
            runbook_log  = $LogPath
        }
        sha256       = $hashMap
        dry_run      = $false
    }
    ($manifest | ConvertTo-Json -Depth 8) + [Environment]::NewLine |
        Set-Content -LiteralPath $ManifestOut -Encoding UTF8
    $hashMap[$LogPath] = Get-FileSha256 $LogPath
    $hashMap[$ManifestOut] = Get-FileSha256 $ManifestOut
    $manifest.sha256 = $hashMap
    $manifest.end_utc = [DateTime]::UtcNow.ToString('o')
    ($manifest | ConvertTo-Json -Depth 8) + [Environment]::NewLine |
        Set-Content -LiteralPath $ManifestOut -Encoding UTF8
}

Write-Log '=== RTX 4060 runbook done ==='
Write-Host 'RUNBOOK OK'
exit 0
