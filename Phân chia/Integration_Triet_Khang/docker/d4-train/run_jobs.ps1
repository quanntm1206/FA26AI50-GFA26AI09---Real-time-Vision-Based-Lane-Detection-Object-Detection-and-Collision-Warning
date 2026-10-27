# D4 host runner (Windows PowerShell 5.1 and 7). ASCII only so 5.1 does not misread UTF-8.
#   .\run_jobs.ps1 -Machine m2_friend -Work D:\d4_work -Step all
#   .\run_jobs.ps1 -Machine m2_friend -Work D:\d4_work -Step run [-Job <id>]
#   .\run_jobs.ps1 -Machine m3_laptop -JobsFile jobs_7c.json -Step run      (D4-7c zip package)
# Work layout: in\  data\  out\  logs\
# Image: fa26ai71-d4:<12 hex chars of git rev-parse HEAD, or of GIT_COMMIT.txt in a zip snapshot>
# all = build, preflight, setup, smoke. run is Drop 2 and is not part of all.
param(
    [ValidateSet('m1_quan', 'm2_friend', 'm3_laptop')]
    [string]$Machine = 'm2_friend',
    [string]$Work = 'D:\d4_work',
    [ValidateSet('preflight', 'build', 'setup', 'smoke', 'run', 'all')]
    [string]$Step = 'all',
    [string]$Job = '',
    [string]$JobsFile = 'jobs.json',
    [int]$MinDiskGB = 40
)

$ErrorActionPreference = 'Continue'
$script:Here = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$script:Repo = (Resolve-Path -LiteralPath (Join-Path $script:Here '..\..\..\..')).Path
if (-not $script:Here.StartsWith($script:Repo, [System.StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "FAIL cannot locate the repo root from $script:Here"
    exit 1
}
$relDir = $script:Here.Substring($script:Repo.Length).TrimStart('\', '/')
$script:RelDir = ($relDir -replace '\\', '/')
$script:RelPy = $script:RelDir + '/d4_job.py'
if (-not (Test-Path -LiteralPath (Join-Path $script:Here $JobsFile))) {
    Write-Host "FAIL missing $JobsFile next to run_jobs.ps1"
    exit 1
}
$script:JobsHost = Join-Path $script:Here $JobsFile
$script:JobsInContainer = '/repo/' + $script:RelDir + '/' + $JobsFile
$script:InDir = Join-Path $Work 'in'
$script:DataDir = Join-Path $Work 'data'
$script:OutDir = Join-Path $Work 'out'
$script:Logs = Join-Path $Work 'logs'

function Fail([string]$Message) {
    Write-Host "FAIL $Message"
    exit 1
}

foreach ($dir in @($script:InDir, $script:DataDir, $script:OutDir, $script:Logs)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    if (-not (Test-Path -LiteralPath $dir)) { Fail "cannot create $dir. Pick a -Work drive with free space." }
}

function Invoke-Logged {
    param([string]$Name, [scriptblock]$Action)
    $log = Join-Path $script:Logs ('{0}_{1}.log' -f $Name, (Get-Date -Format 'yyyyMMdd_HHmmss'))
    Write-Host "LOG $log"
    & $Action 2>&1 | Tee-Object -FilePath $log
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        Write-Host "FAIL step $Name exit $LASTEXITCODE. See $log"
        exit $LASTEXITCODE
    }
}

function Test-HostTools {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Fail 'docker is missing. Ask the human to install Docker Desktop with the WSL2 backend before any install.'
    }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        Fail 'nvidia-smi is missing. Ask the human to install the NVIDIA driver >= 570.65 and reboot.'
    }
    Write-Host 'host docker: present'
    Write-Host 'host nvidia-smi: present'
    & docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
    if ($LASTEXITCODE -ne 0) {
        Fail 'docker run --gpus all nvidia-smi failed. Enable the WSL2 backend and GPU in Docker Desktop, then retry: docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi'
    }
}

function Get-D4Image {
    $stamp = Join-Path $script:Repo 'GIT_COMMIT.txt'
    if (Test-Path -LiteralPath $stamp) {
        $commit = (Get-Content -LiteralPath $stamp -Raw).Trim()   # zip snapshot (git archive) has no .git
    } else {
        $commit = & git -C $script:Repo rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or -not $commit) {
            Fail 'git rev-parse HEAD failed. Clone the machine branch, then re-run this script from that clone.'
        }
    }
    $commit = $commit.Trim()
    $short = $commit.Substring(0, [Math]::Min(12, $commit.Length))
    $script:Commit = $commit
    $script:Image = 'fa26ai71-d4:' + $short
    Write-Host "IMAGE $script:Image"
}

function Invoke-D4 {
    param([string[]]$D4Args)
    & docker run --rm --gpus all --shm-size 8g -v "$($script:InDir):/in:ro" -v "$($script:DataDir):/data" -v "$($script:OutDir):/out" $script:Image python $script:RelPy @D4Args
}

function Get-ParentInContainer {
    if (Test-Path -LiteralPath (Join-Path $script:InDir 'd1_rfs_best.pt')) { return '/in/d1_rfs_best.pt' }
    if (Test-Path -LiteralPath (Join-Path $script:InDir 'd1_best.pt')) { return '/in/d1_best.pt' }
    Fail 'missing in\d1_rfs_best.pt (Drive file). d1_best.pt in in\ is also accepted.'
}

function Step-Build {
    Invoke-Logged 'build' {
        & docker build --build-arg "GIT_COMMIT=$($script:Commit)" -f (Join-Path $script:Here 'Dockerfile') -t $script:Image $script:Repo
    }
}

function Step-Preflight {
    $script:D4Args = @('preflight', '--inputs', '/in/inputs.sha256.json', '--out', '/out', '--min-disk-gb', [string]$MinDiskGB)
    Invoke-Logged 'preflight' { Invoke-D4 $script:D4Args }
}

function Step-Setup {
    $zip = Join-Path $script:InDir 'bdd100k_det_yolo_v2.zip'
    $side = Join-Path $script:InDir 'bdd100k_det_yolo_v2.zip.sha256.json'
    $ready = Join-Path $script:DataDir 'bdd100k_det_yolo\data_container.yaml'
    if ((Test-Path -LiteralPath $ready) -and -not (Test-Path -LiteralPath $zip)) {
        Write-Host "bdd already set up: $ready (zip not needed)"
    } else {
        if (-not (Test-Path -LiteralPath $zip) -or -not (Test-Path -LiteralPath $side)) {
            Fail "missing $zip and its .sha256.json. Put both files in in\ ."
        }
        $script:D4Args = @('setup-bdd', '--zip', '/in/bdd100k_det_yolo_v2.zip', '--work', '/data')
        Invoke-Logged 'setup' { Invoke-D4 $script:D4Args }
    }
    $packName = Get-MachinePackName
    $packZip = Join-Path $script:InDir $packName
    $packSide = Join-Path $script:InDir ($packName + '.sha256.json')
    if (Test-Path -LiteralPath $packZip) {
        if (-not (Test-Path -LiteralPath $packSide)) {
            Fail "missing in\$packName.sha256.json next to $packName"
        }
        $sideDoc = Get-Content -LiteralPath $packSide -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $sideDoc.sha256) {
            Fail "in\$packName.sha256.json has no sha256"
        }
        $script:D4Args = @('setup-pack', '--jobs', $script:JobsInContainer, '--machine', $Machine, '--in', '/in', '--work', '/data')
        Invoke-Logged 'setup-pack' { Invoke-D4 $script:D4Args }
    }
}

function Get-MachinePackName {
    $doc = Get-Content -LiteralPath $script:JobsHost -Raw -Encoding UTF8 | ConvertFrom-Json
    $name = ''
    if ($null -ne $doc.machines) {
        $node = $doc.machines.$Machine
        if ($null -ne $node -and $null -ne $node.pack -and $node.pack.name) {
            $name = [string]$node.pack.name
        }
    }
    if ([string]::IsNullOrWhiteSpace($name)) {
        return 'd4_pack_blurred.zip'
    }
    return $name.Trim()
}

function Step-Smoke {
    $script:D4Args = @('smoke', '--parent', (Get-ParentInContainer), '--data', '/data/bdd100k_det_yolo/data_container.yaml', '--out', '/out/smoke')
    Invoke-Logged 'smoke' { Invoke-D4 $script:D4Args }
}

function Step-Run {
    $doc = Get-Content -LiteralPath $script:JobsHost -Raw -Encoding UTF8 | ConvertFrom-Json
    $ran = $false
    foreach ($j in @($doc.jobs)) {
        if ($j.machine -ne $Machine) { continue }
        if ($j.id -like 'smoke_*') { continue }
        if ($Job -and $j.id -ne $Job) { continue }
        $ran = $true
        $result = Join-Path $script:OutDir ("results\{0}\result.json" -f $j.id)
        if (Test-Path -LiteralPath $result) {
            Write-Host "skip $($j.id) (result json exists)"
            continue
        }
        $script:D4Args = @(
            'run', '--job', [string]$j.id, '--jobs', $script:JobsInContainer,
            '--out', ("/out/results/{0}" -f $j.id),
            '--parent', (Get-ParentInContainer),
            '--data', '/data/bdd100k_det_yolo/data_container.yaml',
            '--pack', '/data/d4_pack',
            '--bdd', '/data/bdd100k_det_yolo'
        )
        $last = Join-Path $script:OutDir ("results\{0}\weights\last.pt" -f $j.id)
        if (Test-Path -LiteralPath $last) {
            Write-Host "resume $($j.id) from last.pt"
            $script:D4Args += '--resume'
        }
        $script:RunLog = 'run_' + $j.id
        Invoke-Logged $script:RunLog { Invoke-D4 $script:D4Args }
    }
    if (-not $ran) {
        $suffix = ''
        if ($Job) { $suffix = " id $Job" }
        Fail "no training job for machine $Machine$suffix"
    }
}

Invoke-Logged 'host' { Test-HostTools }
Get-D4Image

switch ($Step) {
    'build' { Step-Build }
    'preflight' { Step-Preflight }
    'setup' { Step-Setup }
    'smoke' { Step-Smoke }
    'run' { Step-Run }
    'all' {
        Step-Build
        Step-Preflight
        Step-Setup
        Step-Smoke
    }
}

Write-Host "DONE step $Step"
