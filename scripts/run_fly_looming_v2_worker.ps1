[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Diagnose', 'Dev', 'Val', 'Integration', 'CCD')]
    [string]$Phase,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string]$RunId,
    [Parameter(Mandatory = $true)]
    [string]$ArtifactRoot,
    [string]$RunDir,
    [ValidateSet('synthetic', 'manifest')]
    [string]$Source = 'synthetic',
    [ValidateSet('dev', 'val')]
    [string]$Split = 'dev',
    [string]$ConfigPath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'configs/depth/fly_looming_v2.yaml'),
    [string]$PythonPath = 'python',
    [string]$RepoRoot,
    [string]$ManifestPath,
    [string]$FrozenParametersPath,
    [string]$ValidationSummaryPath,
    [string]$ValidationToken,
    [string]$ValidationLockPath,
    [int]$MaxRecords,
    [switch]$QuickSmoke,
    [switch]$LauncherStart,
    [switch]$ResumeRun
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($RunDir)) { $RunDir = Join-Path $ArtifactRoot $RunId }
$RunDir = [System.IO.Path]::GetFullPath($RunDir)
$ArtifactRoot = [System.IO.Path]::GetFullPath($ArtifactRoot)
if ([string]::IsNullOrWhiteSpace($RepoRoot)) { $RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')) }
$RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
$logDirectory = Join-Path $RunDir 'logs'
$runLog = Join-Path $logDirectory 'run.log'
$stderrLog = Join-Path $logDirectory 'stderr.log'
$statusPath = Join-Path $RunDir 'run_status.json'
$workerLockPath = Join-Path $RunDir 'worker.lock'
$utf8 = [System.Text.UTF8Encoding]::new($false)
$started = [DateTimeOffset]::UtcNow
$lastHeartbeat = [DateTimeOffset]::UtcNow
$candidateCompleted = 0
$sequenceCompleted = 0
$currentCandidate = $null
$lastCheckpoint = $null
$status = @{}
$workerStarted = $false
$script:workerLock = $null

function Write-AtomicJson([string]$Path, [object]$Value) {
    $temporary = "$Path.tmp.$([guid]::NewGuid().ToString('N'))"
    $json = ConvertTo-Json -InputObject $Value -Depth 20
    [System.IO.File]::WriteAllText($temporary, $json + [Environment]::NewLine, $utf8)
    if ([System.IO.File]::Exists($Path)) {
        [System.IO.File]::Move($temporary, $Path, $true)
    } else {
        [System.IO.File]::Move($temporary, $Path)
    }
}

function Write-RunLog([string]$Line) {
    [System.IO.File]::AppendAllText($runLog, $Line + [Environment]::NewLine, $utf8)
    $script:status.log_updated_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
}

function Write-StderrLog([string]$Line) {
    [System.IO.File]::AppendAllText($stderrLog, $Line + [Environment]::NewLine, $utf8)
}

function Update-RunStatus([string]$State, [Nullable[int]]$ExitCode) {
    $status.status = $State
    $status.exit_code = $ExitCode
    $status.elapsed_seconds = [Math]::Round(([DateTimeOffset]::UtcNow - $started).TotalSeconds, 3)
    $status.candidate_completed = $candidateCompleted
    $status.current_candidate_id = $currentCandidate
    $status.sequence_completed = $sequenceCompleted
    $status.last_checkpoint = $lastCheckpoint
    $status.updated_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    Write-AtomicJson $statusPath $status
}

function Read-RunStatusRecord {
    if (-not (Test-Path -LiteralPath $statusPath -PathType Leaf)) { return $null }
    try {
        return Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
    } catch {
        throw "Could not read existing run status; refusing to reuse the run: $($_.Exception.Message)"
    }
}

function Assert-SafeResumeStatus([hashtable]$ExistingStatus) {
    if ($ExistingStatus.schema -ne 'fly_looming_v2_run_status' -or
        $ExistingStatus.run_id -ne $RunId -or $ExistingStatus.phase -ne $Phase) {
        throw 'Resume status does not match the requested V2 run.'
    }
    if ($ExistingStatus.status -notin @('failed', 'interrupted')) {
        throw "Resume is allowed only for failed or interrupted runs; current status is '$($ExistingStatus.status)'."
    }
    $existingWorkerPid = 0
    try { $existingWorkerPid = [int]$ExistingStatus.worker_pid } catch { $existingWorkerPid = 0 }
    if ($existingWorkerPid -gt 0 -and (Get-Process -Id $existingWorkerPid -ErrorAction SilentlyContinue)) {
        throw "Resume refused because worker process $existingWorkerPid is still active."
    }
}

function Read-JsonRecord([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try {
        return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
    } catch {
        return $null
    }
}

function Find-VisibleDiagnoseSmoke {
    if (-not (Test-Path -LiteralPath $ArtifactRoot -PathType Container)) { return $null }
    $now = [DateTimeOffset]::UtcNow
    $runDirectories = @(Get-ChildItem -LiteralPath $ArtifactRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object -Property LastWriteTimeUtc -Descending)
    foreach ($candidateDirectory in $runDirectories) {
        $candidateRunDir = $candidateDirectory.FullName
        $candidateStatus = Read-JsonRecord (Join-Path $candidateRunDir 'run_status.json')
        $smoke = Read-JsonRecord (Join-Path $candidateRunDir 'smoke_artifact.json')
        $launcher = Read-JsonRecord (Join-Path $candidateRunDir 'launcher_metadata.json')
        $presence = Read-JsonRecord (Join-Path $candidateRunDir 'monitor_presence.json')
        if ($null -eq $candidateStatus -or $null -eq $smoke -or $null -eq $launcher -or $null -eq $presence) { continue }
        if ($candidateStatus.schema -ne 'fly_looming_v2_run_status' -or
            $candidateStatus.protocol_version -ne 2 -or $candidateStatus.phase -ne 'Diagnose' -or
            $candidateStatus.status -ne 'complete' -or $candidateStatus.exit_code -ne 0) { continue }
        if ($smoke.schema -ne 'fly_looming_v2_diagnostic_smoke' -or
            $smoke.run_id -ne $candidateStatus.run_id -or $smoke.phase -ne 'Diagnose' -or
            $smoke.exit_code -ne 0 -or $smoke.dev_grid_started -ne $false -or
            $smoke.validation_consumed -ne $false) { continue }
        $smokeCompletedAt = [DateTimeOffset]::MinValue
        try { $smokeCompletedAt = [DateTimeOffset]::Parse([string]$smoke.completed_at_utc) } catch { continue }
        $smokeAge = $now - $smokeCompletedAt
        if ($smokeAge -lt [TimeSpan]::FromMinutes(-5) -or $smokeAge -gt [TimeSpan]::FromHours(24)) { continue }
        if ($launcher.schema -ne 'fly_looming_v2_launcher_metadata' -or
            $launcher.run_id -ne $candidateStatus.run_id -or $launcher.phase -ne 'Diagnose' -or
            $launcher.worker_pid -ne $candidateStatus.worker_pid -or
            $launcher.monitor_open_requested -ne $true -or
            $launcher.monitor_kind -ne 'wsl_terminal' -or
            $launcher.monitor_expected_title -ne "Fly Looming V2 $($candidateStatus.run_id)") { continue }
        if ($presence.schema -ne 'fly_looming_v2_monitor_presence' -or
            $presence.run_id -ne $candidateStatus.run_id -or $presence.interactive -ne $true -or
            $presence.monitor_kind -ne 'wsl_terminal' -or
            $presence.phase_observed -ne 'Diagnose' -or $presence.status_observed -ne 'complete' -or
            $presence.exit_code_observed -ne 0 -or $presence.visible_window_confirmed -ne $true -or
            $presence.window_proof_method -ne 'win32_visible_title_match') { continue }
        $presenceUpdatedAt = [DateTimeOffset]::MinValue
        try { $presenceUpdatedAt = [DateTimeOffset]::Parse([string]$presence.updated_at_utc) } catch { continue }
        $presenceAge = $now - $presenceUpdatedAt
        if ($presenceAge -lt [TimeSpan]::FromMinutes(-5) -or $presenceAge -gt [TimeSpan]::FromHours(24)) { continue }
        $monitorPid = 0
        $windowPid = 0
        $windowHandle = 0L
        try { $monitorPid = [int]$presence.monitor_pid } catch { $monitorPid = 0 }
        try { $windowPid = [int]$presence.visible_window_pid } catch { $windowPid = 0 }
        try { $windowHandle = [long]$presence.visible_window_handle } catch { $windowHandle = 0L }
        $expectedTitle = "Fly Looming V2 $($candidateStatus.run_id)"
        $windowTitle = [string]$presence.visible_window_title
        if ($monitorPid -le 0 -or $windowPid -le 0 -or $windowHandle -le 0 -or
            $windowTitle.IndexOf($expectedTitle, [StringComparison]::OrdinalIgnoreCase) -lt 0) { continue }
        return $candidateStatus.run_id
    }
    return $null
}

function Assert-DevStartEvidence {
    if (-not $LauncherStart) {
        throw 'Dev worker requires the launcher handoff and a validated visible Diagnose monitor smoke.'
    }
    $handoff = Read-JsonRecord (Join-Path $RunDir 'launcher_metadata.json')
    if ($null -eq $handoff -or
        $handoff.schema -ne 'fly_looming_v2_launcher_metadata' -or
        $handoff.phase -ne 'Dev' -or $handoff.run_id -ne $RunId) {
        throw 'Dev worker rejected missing or invalid launcher handoff metadata.'
    }
    $diagnoseRunId = Find-VisibleDiagnoseSmoke
    if ([string]::IsNullOrWhiteSpace($diagnoseRunId)) {
        throw 'Dev worker is blocked until a completed visible Diagnose monitor smoke using WSL is recorded within the previous 24 hours.'
    }
}

function Assert-StartPreconditions {
    $existingStatus = Read-RunStatusRecord
    if ($existingStatus) {
        if (-not $ResumeRun) {
            throw 'Existing run status requires -ResumeRun; refusing to overwrite worker status or logs.'
        }
        Assert-SafeResumeStatus $existingStatus
        return
    }
    if ($ResumeRun) {
        throw 'Resume requires an existing run_status.json checkpoint.'
    }

    if (Test-Path -LiteralPath $RunDir -PathType Container) {
        $entries = @(Get-ChildItem -LiteralPath $RunDir -Force)
        $unexpectedEntries = @($entries | Where-Object { $_.Name -notin @('launcher_metadata.json', 'worker.lock') })
        if ($unexpectedEntries.Count -gt 0) {
            throw "refusing to reuse non-empty run directory without a checkpoint: $RunDir"
        }
        if ($LauncherStart) {
            $metadataPath = Join-Path $RunDir 'launcher_metadata.json'
            $metadata = $null
            try {
                $metadata = Get-Content -LiteralPath $metadataPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
            } catch {
                throw 'Launcher start requires valid launcher_metadata.json before worker ownership begins.'
            }
            if ($metadata.schema -ne 'fly_looming_v2_launcher_metadata' -or
                $metadata.run_id -ne $RunId -or $metadata.phase -ne $Phase) {
                throw 'Launcher metadata does not match the requested V2 run.'
            }
        }
    }
}

function Acquire-WorkerLock {
    try {
        $script:workerLock = [System.IO.File]::Open(
            $workerLockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    } catch {
        throw "Could not acquire exclusive worker lock '$workerLockPath': $($_.Exception.Message)"
    }
    $script:workerLock.SetLength(0)
    $lockBytes = $utf8.GetBytes([string]$PID + [Environment]::NewLine)
    $script:workerLock.Write($lockBytes, 0, $lockBytes.Length)
    $script:workerLock.Flush()
}

function Update-ProgressFromLog([string]$Line) {
    if ($Line -match 'candidate_completed=(\d+)/(?<total>\d+)\s+candidate_id=(?<id>[A-Za-z0-9._-]+)') {
        $script:candidateCompleted = [int]$Matches[1]
        $script:status.candidate_total = [int]$Matches['total']
        $script:currentCandidate = $Matches['id']
        $script:lastCheckpoint = "candidate:$($Matches['id'])"
    } elseif ($Line -match 'sequence_completed=(\d+)/(?<total>\d+)\s+sequence_id=(?<id>\S+)') {
        $script:sequenceCompleted = [int]$Matches[1]
        $script:status.sequence_total = [int]$Matches['total']
        $script:lastCheckpoint = "sequence:$($Matches['id'])"
    } elseif ($Line -match 'selected_recall=(?<recall>[0-9.]+)') {
        $script:status.selected_recall = [double]$Matches['recall']
    }
}

function Invoke-ChildProcess([string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory) {
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $FilePath
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) { [void]$startInfo.ArgumentList.Add([string]$argument) }
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) { throw "Could not start $FilePath" }
    $status.child_pid = $process.Id
    Update-RunStatus 'running' $null
    Write-RunLog "child_started pid=$($process.Id) executable=$FilePath"
    $stdoutTask = $process.StandardOutput.ReadLineAsync()
    $stderrTask = $process.StandardError.ReadLineAsync()
    $stdoutEof = $false
    $stderrEof = $false
    while (-not $stdoutEof -or -not $stderrEof -or -not $process.HasExited) {
        $didWork = $false
        if (-not $stdoutEof -and $stdoutTask.IsCompleted) {
            $line = $stdoutTask.GetAwaiter().GetResult()
            if ($null -eq $line) { $stdoutEof = $true }
            else {
                Write-RunLog $line
                Update-ProgressFromLog $line
                $stdoutTask = $process.StandardOutput.ReadLineAsync()
            }
            $didWork = $true
        }
        if (-not $stderrEof -and $stderrTask.IsCompleted) {
            $line = $stderrTask.GetAwaiter().GetResult()
            if ($null -eq $line) { $stderrEof = $true }
            else {
                Write-StderrLog $line
                Write-RunLog "[stderr] $line"
                $stderrTask = $process.StandardError.ReadLineAsync()
            }
            $didWork = $true
        }
        if (([DateTimeOffset]::UtcNow - $script:lastHeartbeat).TotalSeconds -ge 30) {
            $script:lastHeartbeat = [DateTimeOffset]::UtcNow
            $script:lastCheckpoint = if ($script:lastCheckpoint) { $script:lastCheckpoint } else { 'heartbeat' }
            Update-RunStatus 'running' $null
            Write-RunLog "heartbeat phase=$Phase elapsed_seconds=$([Math]::Round(([DateTimeOffset]::UtcNow - $started).TotalSeconds, 1)) candidates=$candidateCompleted/$($status.candidate_total)"
            $didWork = $true
        }
        if (-not $didWork) { Start-Sleep -Milliseconds 100 }
    }
    $process.WaitForExit()
    return $process.ExitCode
}

function Get-EvaluatorArguments {
    $evaluator = Join-Path $RepoRoot 'scripts/evaluate_fly_looming.py'
    $args = [System.Collections.Generic.List[string]]::new()
    $args.Add('-u'); $args.Add($evaluator)
    $args.Add('--source'); $args.Add($Source)
    $args.Add('--split'); $args.Add($Split)
    $args.Add('--run-id'); $args.Add($RunId)
    $args.Add('--artifact-root'); $args.Add($ArtifactRoot)
    $args.Add('--config'); $args.Add($ConfigPath)
    $args.Add('--allow-orchestrated-run-dir')
    if ($ManifestPath) { $args.Add('--manifest'); $args.Add($ManifestPath) }
    if ($FrozenParametersPath) { $args.Add('--frozen-parameters'); $args.Add($FrozenParametersPath) }
    if ($ValidationSummaryPath) { $args.Add('--validation-summary'); $args.Add($ValidationSummaryPath) }
    if ($MaxRecords -gt 0) { $args.Add('--max-records'); $args.Add([string]$MaxRecords) }
    if ($QuickSmoke) { $args.Add('--quick-smoke') }
    return ,$args.ToArray()
}

try {
    if ($Phase -eq 'Dev') { Assert-DevStartEvidence }
    Assert-StartPreconditions
    if (-not (Test-Path -LiteralPath $RunDir -PathType Container)) {
        if ($ResumeRun) { throw "Resume directory not found: $RunDir" }
        [void][System.IO.Directory]::CreateDirectory($RunDir)
    }
    Acquire-WorkerLock
    # Recheck after acquiring the exclusive lock to close the preflight/start race.
    Assert-StartPreconditions
    [void][System.IO.Directory]::CreateDirectory($logDirectory)
    if (-not (Test-Path -LiteralPath $runLog)) { [System.IO.File]::WriteAllText($runLog, '', $utf8) }
    if (-not (Test-Path -LiteralPath $stderrLog)) { [System.IO.File]::WriteAllText($stderrLog, '', $utf8) }

    $existingStatus = Read-RunStatusRecord
    if ($existingStatus) {
        $status = $existingStatus
    } else {
        $status = @{
            schema = 'fly_looming_v2_run_status'; phase = $Phase; run_id = $RunId; protocol_version = 2
            status = 'starting'; exit_code = $null; worker_pid = $PID; elapsed_seconds = 0.0
            candidate_completed = 0; candidate_total = if ($Phase -eq 'Dev') { 405 } else { 0 }
            current_candidate_id = $null; sequence_completed = 0; sequence_total = $null
            selected_recall = $null; false_warning_count = $null; worst_lead_frames = $null
            median_lead_frames = $null; p50_latency_ms = $null; p95_latency_ms = $null
            peak_incremental_rss_mb = $null; repeat_median_drift_relative = $null
            last_checkpoint = $null; log_updated_at_utc = $null; artifact_directory = $RunDir
            started_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        }
    }
    $status.worker_pid = $PID
    $status.artifact_directory = $RunDir
    $status.validation_lock_path = $ValidationLockPath
    [System.IO.File]::WriteAllText((Join-Path $RunDir 'worker.pid'), [string]$PID + [Environment]::NewLine, $utf8)
    Update-RunStatus 'running' $null
    $workerStarted = $true
    Write-RunLog "worker_started phase=$Phase run_id=$RunId pid=$PID protocol=v2 artifact_directory=$RunDir"

    if ($Phase -eq 'Val') {
        if ($ValidationToken -cne 'CONSUME-FROZEN-V2-VALIDATION-ONCE') { throw 'Validation confirmation token missing; validation not started.' }
        if ([string]::IsNullOrWhiteSpace($FrozenParametersPath) -or -not (Test-Path -LiteralPath $FrozenParametersPath -PathType Leaf)) {
            throw 'A frozen V2 dev bundle is required for validation.'
        }
        $frozen = Get-Content -LiteralPath $FrozenParametersPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
        if ($frozen.status -ne 'complete' -or $frozen.protocol_version -ne 'v2' -or $frozen.quick_smoke -eq $true) {
            throw 'Frozen V2 bundle is incomplete or came from a quick smoke; validation not started.'
        }
        $consumedPath = Join-Path $RunDir 'validation_consumed.json'
        Write-AtomicJson $consumedPath @{
            schema = 'fly_looming_v2_validation_consumed'
            status = 'running'
            run_id = $RunId
            frozen_bundle_path = [System.IO.Path]::GetFullPath($FrozenParametersPath)
            frozen_bundle_sha256 = (Get-FileHash -LiteralPath $FrozenParametersPath -Algorithm SHA256).Hash.ToLowerInvariant()
            consumed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        }
    }

    if ($Phase -eq 'Diagnose') {
        $smokeCode = @'
import json
import sys
sys.path.insert(0, "src")
from adas_baselines.depth.looming import LoomingConfig, LoomingDetector
detector = LoomingDetector(LoomingConfig(width=16, height=12, confidence_model="residual_directional_v2"))
frame0 = [[0 for _ in range(16)] for _ in range(12)]
frame1 = [[0 for _ in range(16)] for _ in range(12)]
for y in range(4, 8):
    for x in range(6, 10):
        frame1[y][x] = 255
first = detector.update(frame0, 0.0, in_ego_path=True)
second = detector.update(frame1, 1.0 / 15.0, in_ego_path=True)
print(json.dumps({"smoke": "v2_core", "frames": 2, "motion_computations": detector.motion_computation_count, "first_reason": first.reason, "second_reason": second.reason}, sort_keys=True))
'@
        $codeFile = Join-Path $RunDir 'smoke_check.py'
        [System.IO.File]::WriteAllText($codeFile, $smokeCode, $utf8)
        $childExit = Invoke-ChildProcess $PythonPath @('-u', $codeFile) $RepoRoot
        $smokeArtifact = @{
            schema = 'fly_looming_v2_diagnostic_smoke'
            run_id = $RunId
            phase = $Phase
            completed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            exit_code = $childExit
            dev_grid_started = $false
            validation_consumed = $false
            core_smoke_log = $runLog
        }
        Write-AtomicJson (Join-Path $RunDir 'smoke_artifact.json') $smokeArtifact
    } else {
        $childExit = Invoke-ChildProcess $PythonPath (Get-EvaluatorArguments) $RepoRoot
    }

    if ($childExit -ne 0) {
        Write-RunLog "child_failed exit_code=$childExit"
        if ($Phase -eq 'Val' -and (Test-Path -LiteralPath (Join-Path $RunDir 'validation_consumed.json'))) {
            $consumed = Get-Content -LiteralPath (Join-Path $RunDir 'validation_consumed.json') -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
            $consumed.status = 'failed'
            $consumed.exit_code = $childExit
            Write-AtomicJson (Join-Path $RunDir 'validation_consumed.json') $consumed
        }
        Update-RunStatus 'failed' ([Nullable[int]]$childExit)
        exit $childExit
    }

    if ($Phase -eq 'Val' -and (Test-Path -LiteralPath (Join-Path $RunDir 'validation_consumed.json'))) {
        $consumed = Get-Content -LiteralPath (Join-Path $RunDir 'validation_consumed.json') -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
        $consumed.status = 'complete'
        $consumed.completed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        if (Test-Path -LiteralPath (Join-Path $RunDir 'final_summary.json')) {
            $summary = Get-Content -LiteralPath (Join-Path $RunDir 'final_summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
            $consumed.validation_status = $summary.v2_validation_gate.status
            $consumed.conclusion = $summary.conclusion
        }
        Write-AtomicJson (Join-Path $RunDir 'validation_consumed.json') $consumed
        if ($ValidationLockPath -and (Test-Path -LiteralPath $ValidationLockPath -PathType Leaf)) {
            $lock = Get-Content -LiteralPath $ValidationLockPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
            $lock.status = 'consumed'
            $lock.completed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            Write-AtomicJson $ValidationLockPath $lock
        }
    }
    Write-RunLog "worker_complete phase=$Phase run_id=$RunId"
    Update-RunStatus 'complete' ([Nullable[int]]0)
} catch {
    $message = $_.Exception.Message
    try {
        if ($workerStarted) {
            if (Test-Path -LiteralPath $stderrLog) { Write-StderrLog $message }
            if (Test-Path -LiteralPath $runLog) { Write-RunLog "worker_failed: $message" }
            Update-RunStatus 'failed' ([Nullable[int]]1)
        }
    } catch { }
    [Console]::Error.WriteLine($message)
    exit 1
} finally {
    if ($null -ne $script:workerLock) {
        $script:workerLock.Dispose()
        $script:workerLock = $null
    }
}
