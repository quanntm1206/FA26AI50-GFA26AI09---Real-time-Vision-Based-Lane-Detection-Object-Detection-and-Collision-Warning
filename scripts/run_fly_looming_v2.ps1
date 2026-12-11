[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Diagnose', 'Dev', 'Val', 'Integration', 'CCD')]
    [string]$Phase,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string]$RunId,

    [string]$ArtifactRoot,
    [string]$ConfigPath,
    [string]$ManifestPath,
    [string]$Split,
    [string]$FrozenParametersPath,
    [string]$ValidationSummaryPath,
    [string]$ValidationToken,
    [string]$ResumeRun,
    [int]$MaxRecords,
    [switch]$QuickSmoke,
    [switch]$OpenMonitor,
    [switch]$NoMonitor,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
# Print run paths as UTF-8 so folders with Vietnamese names survive redirected output
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$defaultConfig = Join-Path $repoRoot 'configs/depth/fly_looming_v2.yaml'
$workerPath = Join-Path $PSScriptRoot 'run_fly_looming_v2_worker.ps1'
$watcherPath = Join-Path $PSScriptRoot 'watch_fly_looming_v2.ps1'

function Resolve-RepoPath([string]$Path) {
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function ConvertTo-NativeArgumentLine([string[]]$Arguments) {
    $quoted = foreach ($argument in $Arguments) {
        '"' + ([string]$argument).Replace('"', '\"') + '"'
    }
    return ($quoted -join ' ')
}

function Resolve-UbuntuWslDistro([string]$WslExecutable) {
    $rawDistros = @(& $WslExecutable -l -q 2>$null)
    if ($LASTEXITCODE -ne 0) { throw "Could not list installed WSL distributions using '$WslExecutable -l -q'." }
    $distros = @($rawDistros | ForEach-Object { ([string]$_ -replace "`0", '').Trim() } | Where-Object { $_ })
    $ubuntuDistros = @($distros | Where-Object { $_ -match '^(?i:Ubuntu)(?:[-_ ]|$)' })
    if ($ubuntuDistros.Count -ne 1) {
        $found = if ($ubuntuDistros.Count -eq 0) { '(none)' } else { $ubuntuDistros -join ', ' }
        throw "Expected exactly one installed Ubuntu WSL distribution; found: $found."
    }
    return [string]$ubuntuDistros[0]
}

function ConvertTo-WslPath([string]$WslExecutable, [string]$Distro, [string]$WindowsPath) {
    $rawPath = @(& $WslExecutable -d $Distro --exec wslpath -a $WindowsPath 2>$null)
    if ($LASTEXITCODE -ne 0) { throw "Could not convert the Windows log path for WSL distribution '$Distro'." }
    $wslPath = (($rawPath -join [Environment]::NewLine) -replace "`0", '').Trim()
    if (-not $wslPath.StartsWith('/') -or $wslPath.Contains([Environment]::NewLine)) {
        throw "WSL returned an invalid log path for distribution '$Distro'."
    }
    return $wslPath
}

function ConvertTo-BashSingleQuoted([string]$Value) {
    return "'" + $Value.Replace("'", "'\''") + "'"
}

function Write-AtomicJson([string]$Path, [object]$Value) {
    $directory = Split-Path -Parent $Path
    [void][System.IO.Directory]::CreateDirectory($directory)
    $temporary = "$Path.tmp.$([guid]::NewGuid().ToString('N'))"
    $json = ConvertTo-Json -InputObject $Value -Depth 20
    [System.IO.File]::WriteAllText(
        $temporary,
        $json + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    if ([System.IO.File]::Exists($Path)) {
        [System.IO.File]::Move($temporary, $Path, $true)
    } else {
        [System.IO.File]::Move($temporary, $Path)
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

function Assert-SafeResumeStatus([hashtable]$Status, [string]$ExpectedRunId, [string]$ExpectedPhase) {
    if ($Status.schema -ne 'fly_looming_v2_run_status' -or
        $Status.run_id -ne $ExpectedRunId -or $Status.phase -ne $ExpectedPhase) {
        throw 'Resume status does not match the requested V2 run.'
    }
    if ($Status.status -notin @('failed', 'interrupted')) {
        throw "Resume is allowed only for failed or interrupted runs; current status is '$($Status.status)'."
    }
    $workerPid = 0
    try { $workerPid = [int]$Status.worker_pid } catch { $workerPid = 0 }
    if ($workerPid -gt 0 -and (Get-Process -Id $workerPid -ErrorAction SilentlyContinue)) {
        throw "Resume refused because worker process $workerPid is still active."
    }
}

function Find-VisibleDiagnoseSmoke([string]$Root) {
    if (-not (Test-Path -LiteralPath $Root -PathType Container)) { return $null }
    $runDirectories = @(Get-ChildItem -LiteralPath $Root -Directory -ErrorAction SilentlyContinue |
        Sort-Object -Property LastWriteTimeUtc -Descending)
    foreach ($candidateDirectory in $runDirectories) {
        $candidateRunDir = $candidateDirectory.FullName
        $status = Read-JsonRecord (Join-Path $candidateRunDir 'run_status.json')
        $smoke = Read-JsonRecord (Join-Path $candidateRunDir 'smoke_artifact.json')
        $launcher = Read-JsonRecord (Join-Path $candidateRunDir 'launcher_metadata.json')
        $presence = Read-JsonRecord (Join-Path $candidateRunDir 'monitor_presence.json')
        if ($null -eq $status -or $null -eq $smoke -or $null -eq $launcher -or $null -eq $presence) { continue }
        if ($status.schema -ne 'fly_looming_v2_run_status' -or
            $status.protocol_version -ne 2 -or
            $status.phase -ne 'Diagnose' -or $status.status -ne 'complete' -or $status.exit_code -ne 0) { continue }
        if ($smoke.schema -ne 'fly_looming_v2_diagnostic_smoke' -or
            $smoke.run_id -ne $status.run_id -or $smoke.phase -ne 'Diagnose' -or
            $smoke.exit_code -ne 0 -or $smoke.dev_grid_started -ne $false -or
            $smoke.validation_consumed -ne $false) { continue }
        $smokeCompletedAt = [DateTimeOffset]::MinValue
        try { $smokeCompletedAt = [DateTimeOffset]::Parse([string]$smoke.completed_at_utc) } catch { continue }
        $smokeAge = [DateTimeOffset]::UtcNow - $smokeCompletedAt
        if ($smokeAge -lt [TimeSpan]::FromMinutes(-5) -or $smokeAge -gt [TimeSpan]::FromHours(24)) { continue }
        if ($launcher.schema -ne 'fly_looming_v2_launcher_metadata' -or
            $launcher.run_id -ne $status.run_id -or $launcher.phase -ne 'Diagnose' -or
            $launcher.worker_pid -ne $status.worker_pid -or
            $launcher.monitor_open_requested -ne $true -or
            $launcher.monitor_kind -ne 'wsl_terminal' -or
            $launcher.monitor_expected_title -ne "Fly Looming V2 $($status.run_id)") { continue }
        if ($presence.schema -ne 'fly_looming_v2_monitor_presence' -or
            $presence.run_id -ne $status.run_id -or $presence.interactive -ne $true -or
            $presence.monitor_kind -ne 'wsl_terminal' -or
            $presence.phase_observed -ne 'Diagnose' -or $presence.status_observed -ne 'complete' -or
            $presence.exit_code_observed -ne 0 -or $presence.visible_window_confirmed -ne $true -or
            $presence.window_proof_method -ne 'win32_visible_title_match') { continue }
        $presenceUpdatedAt = [DateTimeOffset]::MinValue
        try { $presenceUpdatedAt = [DateTimeOffset]::Parse([string]$presence.updated_at_utc) } catch { continue }
        $presenceAge = [DateTimeOffset]::UtcNow - $presenceUpdatedAt
        if ($presenceAge -lt [TimeSpan]::FromMinutes(-5) -or $presenceAge -gt [TimeSpan]::FromHours(24)) { continue }
        $monitorPid = 0
        $windowHandle = 0L
        $windowPid = 0
        try { $monitorPid = [int]$presence.monitor_pid } catch { $monitorPid = 0 }
        try { $windowHandle = [long]$presence.visible_window_handle } catch { $windowHandle = 0L }
        try { $windowPid = [int]$presence.visible_window_pid } catch { $windowPid = 0 }
        $windowTitle = [string]$presence.visible_window_title
        $expectedTitle = "Fly Looming V2 $($status.run_id)"
        if ($monitorPid -le 0 -or $windowPid -le 0 -or $windowHandle -le 0 -or
            $windowTitle.IndexOf($expectedTitle, [StringComparison]::OrdinalIgnoreCase) -lt 0) { continue }
        return @{
            run_id = [string]$status.run_id
            artifact_directory = $candidateRunDir
            monitor_pid = $monitorPid
            window_handle = $windowHandle
            window_title = $windowTitle
            visible_window_pid = $windowPid
        }
    }
    return $null
}

try {
    if (-not (Test-Path -LiteralPath $defaultConfig -PathType Leaf)) {
        throw "V2 config not found: $defaultConfig"
    }
    if ([string]::IsNullOrWhiteSpace($ConfigPath)) { $ConfigPath = $defaultConfig }
    $ConfigPath = Resolve-RepoPath $ConfigPath
    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
        throw "Config not found: $ConfigPath"
    }
    $config = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
    if ($config.schema -ne 'fly_looming_experiment' -or [int]$config.protocol_version -ne 2) {
        throw 'Fly-Looming V2 runner requires a protocol_version=2 experiment config.'
    }

    if ([string]::IsNullOrWhiteSpace($ArtifactRoot)) {
        $ArtifactRoot = [string]$config.artifact_root
    }
    $ArtifactRoot = Resolve-RepoPath $ArtifactRoot
    $runDir = [System.IO.Path]::GetFullPath((Join-Path $ArtifactRoot $RunId))
    $launcherMetadataPath = Join-Path $runDir 'launcher_metadata.json'
    $monitorSmokeEvidence = $null
    if ($Phase -eq 'Dev') {
        $monitorSmokeEvidence = Find-VisibleDiagnoseSmoke $ArtifactRoot
    }
    $resumePath = $null
    if (-not [string]::IsNullOrWhiteSpace($ResumeRun)) {
        $resumePath = Resolve-RepoPath $ResumeRun
    }

    $source = 'synthetic'
    $selectedSplit = switch ($Phase) {
        'Dev' { 'dev' }
        'Val' { 'val' }
        'Integration' { if ($Split) { $Split } else { 'dev' } }
        'CCD' { 'val' }
        default { 'dev' }
    }
    if ($Phase -in @('Integration', 'CCD')) { $source = 'manifest' }
    if ($selectedSplit -notin @('dev', 'val')) { throw 'Split must be dev or val.' }
    if (($Phase -eq 'Dev' -and $selectedSplit -ne 'dev') -or ($Phase -eq 'Val' -and $selectedSplit -ne 'val') -or ($Phase -eq 'CCD' -and $selectedSplit -ne 'val')) {
        throw "Phase $Phase cannot run split $selectedSplit."
    }
    if ($Phase -in @('Integration', 'CCD') -and [string]::IsNullOrWhiteSpace($ManifestPath)) {
        throw "Phase $Phase requires -ManifestPath."
    }
    if ($Phase -in @('Integration', 'CCD')) {
        if ([string]::IsNullOrWhiteSpace($ValidationSummaryPath)) {
            throw "Phase $Phase requires a passed V2 validation summary."
        }
        $ValidationSummaryPath = Resolve-RepoPath $ValidationSummaryPath
        if (-not (Test-Path -LiteralPath $ValidationSummaryPath -PathType Leaf)) {
            throw "Validation summary not found: $ValidationSummaryPath"
        }
        $summary = Get-Content -LiteralPath $ValidationSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
        if ($summary.protocol_version -ne 'v2' -or $summary.split -ne 'val' -or $summary.conclusion -ne 'qualitative_only' -or $summary.v2_validation_gate.status -ne 'passed') {
            throw 'Integration/CCD is blocked unless the frozen V2 validation summary passed every gate.'
        }
    }

    $frozenLockPath = $null
    if ($Phase -eq 'Val') {
        if ([string]::IsNullOrWhiteSpace($FrozenParametersPath) -and $resumePath) {
            $FrozenParametersPath = Join-Path $resumePath 'frozen_parameters.json'
        }
        if ([string]::IsNullOrWhiteSpace($FrozenParametersPath)) {
            throw 'Val requires -FrozenParametersPath from a completed canonical dev run.'
        }
        $FrozenParametersPath = Resolve-RepoPath $FrozenParametersPath
        if (-not (Test-Path -LiteralPath $FrozenParametersPath -PathType Leaf)) {
            throw "Frozen parameters not found: $FrozenParametersPath"
        }
        $frozen = Get-Content -LiteralPath $FrozenParametersPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
        if ($frozen.schema -ne 'fly_looming_frozen_parameters' -or $frozen.status -ne 'complete' -or $frozen.protocol_version -ne 'v2' -or $frozen.source -ne 'synthetic' -or $frozen.selection_split -ne 'dev') {
            throw 'Val requires a complete frozen V2 synthetic dev bundle; one-shot validation was not consumed.'
        }
        if ($frozen.quick_smoke -eq $true) {
            throw 'Quick-smoke dev artifacts cannot be used for one-shot validation.'
        }
        if ($ValidationToken -cne 'CONSUME-FROZEN-V2-VALIDATION-ONCE') {
            throw 'Val requires -ValidationToken CONSUME-FROZEN-V2-VALIDATION-ONCE.'
        }
        $frozenLockPath = Join-Path $ArtifactRoot 'validation_consumed.lock.json'
        if (Test-Path -LiteralPath $frozenLockPath -PathType Leaf) {
            $lock = Get-Content -LiteralPath $frozenLockPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
            if ($lock.run_id -ne $RunId -or $lock.frozen_bundle_sha256 -ne (Get-FileHash -LiteralPath $FrozenParametersPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
                throw 'A V2 validation lock already exists for a different run or frozen bundle.'
            }
        }
    }

    $resumeMode = $false
    if ($Phase -eq 'Dev' -and $resumePath) {
        if (-not (Test-Path -LiteralPath $resumePath -PathType Container)) {
            throw "Resume directory not found: $resumePath"
        }
        if (-not [string]::Equals($resumePath, $runDir, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Dev resume path must be the target run directory for the supplied -RunId.'
        }
        $existingStatusPath = Join-Path $runDir 'run_status.json'
        if (-not (Test-Path -LiteralPath $existingStatusPath -PathType Leaf)) {
            throw 'Resume requires a run_status.json checkpoint; refusing unverified artifact reuse.'
        }
        $existingStatus = Get-Content -LiteralPath $existingStatusPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
        Assert-SafeResumeStatus $existingStatus $RunId 'Dev'
        $resumeMode = $true
    } elseif (Test-Path -LiteralPath $runDir) {
        throw "refusing to overwrite existing run: $runDir"
    }

    $pwsh = Get-Command pwsh -ErrorAction SilentlyContinue
    if ($pwsh) {
        $pwshPath = $pwsh.Source
    } else {
        $pwshPath = (Get-Command powershell -ErrorAction Stop).Source
    }
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    $pythonPath = if ($pythonCommand) { $pythonCommand.Source } else { 'python' }

    $workerArgs = @(
        '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $workerPath,
        '-Phase', $Phase, '-RunId', $RunId,
        '-ArtifactRoot', $ArtifactRoot, '-RunDir', $runDir,
        '-ConfigPath', $ConfigPath, '-Source', $source, '-Split', $selectedSplit,
        '-PythonPath', $pythonPath, '-RepoRoot', $repoRoot
    )
    $workerArgs += '-LauncherStart'
    if ($ManifestPath) { $workerArgs += @('-ManifestPath', (Resolve-RepoPath $ManifestPath)) }
    if ($FrozenParametersPath) { $workerArgs += @('-FrozenParametersPath', $FrozenParametersPath) }
    if ($ValidationSummaryPath) { $workerArgs += @('-ValidationSummaryPath', $ValidationSummaryPath) }
    if ($ValidationToken) { $workerArgs += @('-ValidationToken', $ValidationToken) }
    if ($MaxRecords -gt 0) { $workerArgs += @('-MaxRecords', [string]$MaxRecords) }
    if ($QuickSmoke) { $workerArgs += '-QuickSmoke' }
    if ($resumeMode) { $workerArgs += '-ResumeRun' }
    if ($Phase -eq 'Val') { $workerArgs += '-ValidationLockPath'; $workerArgs += $frozenLockPath }

    $interactiveHost = ($Host.Name -eq 'ConsoleHost') -and [Environment]::UserInteractive -and [string]::IsNullOrWhiteSpace($env:CI)
    $shouldOpenMonitor = -not $NoMonitor -and ($OpenMonitor -or $interactiveHost)
    $monitorKind = 'wsl_terminal'
    $monitorExpectedTitle = "Fly Looming V2 $RunId"
    $monitorExecutable = 'wt.exe'
    $monitorArguments = @()
    $wslDistro = $null
    $wslLogPath = $null
    if ($shouldOpenMonitor) {
        $wt = Get-Command wt.exe -ErrorAction SilentlyContinue
        if (-not $wt) { throw 'Visible WSL log monitoring requires Windows Terminal (wt.exe).' }
        $wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
        if (-not $wsl) { throw 'Visible WSL log monitoring requires wsl.exe.' }
        $monitorExecutable = $wt.Source
        $wslDistro = Resolve-UbuntuWslDistro $wsl.Source
        $wslLogPath = ConvertTo-WslPath $wsl.Source $wslDistro (Join-Path (Join-Path $runDir 'logs') 'run.log')
        $quotedWslLogPath = ConvertTo-BashSingleQuoted $wslLogPath
        $tailCommand = "exec tail -n +1 -F -- $quotedWslLogPath"
        $monitorArguments = @(
            '-w', 'new', 'new-tab', '--title', $monitorExpectedTitle,
            $wsl.Source, '-d', $wslDistro, '--', 'bash', '-lc', $tailCommand
        )
    }
    $workerCommandPreview = '"' + $pwshPath + '" ' + (ConvertTo-NativeArgumentLine $workerArgs)
    $monitorCommandPreview = '"' + $monitorExecutable + '" ' + (ConvertTo-NativeArgumentLine $monitorArguments)

    if ($DryRun) {
        Write-Output "phase=$Phase"
        Write-Output "run_id=$RunId"
        Write-Output "run_dir=$runDir"
        Write-Output "config=$ConfigPath"
        Write-Output "source=$source split=$selectedSplit protocol=v2"
        Write-Output "resume=$resumeMode"
        if ($Phase -eq 'Dev') {
            if ($monitorSmokeEvidence) {
                Write-Output "monitor_smoke_gate=passed diagnose_run_id=$($monitorSmokeEvidence.run_id)"
            } else {
                Write-Output 'monitor_smoke_gate=blocked reason=visible_diagnose_monitor_smoke_required'
            }
        } else {
            Write-Output 'monitor_smoke_gate=not_required'
        }
        Write-Output "worker=$workerCommandPreview"
        Write-Output "monitor_kind=$monitorKind open=$shouldOpenMonitor"
        if ($shouldOpenMonitor) { Write-Output "monitor=$monitorCommandPreview" }
        Write-Output 'gates: no grid before visible Diagnose monitor smoke; validation requires a complete frozen dev bundle and one-shot confirmation; Integration/CCD require passed validation.'
        return
    }

    if ($Phase -eq 'Dev' -and -not $monitorSmokeEvidence) {
        throw 'Dev is blocked until a successful visible Diagnose monitor smoke is recorded.'
    }

    [void][System.IO.Directory]::CreateDirectory($ArtifactRoot)
    if (-not $resumeMode) {
        try {
            [void][System.IO.Directory]::CreateDirectory($runDir)
        } catch {
            throw "Could not reserve run directory: $runDir. $($_.Exception.Message)"
        }
        if ((Get-ChildItem -LiteralPath $runDir -Force | Measure-Object).Count -gt 0) {
            throw "refusing to overwrite existing run: $runDir"
        }
    }
    if ($Phase -eq 'Val' -and -not (Test-Path -LiteralPath $frozenLockPath -PathType Leaf)) {
        $lockPayload = @{
            schema = 'fly_looming_v2_validation_lock'
            status = 'reserved'
            run_id = $RunId
            frozen_bundle_sha256 = (Get-FileHash -LiteralPath $FrozenParametersPath -Algorithm SHA256).Hash.ToLowerInvariant()
            consumed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        }
        $lockJson = ConvertTo-Json -InputObject $lockPayload -Depth 8
        $stream = [System.IO.File]::Open($frozenLockPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($lockJson + [Environment]::NewLine)
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
    }

    $launcherMetadata = @{
        schema = 'fly_looming_v2_launcher_metadata'
        phase = $Phase
        run_id = $RunId
        monitor_kind = $monitorKind
        monitor_open_requested = [bool]$shouldOpenMonitor
        monitor_expected_title = $monitorExpectedTitle
        monitor_pid = $null
        monitor_wsl_distro = $wslDistro
        worker_pid = $null
        started_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        validation_lock_path = $frozenLockPath
    }
    Write-AtomicJson $launcherMetadataPath $launcherMetadata

    $workerProcess = Start-Process -FilePath $pwshPath -ArgumentList (ConvertTo-NativeArgumentLine $workerArgs) -WindowStyle Hidden -PassThru
    $launcherMetadata.worker_pid = $workerProcess.Id
    Write-AtomicJson $launcherMetadataPath $launcherMetadata

    Write-Output "started phase=$Phase run_id=$RunId worker_pid=$($workerProcess.Id)"
    Write-Output "artifact_directory=$runDir"
    if ($shouldOpenMonitor) {
        $monitorProcess = Start-Process -FilePath $monitorExecutable -ArgumentList (ConvertTo-NativeArgumentLine $monitorArguments) -WindowStyle Normal -PassThru
        $launcherMetadata.monitor_pid = $monitorProcess.Id
        $launcherMetadata.monitor_launched_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        Write-AtomicJson $launcherMetadataPath $launcherMetadata
        $watcherArguments = @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $watcherPath, '-RunDir', $runDir)
        $watcherProcess = Start-Process -FilePath $pwshPath -ArgumentList (ConvertTo-NativeArgumentLine $watcherArguments) -WindowStyle Hidden -PassThru
        $launcherMetadata.monitor_tracker_pid = $watcherProcess.Id
        Write-AtomicJson $launcherMetadataPath $launcherMetadata
        Write-Output "visible_monitor=$monitorKind distro=$wslDistro pid=$($monitorProcess.Id) window_style=Normal"
        Write-Output "monitor_tracker_pid=$($watcherProcess.Id) window_style=Hidden"
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
