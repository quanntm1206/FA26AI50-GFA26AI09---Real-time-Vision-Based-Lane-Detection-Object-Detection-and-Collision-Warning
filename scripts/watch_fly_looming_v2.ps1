[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [switch]$Once,
    [ValidateRange(1, 60)]
    [int]$PollSeconds = 1,
    [ValidateRange(5, 120)]
    [int]$WindowWaitSeconds = 30
)

$ErrorActionPreference = 'Stop'
$RunDir = [System.IO.Path]::GetFullPath($RunDir)
$statusPath = Join-Path $RunDir 'run_status.json'
$launcherPath = Join-Path $RunDir 'launcher_metadata.json'
$presencePath = Join-Path $RunDir 'monitor_presence.json'

if ([System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT -and
    -not ('FlyLoomingWindowProbe' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class FlyLoomingWindowProbe {
    private delegate bool EnumWindowsCallback(IntPtr handle, IntPtr extraData);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsCallback callback, IntPtr extraData);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr handle);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr handle, StringBuilder text, int maxCount);

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr handle, out uint processId);

    public static long FindVisibleWindowHandle(string expectedTitle) {
        if (String.IsNullOrWhiteSpace(expectedTitle)) return 0;
        IntPtr found = IntPtr.Zero;
        EnumWindows(delegate(IntPtr handle, IntPtr extraData) {
            if (!IsWindowVisible(handle)) return true;
            StringBuilder title = new StringBuilder(512);
            GetWindowText(handle, title, title.Capacity);
            if (title.Length == 0 || title.ToString().IndexOf(expectedTitle, StringComparison.OrdinalIgnoreCase) < 0) return true;
            found = handle;
            return false;
        }, IntPtr.Zero);
        return found.ToInt64();
    }

    public static string GetWindowTitle(long rawHandle) {
        StringBuilder title = new StringBuilder(512);
        GetWindowText(new IntPtr(rawHandle), title, title.Capacity);
        return title.ToString();
    }

    public static int GetWindowProcessId(long rawHandle) {
        uint processId;
        GetWindowThreadProcessId(new IntPtr(rawHandle), out processId);
        return (int)processId;
    }
}
'@
}

function Read-JsonRecord([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try { return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable } catch { return $null }
}

function Write-MonitorPresence([hashtable]$Status, [hashtable]$Launcher) {
    $runId = [string]$Launcher.run_id
    $expectedTitle = [string]$Launcher.monitor_expected_title
    $windowHandle = 0L
    $windowTitle = ''
    $windowPid = 0
    if ([System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT) {
        try {
            $windowHandle = [FlyLoomingWindowProbe]::FindVisibleWindowHandle($expectedTitle)
            if ($windowHandle -gt 0) {
                $windowTitle = [FlyLoomingWindowProbe]::GetWindowTitle($windowHandle)
                $windowPid = [FlyLoomingWindowProbe]::GetWindowProcessId($windowHandle)
            }
        } catch { }
    }
    $visibleWindowConfirmed = ($windowHandle -gt 0) -and
        ($windowTitle.IndexOf($expectedTitle, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    $payload = @{
        schema = 'fly_looming_v2_monitor_presence'
        run_id = $runId
        monitor_pid = $PID
        host_name = $Host.Name
        monitor_kind = [string]$Launcher.monitor_kind
        interactive = $visibleWindowConfirmed
        phase_observed = [string]$Status.phase
        status_observed = [string]$Status.status
        exit_code_observed = $Status.exit_code
        visible_window_confirmed = $visibleWindowConfirmed
        visible_window_handle = $windowHandle
        visible_window_title = $windowTitle
        visible_window_pid = $windowPid
        window_proof_method = if ($visibleWindowConfirmed) { 'win32_visible_title_match' } else { 'none' }
        updated_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        artifact_directory = $RunDir
    }
    $temporary = "$presencePath.tmp.$([guid]::NewGuid().ToString('N'))"
    [System.IO.File]::WriteAllText($temporary, (ConvertTo-Json -InputObject $payload -Depth 8) + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    if ([System.IO.File]::Exists($presencePath)) {
        [System.IO.File]::Move($temporary, $presencePath, $true)
    } else {
        [System.IO.File]::Move($temporary, $presencePath)
    }
    return $payload
}

try {
    if (-not (Test-Path -LiteralPath $RunDir -PathType Container)) { throw "Run directory not found: $RunDir" }
    $launcher = Read-JsonRecord $launcherPath
    if ($null -eq $launcher -or $launcher.schema -ne 'fly_looming_v2_launcher_metadata' -or
        $launcher.monitor_kind -ne 'wsl_terminal' -or
        $launcher.monitor_expected_title -ne "Fly Looming V2 $($launcher.run_id)") {
        throw 'Monitor tracker requires valid WSL terminal launcher metadata.'
    }
    $startedAt = [DateTimeOffset]::UtcNow
    $seenVisibleWindow = $false
    while ($true) {
        $status = Read-JsonRecord $statusPath
        if ($null -eq $status) {
            $status = @{
                run_id = [string]$launcher.run_id
                phase = [string]$launcher.phase
                status = 'starting'
                exit_code = $null
            }
        }
        if ($status.run_id -ne $launcher.run_id -or $status.phase -ne $launcher.phase) {
            throw 'Monitor tracker rejected run status that does not match launcher metadata.'
        }
        $presence = Write-MonitorPresence $status $launcher
        if ($presence.visible_window_confirmed) {
            $seenVisibleWindow = $true
        } elseif ($seenVisibleWindow) {
            break
        }
        $waitedSeconds = ([DateTimeOffset]::UtcNow - $startedAt).TotalSeconds
        if ($Once) { break }
        if ($status.status -in @('complete', 'failed', 'interrupted') -and
            ($presence.visible_window_confirmed -or $waitedSeconds -ge $WindowWaitSeconds)) { break }
        if (-not $seenVisibleWindow -and $waitedSeconds -ge $WindowWaitSeconds) { break }
        Start-Sleep -Seconds $PollSeconds
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
