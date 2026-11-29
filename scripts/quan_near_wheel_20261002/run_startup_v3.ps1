# Phase B retry under DIFFERENT conditions (run cg_carla_startup_20261002), requested explicitly by the user
# on 2026-10-02 ("chạy carla cho lane trên máy này").
# Differences vs bx/by/cc (all aborted at <0.6 GiB available physical):
#   1. Guard is pagefile-aware: low physical memory during UE4 load means paging, not failure.
#      Abort only if free commit < 3 GiB (real OOM risk), OR available physical < 0.2 GiB for 30 consecutive
#      1 s samples (sustained thrash), OR no probe result within 600 s. Declared before launch.
#   2. On success CARLA is LEFT RUNNING (pid recorded) so Phase C can capture; Docker restore is deferred.
# Operational guard only - not a label/predictor quality gate. Warning stays OFF.
$ErrorActionPreference = 'Stop'
$Run = $PSScriptRoot
$Carla = 'E:\FA26AI71_Quan\tools\carla\0.9.16\CarlaUE4.exe'
$Py = 'E:\FA26AI71_Quan\tools\carla\venv\Scripts\python.exe'
$Port = 2018

function Mem {
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{ phys = [math]::Round($os.FreePhysicalMemory / 1MB, 3); commit = [math]::Round($os.FreeVirtualMemory / 1MB, 3) }
}
function Save($name, $obj) { $obj | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 (Join-Path $Run $name) }
if (Test-Path (Join-Path $Run 'decision_v1.json')) { throw 'run already decided; refusing to overwrite' }

$containers = @(docker ps --format '{{.Names}}')
$stats = @(docker stats --no-stream --format '{{.Name}}|{{.CPUPerc}}')
$busy = @($stats | Where-Object { [double](($_ -split '\|')[1].TrimEnd('%')) -ge 5 })
$before = [ordered]@{ utc = (Get-Date).ToUniversalTime().ToString('o'); mem = (Mem); containers = $containers; container_cpu = $stats; idle = ($busy.Count -eq 0) }
Save 'state_before_v1.json' $before
if (-not $before.idle) { Save 'decision_v1.json' @{ status = 'no_go_workload_not_idle'; warning = 'OFF' }; exit 3 }

Get-Process 'Docker Desktop' -ErrorAction SilentlyContinue | Stop-Process -Force
wsl.exe --shutdown
Start-Sleep -Seconds 15
$afterStop = Mem

$probeOut = Join-Path $Run 'rpc_probe_v2.json'
$carlaProc = Start-Process -FilePath $Carla -ArgumentList '-RenderOffScreen', '-quality-level=Low', '-nosound', "-carla-rpc-port=$Port" `
    -RedirectStandardOutput (Join-Path $Run 'carla_stdout.log') -RedirectStandardError (Join-Path $Run 'carla_stderr.log') -PassThru
$probe = Start-Process -FilePath $Py -ArgumentList (Join-Path $Run 'rpc_probe_v2.py'), '--port', $Port, '--output', $probeOut, '--deadline-s', '570' `
    -RedirectStandardOutput (Join-Path $Run 'probe_stdout.log') -RedirectStandardError (Join-Path $Run 'probe_stderr.log') -PassThru -NoNewWindow
$samples = @(); $low = 0; $abort = $null; $t0 = Get-Date
while ($true) {
    Start-Sleep -Seconds 1
    $m = Mem; $el = [int]((Get-Date) - $t0).TotalSeconds
    $alive = [bool](Get-Process -Id $carlaProc.Id -ErrorAction SilentlyContinue) -or [bool](Get-Process CarlaUE4* -ErrorAction SilentlyContinue)
    $samples += [pscustomobject]@{ elapsed_s = $el; free_physical_gb = $m.phys; free_commit_gb = $m.commit; carla_alive = $alive }
    if ($m.phys -lt 0.2) { $low++ } else { $low = 0 }
    if ($low -ge 30) { $abort = 'available_below_0.2GiB_30s'; break }
    if ($m.commit -lt 3) { $abort = 'commit_below_3GiB'; break }
    if (-not $alive) { $abort = 'carla_process_exited'; break }
    if ($probe.HasExited) { break }
    if ($el -ge 600) { $abort = 'timeout_600s'; break }
}
$samples | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $Run 'memory_samples_v1.csv')
if (-not $probe.HasExited) { Stop-Process -Id $probe.Id -Force -ErrorAction SilentlyContinue }
$probeResult = if (Test-Path $probeOut) { Get-Content $probeOut -Raw | ConvertFrom-Json } else { $null }
$ok = $probeResult -and $probeResult.status -eq 'rpc_up_map_confirmed' -and $probeResult.sensor_sync_pass

$restored = $false
if ($ok) {
    $carlaPids = @(Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    Set-Content -Encoding utf8 (Join-Path $Run 'carla_running_pids.txt') ($carlaPids -join ',')
} else {
    taskkill.exe /PID $carlaProc.Id /T /F | Out-Null
    Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 5
    Start-Process 'C:\Program Files\Docker\Docker\Docker Desktop.exe'
    for ($i = 0; $i -lt 60 -and -not $restored; $i++) { Start-Sleep -Seconds 5; docker info *> $null; if ($LASTEXITCODE -eq 0) { $restored = $true } }
    if ($restored) {
        foreach ($c in $containers) { docker start $c *> $null }
        $extra = @(docker ps --format '{{.Names}}' | Where-Object { $_ -notin $containers })
        foreach ($c in $extra) { docker stop $c *> $null }
        Set-Content -Encoding utf8 (Join-Path $Run 'restore_extra_containers_stopped_v1.txt') ($extra -join "`n")
    }
}
$minPhys = ($samples | Measure-Object free_physical_gb -Minimum).Minimum
$minCommit = ($samples | Measure-Object free_commit_gb -Minimum).Minimum
$status = if ($ok) { 'go_rpc_map_sensor_sync_confirmed_carla_kept_running' } elseif ($abort) { "no_go_$abort" } elseif ($probeResult) { "no_go_$($probeResult.status)" } else { 'no_go_no_probe_result' }
Save 'decision_v1.json' ([ordered]@{
    schema = 'quan-carla-startup-decision-v3'; run_id = 'cg_carla_startup_20261002'; status = $status; abort_reason = $abort
    requested_by_user = 'chạy carla cho lane trên máy này (2026-10-02)'
    watchdog = 'pagefile-aware: abort if free commit <3 GiB, or available physical <0.2 GiB for 30 consecutive 1 s samples, or 600 s'
    differs_from_previous = 'ce reached RPC (0.9.16, 40 s) but CLI map arg was ignored (Town10HD_Opt); this run loads Town04_Opt via client.load_world'
    mem_before_stop = $before.mem; mem_after_wsl_stop = $afterStop; min_free_physical_gb = $minPhys; min_free_commit_gb = $minCommit
    samples = $samples.Count; probe = $probeResult
    carla_args = 'default map then client.load_world(Town04_Opt); -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=2018'
    docker = @{ stopped_containers = $containers; restored_now = $restored; restore_deferred = [bool]$ok }
    town05_used = $false; new_labels = 0; warning = 'OFF'; reboot_performed = $false })
Get-Content (Join-Path $Run 'decision_v1.json') -Raw
