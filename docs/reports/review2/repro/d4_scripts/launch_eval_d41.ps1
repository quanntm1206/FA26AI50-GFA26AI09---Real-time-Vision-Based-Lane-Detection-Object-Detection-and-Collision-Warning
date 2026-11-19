# Wait for the three D4.1 fold-A mask-on results, then score fold B and write the comparison.
$ErrorActionPreference = "Stop"
$runs = "D:\FA26AI71_d4\runs_foldA_d41"
$log = "D:\FA26AI71_d4\scripts\launch_eval_d41.log"
$jobs = @(
    "d41_foldA_s17_maskon",
    "d41_foldA_s29_maskon",
    "d41_foldA_s43_maskon"
)
function Write-Log([string]$msg) {
    $line = "{0} {1}" -f (Get-Date -Format s), $msg
    Add-Content -Path $log -Value $line
    Write-Output $line
}
Write-Log "waiting for result.json"
while ($true) {
    $ready = @($jobs | Where-Object { Test-Path (Join-Path (Join-Path $runs $_) "result.json") })
    if ($ready.Count -ge 3) { break }
    Start-Sleep -Seconds 60
}
Write-Log "three result.json files are ready"
& wsl -d Ubuntu-E -- bash -lc "tr -d '\r' < /mnt/d/FA26AI71_d4/scripts/eval_d41.sh > /tmp/eval_d41.sh && bash /tmp/eval_d41.sh" 2>&1 |
    ForEach-Object { Add-Content -Path $log -Value $_; $_ }
if ($LASTEXITCODE -ne 0) {
    Write-Log "eval_d41.sh failed exit=$LASTEXITCODE"
    exit $LASTEXITCODE
}
if (-not (Test-Path "D:\FA26AI71_d4\eval_d41\d41_compare_v1.json")) {
    Write-Log "missing d41_compare_v1.json after eval"
    exit 2
}
Write-Log "ok d41_compare_v1.json"
