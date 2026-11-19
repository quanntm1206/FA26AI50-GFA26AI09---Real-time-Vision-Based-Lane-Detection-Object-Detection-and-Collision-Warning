# Wait until all 6 fold-A runs have result.json, then hand T12 (evaluation) to Cursor.
$runs = 'D:\FA26AI71_d4\runs_foldA'
$jobs = 's17_maskon','s17_maskoff','s29_maskon','s29_maskoff','s43_maskon','s43_maskoff' | ForEach-Object { "d4_foldA_$_" }
while ($true) {
    $missing = $jobs | Where-Object { -not (Test-Path "$runs\$_\result.json") }
    if (-not $missing) { break }
    Start-Sleep -Seconds 300
}
Write-Host "fold A done $(Get-Date -Format s); launching Cursor T12"
Copy-Item 'D:\FA26AI71_d4\scripts\CURSOR_TASK_T12.md' 'E:\wt_d4\CURSOR_TASK.md' -Force
& "$env:LOCALAPPDATA\cursor-agent\agent.cmd" -p --force --trust --model auto --output-format text --workspace E:/wt_d4 `
    "Read E:/wt_d4/CURSOR_TASK.md and do Task T12 exactly as written. Respect the Forbidden list and the privacy rule."
Write-Host "== T12 exit $LASTEXITCODE"
