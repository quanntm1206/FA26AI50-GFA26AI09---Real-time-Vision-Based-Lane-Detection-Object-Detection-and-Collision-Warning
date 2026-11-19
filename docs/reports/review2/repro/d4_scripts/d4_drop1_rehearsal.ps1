# Drop 1 rehearsal on Quan's PC with the real run_jobs.ps1: build -> preflight -> smoke (mini BDD, setup step skipped:
# F: is FAT32 and D: has no room for the 4.7 GB zip + extraction).
$Work = 'D:\d4_work'
$In = Join-Path $Work 'in'
New-Item -ItemType Directory -Force $In | Out-Null
if (-not (Test-Path "$In\d1_rfs_best.pt")) { Copy-Item 'D:\FA26AI71_d4\d1_rfs_best.pt' "$In\d1_rfs_best.pt" }
# rehearsal manifest: parent weights only (the BDD zip is not copied here)
'{"schema":"d4-inputs-v1","files":{"d1_rfs_best.pt":{"sha256":"f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"}}}' |
    Set-Content -Encoding utf8NoBOM "$In\inputs.sha256.json"
$R = 'E:\wt_d4\Phân chia\Integration_Triet_Khang\docker\d4-train\run_jobs.ps1'
foreach ($s in 'preflight', 'smoke') {
    Write-Host "===== STEP $s ====="
    & $R -Machine m1_quan -Work $Work -Step $s
    Write-Host "===== STEP $s exit $LASTEXITCODE ====="
    # preflight is expected to FAIL only on disk here (D: ~24 GB < 40 GB); smoke still runs
    if ($LASTEXITCODE -ne 0 -and $s -ne 'preflight') { break }
}

