# laptop_procs_protocol_v1.json: ABAB baseline vs S1+worker-processes on the RTX 4060 laptop (FINAL). Pure ASCII.
$ErrorActionPreference = "Continue"
$B = "D:\adas_rtx4060"; $I = "$B\int01"; $W = "$B\int01w"; $log = "$B\int01_abab.log"; $OUT = "$W\abab_outputs"
$py = "$B\win_gpu_venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
function L($m) { "[$(Get-Date -f T)] $m" | Out-File $log -Append -Encoding utf8 }
function State() {
    $g = (& nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,pstate --format=csv,noheader) -join " "
    $ac = (Get-CimInstance Win32_Battery | Select -First 1).BatteryStatus
    $cpu = (Get-CimInstance Win32_Processor | Select -First 1).CurrentClockSpeed
    "gpu[$g] battery_status=$ac cpu_mhz=$cpu"
}
$PC = "Ph$([char]0x00E2)n chia"; $R = "$W\repo"; $G = "$R\$PC\Khang\adas-geodepth"
$ENG = "$W\engines\det\yolov8s_v1.engine"; $MENG = "$W\engines\seg\best.engine"
$env:HANDOFF_ROOT = $R; $env:PYTHONPATH = "$G\src;$R\src"; $env:HANDOFF_MODELS = "$I\models"; $env:GEODEPTH_OUTPUTS = $OUT
$env:HF_HOME = "$W\hf"; $env:HF_HUB_OFFLINE = "1"
New-Item -ItemType Directory -Force $OUT | Out-Null
$rc = "$R\.rw-commit"; if (Test-Path $rc) { L "overlay commit $(Get-Content $rc -Raw)" }
Set-Location $G
foreach ($pair in 1..3) {
    foreach ($arm in "A", "B") {
        $tag = "lab_${arm}_r$pair"
        if (Get-ChildItem $OUT -Directory -Filter "*_$tag" -ErrorAction SilentlyContinue) { L "skip $tag"; continue }
        $extra = @(); if ($arm -eq "B") { $extra = @("--gmc-prefetch", "--worker-processes") }
        L "run $tag $($extra -join ' ') | before $(State)"
        & $py scripts\run_parallel.py --video "$I\LaneTeach_20261004_084053.mp4" --camera "$I\20261004_084053.json" --source-fps 30 `
            --profile v22_pkg10 --tag $tag --max-frames 1800 --det-engine $ENG --mask-engine $MENG @extra 2>&1 | Select-String -NotMatch "it/s|onnxruntime|ScatterND|WARNING" | Select -Last 3 | Out-File $log -Append -Encoding utf8
        L "end $tag exit $LASTEXITCODE | after $(State)"
        Start-Sleep 20
    }
}
$AR = "$B\abab_reports"; New-Item -ItemType Directory -Force $AR | Out-Null
Get-ChildItem $OUT -Directory | ForEach-Object {
    $rep = Join-Path $_.FullName "runtime\parallel\report.json"
    if (Test-Path $rep) { Copy-Item $rep (Join-Path $AR ($_.Name + "_report.json")) }
}
Copy-Item $log "$AR\int01_abab.log"
L "ABAB DONE"
