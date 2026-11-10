# B0 spike on the A73 with the official TFLite benchmark_model (LiteRT nightly android_aarch64_benchmark_model).
# For each spike *_float16.tflite: GPU delegate (precision loss allowed, sustained) and CPU XNNPACK 4 threads.
# Logs the delegate line "Replacing N out of M node(s)" (100 % GPU = N == M) and the timing summary.
#   pwsh -File scripts/lane/b0_spike_phone.ps1 [-Models a.tflite,b.tflite] [-Out D:/FA26AI71_lane_phone/b0_spike/phone]
# Run only when the phone is idle and cooled (not during a timing queue). Files are removed from the phone afterwards.
param(
    [string[]]$Models = @("D:\FA26AI71_lane_phone\b0_spike\ufldv2s800_spike_tf\ufldv2s800_spike_float16.tflite",
                          "D:\FA26AI71_lane_phone\b0_spike\ufldv2s800_spike_h512_tf\ufldv2s800_spike_h512_float16.tflite"),
    [string]$Bin = "D:\FA26AI71_lane_phone\tools\tflite_benchmark\android_aarch64_benchmark_model",
    [string]$Out = "D:\FA26AI71_lane_phone\b0_spike\phone",
    [int]$Runs = 50
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $Out | Out-Null
$dev = "/data/local/tmp/b0_spike"
adb shell "mkdir -p $dev" | Out-Null
adb push $Bin "$dev/benchmark_model" | Out-Null
adb shell "chmod 755 $dev/benchmark_model" | Out-Null
$summary = @()
foreach ($m in $Models) {
    $name = [IO.Path]::GetFileNameWithoutExtension($m)
    adb push $m "$dev/$name.tflite" | Out-Null
    foreach ($cfg in @(
            @{ tag = "gpu"; args = "--use_gpu=true --gpu_precision_loss_allowed=true --gpu_inference_for_sustained_speed=true" },
            @{ tag = "xnnpack4"; args = "--use_xnnpack=true --num_threads=4" })) {
        $log = Join-Path $Out "${name}_$($cfg.tag).log"
        adb shell "$dev/benchmark_model --graph=$dev/$name.tflite $($cfg.args) --warmup_runs=5 --num_runs=$Runs --enable_op_profiling=true" 2>&1 | Set-Content $log
        $txt = Get-Content $log -Raw
        $deleg = ([regex]::Match($txt, "Replacing (\d+) out of (\d+) node\(s\)")).Groups
        $avg = ([regex]::Match($txt, "Inference \(avg\): ([0-9.e+]+)")).Groups[1].Value
        $row = [ordered]@{ model = $name; backend = $cfg.tag; nodes_delegated = $deleg[1].Value; nodes_total = $deleg[2].Value;
            avg_us = $avg; log = $log }
        $summary += [pscustomobject]$row
        Write-Output ("{0} {1}: delegated {2}/{3} avg {4} us" -f $name, $cfg.tag, $row.nodes_delegated, $row.nodes_total, $avg)
    }
    adb shell "rm -f $dev/$name.tflite" | Out-Null
}
adb shell "rm -rf $dev" | Out-Null
$summary | ConvertTo-Json | Set-Content (Join-Path $Out "b0_spike_phone.json")
