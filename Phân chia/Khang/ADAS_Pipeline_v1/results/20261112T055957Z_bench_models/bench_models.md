# Model benchmark 20261112T055957Z

GPU: NVIDIA GeForce RTX 5060 Ti · CPU: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.11.0+cu128 · ORT 1.31.1 · 50 warm-up + 300 timed per config, each config in its own process.

| config | provider used | size MB | p50 ms | p95 ms | FPS (p50) | peak RSS MB | peak VRAM MB (PID / device Δ / torch alloc) | accuracy (source key) |
|---|---|---:|---:|---:|---:|---:|---|---|
| d1_pt_fp32 | torch 2.11.0+cu128 cuda:0 fp32 | 21.5 | 9.63 | 22.51 | 103.9 | 1099.6 | – / 352.8 / 138.6 | mAP50_7c, 2000 val, pt_960 (precision of that eval not recorded): 0.6305 (`quant.json:models.pt_960.mAP50_7c`) |
| d1_pt_fp16 | torch 2.11.0+cu128 cuda:0 fp16 | 21.5 | 11.04 | 16.50 | 90.6 | 1247.8 | – / 240.6 / 70.7 | mAP50_7c, 2000 val, pt_960 (same eval as fp32 row; fp16 not re-evaluated): 0.6305 (`quant.json:models.pt_960.mAP50_7c`) |
| d1_ort_cuda_960_fp32 | CUDAExecutionProvider | 42.9 | 9.72 | 11.00 | 102.9 | 1054.8 | – / 764.0 / – | mAP50_7c, 10k BDD val: 0.6270 (`variants.json:variants.960x960_fp32.mAP50_7c`) |
| d1_ort_cpu_960x544_fp32 | CPUExecutionProvider | 42.7 | 79.72 | 90.58 | 12.5 | 279.4 | – / 4.8 / – | mAP50_7c, 10k BDD val: 0.6273 (`variants.json:variants.960x544_fp32.mAP50_7c`) |
| d1_ort_cpu_960x544_int8 | CPUExecutionProvider | 11.2 | 65.48 | 89.21 | 15.3 | 280.0 | – / 13.4 / – | mAP50_7c, 10k BDD val: 0.6008 (`variants.json:variants.960x544_int8.mAP50_7c`) |
| d1_ort_cpu_640_fp32 | CPUExecutionProvider | 42.7 | 65.76 | 83.10 | 15.2 | 253.1 | – / 0.1 / – | mAP50_7c, 2000 val: 0.5836 (`quant.json:models.onnx_fp32_640.mAP50_7c`) |
| d1_ort_cpu_640_int8 | CPUExecutionProvider | 11.1 | 49.49 | 60.72 | 20.2 | 236.5 | – / 0.0 / – | mAP50_7c, 2000 val: 0.5647 (`quant.json:models.onnx_int8_640.mAP50_7c`)<br>mAP50_7c, 10k BDD val: 0.5549 (`variants.json:variants.d1_640_int8.mAP50_7c`) |
| clrnet_ort_cuda_fp32 | CUDAExecutionProvider | 45.2 | 7.56 | 10.23 | 132.4 | 1021.8 | – / 367.5 / – | reference model of the lane variant gate (no own accuracy; variants are scored vs it): a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4 (`lane_variant.json:ref_sha256`) |
| clrnet_ort_cpu_fp32 | CPUExecutionProvider | 45.2 | 58.97 | 61.95 | 17.0 | 211.2 | – / 0.0 / – | same weights as CUDA row: a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4 (`lane_variant.json:ref_sha256`) |
| clrnet_ort_cpu_int8_bn | CPUExecutionProvider | 13.0 | 37.31 | 42.63 | 26.8 | 174.4 | – / 2.7 / – | ego_px_median_1920 vs fp32 ref (px): 0.3322 (`lane_variant.json:ego_px_median_1920`)<br>ego_px_p95_1920 vs fp32 ref (px): 2.6115 (`lane_variant.json:ego_px_p95_1920`)<br>marking_agreement vs fp32 ref: 0.9803 (`lane_variant.json:marking_agreement`)<br>gate_lane_pass: True (`lane_variant.json:gate_lane_pass`) |
| oxm_ort_cpu_fp32 | CPUExecutionProvider | 2.2 | 1.05 | 1.63 | 951.7 | 102.3 | – / -2.0 / – | holdout_mid (metric from oxm_meta.json): 126.1314 (`oxm_meta.json:holdout_mid.fp32`) |
| oxm_ort_cpu_int8 | CPUExecutionProvider | 1.4 | 1.12 | 1.71 | 889.4 | 101.8 | – / 28.1 / – | holdout_mid (metric from oxm_meta.json): 127.5015 (`oxm_meta.json:holdout_mid.int8`) |

## Before → after

| pair | metric | before | after | abs Δ | % Δ |
|---|---|---:|---:|---:|---:|
| d1_pt_fp32 → d1_pt_fp16 | p50_ms | 9.628 | 11.041 | 1.413 | 14.7 % |
| d1_pt_fp32 → d1_pt_fp16 | fps_p50 | 103.866 | 90.576 | -13.290 | -12.8 % |
| d1_pt_fp32 → d1_pt_fp16 | model_file_mb | 21.492 | 21.492 | 0.000 | 0.0 % |
| d1_pt_fp32 → d1_pt_fp16 | peak_rss_mb | 1099.605 | 1247.840 | 148.234 | 13.5 % |
| d1_pt_fp32 → d1_pt_fp16 | vram_device_delta_peak_mb | 352.848 | 240.598 | -112.250 | -31.8 % |
| d1_pt_fp32 → d1_ort_cuda_960_fp32 | p50_ms | 9.628 | 9.718 | 0.090 | 0.9 % |
| d1_pt_fp32 → d1_ort_cuda_960_fp32 | fps_p50 | 103.866 | 102.907 | -0.959 | -0.9 % |
| d1_pt_fp32 → d1_ort_cuda_960_fp32 | model_file_mb | 21.492 | 42.887 | 21.396 | 99.6 % |
| d1_pt_fp32 → d1_ort_cuda_960_fp32 | peak_rss_mb | 1099.605 | 1054.781 | -44.824 | -4.1 % |
| d1_pt_fp32 → d1_ort_cuda_960_fp32 | vram_device_delta_peak_mb | 352.848 | 764.035 | 411.188 | 116.5 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | p50_ms | 79.723 | 65.478 | -14.244 | -17.9 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | fps_p50 | 12.543 | 15.272 | 2.729 | 21.8 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | model_file_mb | 42.717 | 11.152 | -31.565 | -73.9 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | peak_rss_mb | 279.398 | 279.977 | 0.578 | 0.2 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | vram_device_delta_peak_mb | 4.750 | 13.438 | 8.688 | 182.9 % |
| d1_ort_cpu_960x544_fp32 → d1_ort_cpu_960x544_int8 | accuracy mAP50_7c, 10k BDD val | 0.627 | 0.601 | -0.026 | -4.2 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | p50_ms | 65.757 | 49.491 | -16.267 | -24.7 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | fps_p50 | 15.207 | 20.206 | 4.998 | 32.9 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | model_file_mb | 42.687 | 11.108 | -31.579 | -74.0 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | peak_rss_mb | 253.066 | 236.504 | -16.562 | -6.5 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | vram_device_delta_peak_mb | 0.062 | 0.000 | -0.062 | -100.0 % |
| d1_ort_cpu_640_fp32 → d1_ort_cpu_640_int8 | accuracy mAP50_7c, 2000 val | 0.584 | 0.565 | -0.019 | -3.2 % |
| clrnet_ort_cpu_fp32 → clrnet_ort_cpu_int8_bn | p50_ms | 58.972 | 37.313 | -21.659 | -36.7 % |
| clrnet_ort_cpu_fp32 → clrnet_ort_cpu_int8_bn | fps_p50 | 16.957 | 26.801 | 9.843 | 58.0 % |
| clrnet_ort_cpu_fp32 → clrnet_ort_cpu_int8_bn | model_file_mb | 45.196 | 12.967 | -32.230 | -71.3 % |
| clrnet_ort_cpu_fp32 → clrnet_ort_cpu_int8_bn | peak_rss_mb | 211.156 | 174.422 | -36.734 | -17.4 % |
| clrnet_ort_cpu_fp32 → clrnet_ort_cpu_int8_bn | vram_device_delta_peak_mb | 0.000 | 2.719 | 2.719 | – % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | p50_ms | 1.051 | 1.124 | 0.074 | 7.0 % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | fps_p50 | 951.746 | 889.403 | -62.344 | -6.6 % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | model_file_mb | 2.181 | 1.372 | -0.809 | -37.1 % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | peak_rss_mb | 102.293 | 101.758 | -0.535 | -0.5 % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | vram_device_delta_peak_mb | -1.969 | 28.125 | 30.094 | 1528.6 % |
| oxm_ort_cpu_fp32 → oxm_ort_cpu_int8 | accuracy holdout_mid (metric from oxm_meta.json) | 126.131 | 127.502 | 1.370 | 1.1 % |

Accuracy is joined from existing JSON (not recomputed); the evaluation sets differ between rows (see label): only compare accuracy within the same set. VRAM per-PID may be null on Windows/WDDM (driver reports N/A); device Δ is the whole-GPU used memory minus the pre-load baseline (GPU otherwise idle).
