| run | pipeline | detect_track | lane | fusion | e2e | decode | e2e_decode |
|---|---|---:|---:|---:|---:|---:|---:|
| hist:plain | sequential | 9.8 | 8.0 | 0.4 | 18.5 | – | – |
| hist:plain | parallel | 16.4 | 11.9 | 0.4 | 16.9 | – | – |
| hist:decode_fusion | sequential | 22.3 | 120.2 | 1.1 | 148.1 | 13.4 | 162.6 |
| hist:decode_fusion | parallel | 26.7 | 113.7 | 1.3 | 116.2 | 15.2 | 131.9 |
| now:plain | sequential | 15.6 | 125.6 | 0.4 | 146.0 | 0.0 | 146.0 |
| now:plain | parallel | 22.6 | 146.2 | 0.7 | 148.0 | 0.0 | 148.0 |
| now:decode | sequential | 14.6 | 110.5 | 0.4 | 130.5 | 8.8 | 140.8 |
| now:decode | parallel | 28.2 | 174.1 | 0.7 | 176.9 | 13.0 | 190.2 |
| now:decode_fusion | sequential | 15.5 | 102.3 | 0.7 | 123.7 | 8.9 | 135.6 |
| now:decode_fusion | parallel | 26.2 | 119.9 | 1.1 | 124.1 | 12.7 | 137.0 |

e2e p50 differs by 129.6 ms (x8.0); the largest part is `lane` (8.0 -> 120.2 ms, 87 % of the gap). `decode` (13.4 ms p50 with --with-decode) is a SEPARATE field and is not part of `e2e`, so decoding cannot explain it. The two runs also differ in runtime meta (see meta_diff).

In this environment the lane sessions run on ['CPUExecutionProvider'] although CUDAExecutionProvider was requested (ORT 1.31.1): CPU fallback. That reproduces the slow-lane signature (hist lane 8.0 -> 120.2 ms).

Flags alone do not explain it: with the SAME environment, decode vs plain e2e p50 differ by -15.6 ms and --fusion adds -6.7 ms (fusion stage 0.27 ms).
