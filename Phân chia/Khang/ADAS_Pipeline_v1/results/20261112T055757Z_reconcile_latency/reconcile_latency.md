| run | pipeline | detect_track | lane | fusion | e2e | decode | e2e_decode |
|---|---|---:|---:|---:|---:|---:|---:|
| hist:plain | sequential | 9.8 | 8.0 | 0.4 | 18.5 | – | – |
| hist:plain | parallel | 16.4 | 11.9 | 0.4 | 16.9 | – | – |
| hist:decode_fusion | sequential | 22.3 | 120.2 | 1.1 | 148.1 | 13.4 | 162.6 |
| hist:decode_fusion | parallel | 26.7 | 113.7 | 1.3 | 116.2 | 15.2 | 131.9 |
| now:plain | sequential | 12.2 | 9.6 | 0.3 | 22.4 | 0.0 | 22.4 |
| now:plain | parallel | 19.4 | 12.2 | 0.3 | 19.8 | 0.0 | 19.8 |
| now:decode | sequential | 12.4 | 9.7 | 0.3 | 23.0 | 7.8 | 30.9 |
| now:decode | parallel | 18.9 | 12.3 | 0.3 | 19.2 | 7.7 | 27.1 |
| now:decode_fusion | sequential | 12.1 | 10.4 | 0.5 | 23.3 | 7.9 | 31.4 |
| now:decode_fusion | parallel | 18.4 | 11.7 | 0.5 | 18.9 | 7.7 | 26.7 |

e2e p50 differs by 129.6 ms (x8.0); the largest part is `lane` (8.0 -> 120.2 ms, 87 % of the gap). `decode` (13.4 ms p50 with --with-decode) is a SEPARATE field and is not part of `e2e`, so decoding cannot explain it. The two runs also differ in runtime meta (see meta_diff).

Lane sessions run on CUDA (clrnet, marking) in this environment (ORT 1.31.1).

Flags alone do not explain it: with the SAME environment, decode vs plain e2e p50 differ by 0.6 ms and --fusion adds 0.3 ms (fusion stage 0.21 ms).
