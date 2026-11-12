# Load test loadtest_20261112T080750Z (inference MAX_SESSIONS=128 (default 16))

Host: Intel(R) Core(TM) i5-14400F (10C/16T), RAM 31.8 GiB, GPU NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 621.01, commit a70e951, locust 2.47.0, http://localhost:8080, 120 s per step.

| users | endpoint | requests | RPS | avg ms | p50 ms | p95 ms | p99 ms | failures % |
|---|---|---|---|---|---|---|---|---|
| 1 | /api/frame | 96 | 0.81 | 61 | 57 | 110 | 120 | 0.00 |
| 1 | aggregated | 111 | 0.93 | 54 | 52 | 100 | 120 | 0.00 |
| 5 | /api/frame | 496 | 4.20 | 59 | 51 | 100 | 120 | 0.00 |
| 5 | aggregated | 553 | 4.68 | 54 | 48 | 99 | 110 | 0.00 |
| 10 | /api/frame | 1010 | 8.51 | 62 | 55 | 100 | 140 | 0.00 |
| 10 | aggregated | 1113 | 9.38 | 57 | 52 | 100 | 130 | 0.00 |
| 20 | /api/frame | 1984 | 16.72 | 73 | 62 | 120 | 270 | 0.00 |
| 20 | aggregated | 2215 | 18.66 | 66 | 58 | 120 | 210 | 0.00 |
| 50 | /api/frame | 4610 | 38.52 | 203 | 160 | 470 | 1300 | 0.00 |
| 50 | aggregated | 5044 | 42.15 | 187 | 150 | 440 | 1300 | 0.00 |
| 100 | /api/frame | 4635 | 38.73 | 1461 | 1400 | 1800 | 3700 | 0.00 |
| 100 | aggregated | 5055 | 42.24 | 1358 | 1400 | 1700 | 3500 | 0.00 |

Threshold (/api/frame: p95 > 1000 ms or failures > 1.0%): first reached at 100 users (p95 1800 ms > 1000 ms)

| users | failure status codes | peak GPU util % | peak GPU mem MiB | peak containers mem MiB | peak inference mem MiB | peak inference CPU % |
|---|---|---|---|---|---|---|
| 1 | none | 9.0 | 5689.0 | 3397 | 2927 | 7.8 |
| 5 | none | 14.0 | 5856.0 | 3458 | 2969 | 29.82 |
| 10 | none | 16.0 | 5885.0 | 3514 | 3022 | 51.18 |
| 20 | none | 25.0 | 2942.0 | 3515 | 3028 | 123.87 |
| 50 | none | 31.0 | 4503.0 | 3683 | 3182 | 175.27 |
| 100 | none | 30.0 | 5908.0 | 4100 | 3484 | 186.5 |
