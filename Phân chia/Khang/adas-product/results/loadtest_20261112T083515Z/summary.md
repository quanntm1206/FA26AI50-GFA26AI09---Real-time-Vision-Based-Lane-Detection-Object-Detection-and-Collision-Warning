# Load test loadtest_20261112T083515Z (after fix (MAX_SESSIONS default 16))

Host: Intel(R) Core(TM) i5-14400F (10C/16T), RAM 31.8 GiB, GPU NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 621.01, commit 1e2b159, locust 2.47.0, http://localhost:8080, 120 s per step.

| users | endpoint | requests | RPS | avg ms | p50 ms | p95 ms | p99 ms | failures % |
|---|---|---|---|---|---|---|---|---|
| 1 | /api/frame | 104 | 0.88 | 72 | 60 | 110 | 140 | 0.00 |
| 1 | aggregated | 115 | 0.97 | 66 | 58 | 110 | 140 | 0.00 |
| 5 | /api/frame | 489 | 4.12 | 60 | 54 | 100 | 140 | 0.00 |
| 5 | aggregated | 547 | 4.61 | 55 | 52 | 98 | 140 | 0.00 |
| 10 | /api/frame | 1023 | 8.62 | 63 | 55 | 100 | 170 | 0.00 |
| 10 | aggregated | 1130 | 9.52 | 58 | 54 | 100 | 160 | 0.00 |
| 20 | /api/frame | 2030 | 17.11 | 70 | 60 | 110 | 180 | 0.00 |
| 20 | aggregated | 2251 | 18.97 | 65 | 58 | 110 | 160 | 0.00 |
| 50 | /api/frame | 4579 | 38.28 | 200 | 150 | 480 | 1300 | 0.00 |
| 50 | aggregated | 5058 | 42.28 | 183 | 140 | 410 | 1300 | 0.00 |
| 100 | /api/frame | 4919 | 41.12 | 1309 | 1300 | 1500 | 3100 | 0.00 |
| 100 | aggregated | 5402 | 45.15 | 1207 | 1300 | 1500 | 2900 | 0.00 |

Threshold (/api/frame: p95 > 1000 ms or failures > 1.0%): first reached at 100 users (p95 1500 ms > 1000 ms)

| users | failure status codes | peak GPU util % | peak GPU mem MiB | peak containers mem MiB | peak inference mem MiB | peak inference CPU % |
|---|---|---|---|---|---|---|
| 1 | none | 7.0 | 1636.0 | 2458 | 2147 | 7.94 |
| 5 | none | 13.0 | 1810.0 | 2528 | 2204 | 27.22 |
| 10 | none | 13.0 | 2121.0 | 2634 | 2297 | 44.58 |
| 20 | none | 29.0 | 2132.0 | 2798 | 2415 | 86.04 |
| 50 | none | 32.0 | 2170.0 | 3429 | 2989 | 176.57 |
| 100 | none | 31.0 | 1767.0 | 4021 | 3443 | 194.65 |
