# Load test loadtest_20261112T075322Z

Host: Intel(R) Core(TM) i5-14400F (10C/16T), RAM 31.8 GiB, GPU NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 621.01, commit a70e951, locust 2.47.0, http://localhost:8080, 120 s per step.

| users | endpoint | requests | RPS | avg ms | p50 ms | p95 ms | p99 ms | failures % |
|---|---|---|---|---|---|---|---|---|
| 1 | /api/frame | 103 | 0.87 | 64 | 59 | 100 | 130 | 0.00 |
| 1 | aggregated | 113 | 0.95 | 58 | 56 | 100 | 130 | 0.00 |
| 5 | /api/frame | 514 | 4.34 | 60 | 52 | 100 | 120 | 0.00 |
| 5 | aggregated | 569 | 4.81 | 55 | 50 | 100 | 120 | 0.00 |
| 10 | /api/frame | 1037 | 8.74 | 62 | 54 | 100 | 130 | 0.00 |
| 10 | aggregated | 1123 | 9.47 | 58 | 52 | 100 | 130 | 0.00 |
| 20 | /api/frame | 2004 | 16.88 | 79 | 64 | 130 | 340 | 0.05 |
| 20 | aggregated | 2221 | 18.71 | 73 | 61 | 130 | 260 | 0.05 |
| 50 | /api/frame | 4505 | 37.66 | 216 | 190 | 430 | 630 | 1.69 |
| 50 | aggregated | 4990 | 41.71 | 197 | 180 | 420 | 630 | 1.52 |
| 100 | /api/frame | 7925 | 66.27 | 394 | 370 | 560 | 840 | 86.28 |
| 100 | aggregated | 8772 | 73.35 | 362 | 360 | 550 | 810 | 77.95 |

Threshold (/api/frame: p95 > 1000 ms or failures > 1.0%): first reached at 50 users (failures 1.69% > 1.0%)

| users | failure status codes | peak GPU util % | peak GPU mem MiB | peak containers mem MiB | peak inference mem MiB | peak inference CPU % |
|---|---|---|---|---|---|---|
| 1 | none | 3.0 | 1744.0 | 2696 | 2380 | 11.92 |
| 5 | none | 17.0 | 1912.0 | 2750 | 2426 | 30.37 |
| 10 | none | 10.0 | 2065.0 | 2840 | 2492 | 41.64 |
| 20 | 503: 1 | 28.0 | 2134.0 | 3015 | 2647 | 96.61 |
| 50 | 503: 76 | 29.0 | 2138.0 | 3624 | 3172 | 181.05 |
| 100 | 503: 6838 | 28.0 | 1686.0 | 4922 | 4385 | 211.45 |
