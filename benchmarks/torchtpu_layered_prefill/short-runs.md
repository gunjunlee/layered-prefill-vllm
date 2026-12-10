# Earlier GPT-OSS-20B ShareGPT TP4 runs

Each row is one run on a v6e-4 with a fixed request count and Poisson seed 0. TTFT and ITL are in milliseconds. The joint SLO requires TTFT at most 5 seconds and every ITL at most 150 ms.

## 400 requests

| model | dataset | req/s | parallelism | method | slo attainment | mean TTFT | p99 TTFT | mean ITL | p99 ITL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-OSS-20B | ShareGPT | 3.9 | TP4 | chunked 512 | 100.00% | 256.12 | 1,124.88 | 19.90 | 28.97 |
| GPT-OSS-20B | ShareGPT | 3.9 | TP4 | chunked 8192 | 13.25% | 106.63 | 360.22 | 19.60 | 160.10 |
| GPT-OSS-20B | ShareGPT | 3.9 | TP4 | layered 8192 | 100.00% | 431.80 | 1,098.06 | 20.06 | 31.46 |
| GPT-OSS-20B | ShareGPT | 4.1 | TP4 | layered 8192 | 100.00% | 383.98 | 1,078.88 | 17.42 | 29.78 |
| GPT-OSS-20B | ShareGPT | 4.5 | TP4 | layered 8192 | 100.00% | 489.79 | 1,351.20 | 22.05 | 32.79 |
| GPT-OSS-20B | ShareGPT | 5.0 | TP4 | layered 8192 | 100.00% | 455.41 | 1,338.25 | 19.97 | 30.91 |
| GPT-OSS-20B | ShareGPT | 5.5 | TP4 | layered 8192 | 100.00% | 487.15 | 1,371.52 | 20.91 | 33.25 |
| GPT-OSS-20B | ShareGPT | 6.0 | TP4 | layered 8192 | 100.00% | 494.65 | 1,255.02 | 20.89 | 30.99 |
| GPT-OSS-20B | ShareGPT | 7.0 | TP4 | layered 8192 | 100.00% | 701.38 | 1,781.33 | 25.24 | 34.12 |
| GPT-OSS-20B | ShareGPT | 8.0 | TP4 | layered 8192 | 100.00% | 779.35 | 2,090.55 | 24.11 | 32.24 |
| GPT-OSS-20B | ShareGPT | 9.0 | TP4 | layered 8192 | 100.00% | 988.28 | 2,636.64 | 25.72 | 33.16 |

## 1,000 requests

| model | dataset | req/s | parallelism | method | slo attainment | mean TTFT | p99 TTFT | mean ITL | p99 ITL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-OSS-20B | ShareGPT | 9.0 | TP4 | layered 8192 | 99.2% | 2,327.58 | 4,938.92 | 31.58 | 40.77 |
| GPT-OSS-20B | ShareGPT | 9.5 | TP4 | layered 8192 | 75.1% | 3,577.50 | 8,251.57 | 32.39 | 41.08 |
| GPT-OSS-20B | ShareGPT | 10.0 | TP4 | layered 8192 | 86.8% | 3,329.67 | 7,548.22 | 30.93 | 39.97 |
| GPT-OSS-20B | ShareGPT | 12.0 | TP4 | layered 8192 | 24.5% | 11,415.21 | 25,023.58 | 32.31 | 40.74 |

## 2,000 requests

| model | dataset | req/s | parallelism | method | slo attainment | mean TTFT | p99 TTFT | mean ITL | p99 ITL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-OSS-20B | ShareGPT | 8.0 | TP4 | layered 8192 | 100.00% | 1,293.59 | 3,254.68 | 30.46 | 39.10 |
| GPT-OSS-20B | ShareGPT | 8.5 | TP4 | layered 8192 | 100.00% | 2,148.09 | 4,408.68 | 32.10 | 39.61 |
