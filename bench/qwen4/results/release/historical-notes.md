# Resource and reference evidence

## Q8 reference

Historical Windows `llama-bench`, build `1579b0254` (b12977), UD-Q8_K_XL plus Q8_0 Engram, CUDA 99 layers and Flash Attention. The Engram, MTP block, and routed experts of layers 8–39 were on the CPU. `pp4096` measured **333.38 ± 32.07 tok/s** and `tg128` **31.92 ± 0.24 tok/s**. This is the microbench at depth zero. The reference weight file was removed after quality evaluation.

## Mixed run I/O

The server sampled host `sda` and Linux vmstat every two seconds. B3 selective measured **0.26 MiB reads / 15.97 MiB writes** and zero swap in/out during the request window. B4 full measured **21.51 / 18.25 MiB** and about **2.67 / 0.71 MiB** swap in/out during requests. Across the whole window B4 swapped out roughly **17.8 MiB**, chiefly at startup. Both logged zero timed expert-file fetches. The server's IQ4_NL Engram remained locked in RAM.

Windows captured disk and page counters every two seconds. Values below are system-wide. Page-outs can include modified mapped-file pages.

| Capture | Full-run SSD read/write GiB | Post-ready SSD read/write GiB | Post-ready page-outs MiB |
| --- | --- | --- | --- |
| E9d Q4 BF16 direct | 26.98 / 0.19 | 0.90 / 0.08 | 0 |
| E9e Q6 BF16 direct IQ4 | 31.31 / 0.35 | 1.54 / 0.16 | 0 |
| E9f Q4 BF16 resident | 40.18 / 0.15 | 0.15 / 0.06 | 0 |
| E9g Q6 BF16 resident, aborted | 70.83 / 0.32 | Unavailable | Unavailable |

E9g reached 99.7 GiB Windows commit and 1.85 GiB available memory before the watchdog stopped the test. E9a also hit the watchdog during startup. E9b zero-copy failed before loading a compatible dense matrix. E9c hit the host limit while allocating the arena. E9d/E9e/E9f succeeded. The Q5 candidate required another large download and was deferred.
