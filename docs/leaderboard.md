# Qwen4 campaign leaderboard

[Model catalog](models/README.md) Â· [Reproduction and methodology](qwen4-reproduction.md) Â· [Mixed precision](mixed-precision.md) Â· [Machine-readable data](results/qwen4-campaign.json). A dash means unavailable.

## Distribution fidelity

KLD describes probability-distribution fidelity to the **quantized UD-Q8_K_XL + Q8_0 Engram reference**, with lower values closer. Top-1 agreement counts identical most-probable tokens. Neither metric ranks intelligence or agent performance. The reference perplexity is 5.932855. Basalt scored the same reference on its own decode path. The Q8_0 and Basalt figures below use raw precision (earlier rounded summaries gave 0.02850 and 0.06620).

| KLD rank | Top-1 rank | Weights | Mean KLD â†“ | Top-1 â†‘ | PPL |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | [Desktop custom Q6_K + BF16 + Q8_0 Engram](models/desktop-mixq6.md) | 0.02361 | 94.33% | 5.9382 |
| 2 | 2 | [Qwen4 Q8_0 quality control](models/q80.md) | 0.02853 | 93.44% | 5.9236 |
| 3 | 4 | [Desktop custom Q6 + BF16 + IQ4_NL Engram](models/desktop-mixq6-iq4.md) | 0.02965 | 93.34% | 5.9579 |
| 4 | 3 | [Desktop Qwen4 UD-Q6_K_XL](models/desktop-q6kxl.md) | 0.03080 | 93.43% | 5.9358 |
| 5 | 7 | [Desktop Q4_K_XL + BF16 dense](models/desktop-q4-bf16.md) | 0.04082 | 92.18% | 5.9703 |
| 6 | 5 | [Desktop Q4_K_XL + Q8_0 Engram](models/desktop-q4-q8.md) | 0.04099 | 92.47% | 5.9337 |
| 7 | 6 | [Desktop Qwen4 UD-Q4_K_XL](models/desktop-q4kxl.md) | 0.04224 | 92.25% | 5.9299 |
| 8 | 8 | [Server IQ4_XS + full BF16 dense](models/server-full-bf16.md) | 0.04891 | 91.78% | 5.9792 |
| 9 | 9 | [Server IQ4_XS + selective BF16](models/server-selective-bf16.md) | 0.05297 | 91.45% | 5.9843 |
| 10 | 10 | [Server Qwen4 256K INT8 KV](models/server-256k.md) | 0.05505 | 91.01% | 5.9641 |
| 11 | 11 | [Desktop Basalt NVFP4 + MTP](models/basalt-mtp.md) | 0.06616 | 90.06% | 6.0103 |


## Inference by GPU and engine

Figures are from fresh populated prompts unless the workload states otherwise. Each cell reports decode / prefill tok/s / TTFT seconds. Approximate bands use actual depths. Run IDs link to the raw capture; each row keeps its own MTP, KV, Engram and workload. The agent column shows medians only for replays that made valid tool calls on every requested turn.

### RTX 2080 Ti 22 GB Â· Strata 0.1.74 Linux CUDA 12.9 (v0.2.26)

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [V2-C-0174-kvfp8](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L13) | 262,144 Â· fp8 Â· 2 Â· IQ4_NL locked RAM | 123.5 / 1,336 / 3.19 | 122.7 / 1,406 / 20.89 | 97.3 / 1,368 / 77.39 | 211,912: 96.3 / 1,296 / 163.50 | â€” | 161.9 (6/6) |
| [B0-prod-control](../bench/qwen4/results/release/strata-server-mixed.jsonl#L1) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 127.8 / 1,503 / 2.83 | 121.9 / 1,632 / 17.99 | 105.0 / 1,588 / 66.65 | â€” | 96 | â€” |
| [V3-B2-0174-prod-rep](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L19) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 125.1 / 1,490 / 2.86 | 118.1 / 1,621 / 18.12 | 101.3 / 1,581 / 66.96 | 211,913: 94.7 / 1,489 / 142.31 | â€” | 140.1 (6/6) |
| [V1-B-0174-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L7) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 127.4 / 1,494 / 2.85 | 112.5 / 1,626 / 18.06 | 100.8 / 1,581 / 66.93 | 211,910: 106.8 / 1,491 / 142.13 | â€” | 136.7 (6/6) |
| [B3-iq4xs-selective-bf16](../bench/qwen4/results/release/strata-server-mixed.jsonl#L5) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 115.5 / 1,807 / 2.36 | 107.9 / 2,005 / 14.64 | 101.7 / 1,925 / 54.98 | â€” | 102 | â€” |
| [B4-iq4xs-all-bf16](../bench/qwen4/results/release/strata-server-mixed.jsonl#L9) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 95.4 / 1,827 / 2.33 | 103.5 / 1,988 / 14.77 | 87.6 / 1,917 / 55.21 | â€” | 111 | â€” |


### RTX 2080 Ti 22 GB Â· Strata historical PR #7774

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../bench/qwen4/results/strata.jsonl#L25) | 270,336 Â· int8 Â· 1 Â· IQ4_NL locked RAM | 117.2 / 1,365 / 3.13 | 116.9 / 1,636 / 18.05 | 104.9 / 1,607 / 66.11 | 213,097: 104.1 / 1,507 / 141.38 | â€” | 153.6 (10/10) |
| [S8b-depth1](../bench/qwen4/results/strata.jsonl#L42) | 262,144 Â· int8 Â· 1 Â· IQ4_NL locked RAM | 120.8 / 1,371 / 3.10 | 114.7 / 1,625 / 18.06 | â€” | â€” | â€” | 130.8 (6/6) |
| [S8-mtp2](../bench/qwen4/results/strata.jsonl#L33) | 270,336 Â· int8 Â· 1 Â· IQ4_NL locked RAM | 120.8 / 1,372 / 3.10 | 114.2 / 1,629 / 18.03 | â€” | â€” | â€” | 130.6 (6/6) |
| [S10-fixed-spec3](../bench/qwen4/results/strata.jsonl#L60) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 117.1 / 1,366 / 3.11 | 106.6 / 1,626 / 18.06 | â€” | â€” | â€” | 141.1 (6/6) |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../bench/qwen4/results/strata.jsonl#L19) | 270,336 Â· int8 Â· 1 Â· IQ4_NL locked RAM | 65.3 / 359 / 11.92 | 106.4 / 1,084 / 27.26 | 101.7 / 1,610 / 66.01 | 213,097: 103.4 / 1,510 / 141.10 | â€” | 154.0 (10/10) |
| [V0-A-ac85058-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L1) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 113.9 / 1,391 / 3.06 | 103.9 / 1,636 / 17.95 | 90.0 / 1,616 / 65.50 | 211,911: 89.2 / 1,524 / 139.09 | â€” | 123.6 (6/6) |
| [S10-adaptive-spec5-minp04-lc2](../bench/qwen4/results/strata.jsonl#L57) | 262,144 Â· int8 Â· adaptive Â· IQ4_NL locked RAM | 114.8 / 1,372 / 3.10 | 103.6 / 1,628 / 18.04 | â€” | â€” | â€” | 145.0 (6/6) |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L4) | 262,144 Â· â€” Â· 1 Â· IQ4_NL locked RAM | 106.5 / 1,383 / 3.10 | 103.3 / 1,640 / 18.01 | â€” | 59,151: 102.4 / 1,645 / 35.96 | â€” | â€” |
| [S8b-depth2](../bench/qwen4/results/strata.jsonl#L45) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 112.9 / 1,366 / 3.11 | 100.8 / 1,628 / 18.03 | â€” | â€” | â€” | 148.5 (6/6) |
| [S8-mtp4](../bench/qwen4/results/strata.jsonl#L36) | 270,336 Â· int8 Â· 3 Â· IQ4_NL locked RAM | 94.8 / 1,366 / 3.11 | 91.4 / 1,628 / 18.03 | â€” | â€” | â€” | 144.9 (6/6) |
| [S9-q4kxl-ple4nl-kvres-256k](../bench/qwen4/results/strata.jsonl#L51) | 270,336 Â· int8 Â· 1 Â· IQ4_NL locked RAM | 89.6 / 1,270 / 3.36 | 90.9 / 1,476 / 19.90 | 87.7 / 1,487 / 71.18 | 211,918: 82.0 / 1,416 / 149.62 | â€” | Excluded (9/10) |
| [S8b-depth0](../bench/qwen4/results/strata.jsonl#L39) | 262,144 Â· int8 Â· 0 Â· IQ4_NL locked RAM | 89.6 / 1,377 / 3.09 | 87.8 / 1,636 / 17.95 | â€” | â€” | â€” | 88.7 (6/6) |
| [S8b-depth4](../bench/qwen4/results/strata.jsonl#L48) | 262,144 Â· int8 Â· 4 Â· IQ4_NL locked RAM | 79.5 / 1,362 / 3.12 | 76.4 / 1,626 / 18.06 | â€” | â€” | â€” | 134.1 (6/6) |
| [S0-iq4xs-ple4nl-ram-mtp2](../bench/qwen4/results/strata.jsonl#L1) | 262,144 Â· â€” Â· 1 Â· IQ4_NL RAM | 97.0 / 812 / 5.27 | 73.7 / 1,368 / 21.59 | â€” | â€” | â€” | â€” |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../bench/qwen4/results/strata.jsonl#L8) | 270,336 Â· int8 Â· 1 Â· IQ4_NL locked RAM | â€” | â€” | 93.9 / 1,636 / 64.95 | 213,098: 99.0 / 1,548 / 137.71 | â€” | 135.6 (8/8) |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L12) | 262,144 Â· â€” Â· 1 Â· Q5_1 locked RAM | 106.2 / 1,382 / 3.10 | â€” | 99.6 / 1,632 / 65.10 | 213,096: 97.6 / 1,541 / 138.27 | â€” | Excluded (3/8) |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L17) | 1,048,576 Â· int8 Â· 1 Â· IQ4_NL locked RAM | â€” | â€” | â€” | 479,610: 80.3 / 1,326 / 361.84<br>983,021: 76.5 / 1,104 / 890.36 | â€” | â€” |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L31) | 1,048,576 Â· q4_0 Â· 1 Â· IQ4_NL locked RAM | â€” | â€” | â€” | 479,610: 95.3 / 1,055 / 454.69<br>983,021: 79.4 / 941 / 1,045.00 | â€” | â€” |


### RTX 2080 Ti 22 GB Â· llama.cpp b12519

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-swift](../bench/qwen4/results/baselines.jsonl#L1) | 262,144 Â· q4_0 Â· 3 Â· None | 36.7 / 516 / 8.30 | 27.8 / 453 / 65.48 | 21.6 / 305 / 349.16 | â€” | â€” | 54.9 (8/8) |


### RTX 2080 Ti 22 GB Â· llama.cpp b12843

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-inkling-obliterated](../bench/qwen4/results/baselines.jsonl#L6) | 262,144 Â· q4_0 Â· 0 Â· None | 52.5 / 1,112 / 3.79 | 47.0 / 914 / 33.83 | â€” | 117,773: 34.1 / 533 / 221.06 | â€” | 61.4 (8/8) |
| [gsq-256k-ub1024](../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L1) | 262,144 Â· q8_0 Â· 0 Â· None Â· Inkling cold/cached depth sweep | â€” | â€” | â€” | 44,946: 43.0 / 834 / 53.90<br>119,854: 31.1 / 537 / 223.10<br>179,762: 24.8 / 415 / 433.30<br>224,781: 21.4 / 355 / 634.00 | â€” | â€” |


### RTX 2080 Ti 22 GB Â· llama.cpp b12977

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [llamabench-server](../docs/results/qwen4-strata-20261204.json) | â€” Â· f16 Â· 0 Â· IQ4_NL RAM/CPU Â· llama-bench tg128 | â€” | â€” | â€” | 0: 75.9 / â€” / â€”<br>32,768: 71.9 / â€” / â€” | â€” | â€” |


### RTX 2080 Ti 22 GB Â· llama.cpp fork (binary reports e4a7ea6)

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [inkling-balanced-qualification](../docs/inkling-turing-20261122.md) | 204,800 Â· q8_0 Â· 0 Â· None Â· Inkling private offline coding + retrieval | â€” | â€” | â€” | 127,671: 35.8 / 767 / â€”<br>185,099: 30.5 / 652 / â€” | â€” | â€” |
| [inkling-maximum-qualification](../docs/inkling-turing-20261122.md) | 262,144 Â· q8_0 Â· 0 Â· None Â· Inkling private offline coding + retrieval | â€” | â€” | â€” | 126,908: 36.3 / 584 / â€”<br>242,134: 26.8 / 437 / â€” | â€” | â€” |


### RTX 5070 Ti 16 GB Â· Basalt native Windows

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E7b-basalt-nvfp4-mtp](../bench/qwen4/results/release/basalt-desktop.jsonl#L6) | 262,144 Â· int8 Â· MTP (engine default depth) Â· Q8_0 read-only SSD | 260.2 / 6,687 / 0.64 | 274.1 / 8,782 / 3.34 | 229.7 / 9,443 / 11.21 | â€” | 27 | Excluded (1/10) |
| [E7a-basalt-nvfp4-df2](../bench/qwen4/results/release/basalt-desktop.jsonl#L1) | 262,144 Â· int8 Â· DFlash2 (default) Â· Q8_0 read-only SSD | 228.7 / 6,091 / 0.70 | 220.3 / 8,525 / 3.44 | 208.9 / 9,695 / 10.92 | â€” | 59 | Excluded (1/10) |


### RTX 5070 Ti 16 GB Â· Strata 0.1.74 native Windows CUDA 13 (v0.2.26)

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E1b-0174-prod](../bench/qwen4/results/release/strata-desktop.jsonl#L6) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 197.1 / 4,213 / 1.01 | 202.2 / 5,169 / 5.68 | 174.1 / 5,041 / 20.99 | â€” | 54 | Excluded (6/10) |
| [E3a-0174-q4kxl-e8direct](../bench/qwen4/results/release/strata-desktop.jsonl#L11) | 262,144 Â· int8 Â· 2 Â· Q8_0 read-only SSD | 185.2 / 3,792 / 1.12 | 189.7 / 5,101 / 5.76 | 165.7 / 5,005 / 21.14 | â€” | 54 | Excluded (6/10) |
| [E9d-q4bf16-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L43) | 262,144 Â· int8 Â· 2 Â· IQ4_NL read-only SSD | 154.2 / 3,566 / 1.19 | 160.5 / 4,882 / 6.01 | â€” | â€” | 37 | â€” |
| [E3b-0174-q6kxl-e8direct](../bench/qwen4/results/release/strata-desktop.jsonl#L16) | 262,144 Â· int8 Â· 2 Â· Q8_0 read-only SSD | 162.3 / 3,467 / 1.23 | 153.1 / 5,058 / 5.80 | 155.9 / 4,946 / 21.39 | â€” | 35 | Excluded (4/10) |
| [E6b-0174-mixq6-reserve512](../bench/qwen4/results/release/strata-desktop.jsonl#L38) | 262,144 Â· int8 Â· 2 Â· Q8_0 read-only SSD | 148.8 / 3,616 / 1.18 | 151.5 / 5,035 / 5.83 | 143.4 / 4,965 / 21.32 | â€” | â€” | Excluded (6/10) |
| [E9f-q4bf16-eiq4nl-resident](../bench/qwen4/results/release/strata-desktop.jsonl#L49) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 103.3 / 3,031 / 1.40 | 150.4 / 3,596 / 8.16 | â€” | â€” | 78 | â€” |
| [E6a-0174-mixq6bf16d-e8](../bench/qwen4/results/release/strata-desktop.jsonl#L30) | 262,144 Â· int8 Â· 2 Â· Q8_0 read-only SSD | 142.4 / 3,524 / 1.21 | 142.6 / 5,042 / 5.82 | 134.8 / 4,962 / 21.33 | â€” | 25 | Excluded (8/10) |
| [E9e-mixq6-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L46) | 262,144 Â· int8 Â· 2 Â· IQ4_NL read-only SSD | 110.3 / 3,364 / 1.26 | 100.3 / 4,777 / 6.14 | â€” | â€” | 41 | â€” |
| [E3c-0174-q4kxl-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L21) | 262,144 Â· int8 Â· 2 Â· IQ4_NL read-only SSD | 200.3 / 3,709 / 1.15 | â€” | â€” | â€” | â€” | â€” |
| [E3d-0174-q4kxl-e8mmap](../bench/qwen4/results/release/strata-desktop.jsonl#L23) | 262,144 Â· int8 Â· 2 Â· Q8_0 OS file cache | 174.0 / 3,466 / 1.23 | â€” | â€” | â€” | â€” | â€” |
| [E5a-0174-q6kxl-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L27) | 1,048,576 Â· q4_0 Â· 2 Â· Q8_0 read-only SSD | â€” | â€” | 127.4 / 4,504 / 23.50 | 415,175: 113.4 / 3,774 / 110.00 | â€” | â€” |
| [E5b-0174-mixq6-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L35) | 1,048,576 Â· q4_0 Â· 2 Â· Q8_0 read-only SSD | â€” | â€” | â€” | 846,782: 82.8 / 3,036 / 278.95 | â€” | â€” |
| [E5c-0174-mixq6-e8-q4kv-true1m](../bench/qwen4/results/release/strata-desktop.jsonl#L36) | 1,048,576 Â· q4_0 Â· 2 Â· Q8_0 read-only SSD | â€” | â€” | â€” | 1,020,043: 83.1 / 2,790 / 365.65 | â€” | â€” |


### RTX 5070 Ti 16 GB Â· Strata WSL2 PR #7774

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L5) | â€” Â· â€” Â· â€” Â· IQ4_NL locked RAM | 166.0 / 3,291 / 1.30 | 175.9 / 4,033 / 7.32 | â€” | 59,152: 168.9 / 3,912 / 15.12 | â€” | â€” |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../bench/qwen4/results/strata-desk.jsonl#L18) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 170.8 / 2,806 / 1.53 | 173.9 / 4,174 / 7.08 | 159.4 / 4,098 / 25.93 | 213,099: 151.6 / 3,826 / 55.70 | â€” | 196.0 (10/10) |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L13) | â€” Â· â€” Â· â€” Â· IQ4_NL locked RAM | 164.9 / 2,893 / 1.48 | 169.1 / 4,112 / 7.18 | 158.9 / 4,003 / 26.54 | â€” | â€” | Excluded (5/8) |
| [D6-q4kxl-learned-thinkhigh](../bench/qwen4/results/strata-desk.jsonl#L33) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 162.7 / 2,377 / 1.80 | 162.9 / 3,679 / 8.03 | â€” | â€” | â€” | 161.7 (10/10) |
| [D4c-control-uniform](../bench/qwen4/results/strata-desk.jsonl#L29) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 146.9 / 2,602 / 1.64 | 141.9 / 3,650 / 8.09 | 137.0 / 3,548 / 29.94 | â€” | â€” | 168.3 (10/10) |
| [D5-q4kxl-ple4nl-learnedprof](../bench/qwen4/results/strata-desk.jsonl#L24) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 137.4 / 3,160 / 1.35 | 136.6 / 3,635 / 8.12 | 137.8 / 3,616 / 29.38 | â€” | 330 | 215.3 (10/10) |
| [D0-q4km-ple4nl-arena-mtp2](../bench/qwen4/results/strata-desk.jsonl#L1) | â€” Â· â€” Â· â€” Â· IQ4_NL | 62.7 / 129 / 33.08 | 85.8 / 173 / 170.30 | â€” | 59,148: 92.6 / 734 / 80.64 | â€” | â€” |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L9) | â€” Â· â€” Â· â€” Â· Q8_0 locked RAM | â€” | â€” | 108.0 / 1,703 / 62.39 | 213,096: 122.8 / 2,596 / 82.10 | â€” | Excluded (3/8) |


### RTX 5070 Ti 16 GB Â· Strata historical PR #7774

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E1a-ac85058-prod](../bench/qwen4/results/release/strata-desktop.jsonl#L1) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 169.0 / 3,553 / 1.20 | 183.9 / 5,082 / 5.78 | 165.4 / 4,979 / 21.25 | â€” | 74 | Excluded (0/10) |
| [N1-native-q4kxl-prod](../bench/qwen4/results/strata-desk-native.jsonl#L1) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | 159.0 / 3,986 / 1.07 | 154.5 / 4,931 / 5.95 | 144.0 / 4,864 / 21.75 | â€” | 91 | 185.1 (10/10) |
| [Q6r-native-q6kxl-resident](../bench/qwen4/results/strata-desk-native.jsonl#L6) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | â€” | 37.2 / 711 / 41.27 | â€” | â€” | â€” | â€” |
| [Q6r2-native-q6kxl-resident](../bench/qwen4/results/strata-desk-native.jsonl#L9) | 262,144 Â· int8 Â· 2 Â· IQ4_NL locked RAM | â€” | â€” | 44.4 / 929 / 113.93 | â€” | â€” | â€” |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L12) | 1,048,576 Â· q4_0 Â· 2 Â· IQ4_NL OS file cache | â€” | â€” | 130.0 / 3,642 / 29.06 | 415,173: 113.8 / 2,691 / 154.30<br>811,392: 96.7 / 2,098 / 386.79 | â€” | â€” |


### RTX 5070 Ti 16 GB Â· llama.cpp b12977

| Capture | Capacity Â· KV Â· MTP Â· Engram | 4K | 29â€“32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [llamabench-desktop](../bench/qwen4/results/llamacpp_desk_q4kxl.md) | â€” Â· f16 Â· 0 Â· IQ4_NL RAM/CPU Â· llama-bench pp4096/tg128 | â€” | â€” | â€” | 0: 62.1 / 2,711 / â€”<br>32,768: 59.7 / 2,700 / â€”<br>65,536: 58.1 / 2,624 / â€” | â€” | â€” |
| [llamabench-q8-reference](../bench/qwen4/results/release/historical-notes.md) | â€” Â· â€” Â· 0 Â· Q8_0 RAM/CPU Â· llama-bench pp4096/tg128 | â€” | â€” | â€” | 0: 31.9 / 333 / â€” | â€” | â€” |


## Long-context leaderboard

Ranked by completed populated prompt length. TTFT and the historical Inkling cold-prefill measurement are shown separately in the same column. Retrieval on the Qwen4 benchmark is a two-needle check. The Inkling rows use historical offline coding and follow-ups.

| Capture | Actual prompt | Capacity / KV / MTP | Prefill tok/s | TTFT or cold prefill s | Decode tok/s | Retrieval | Memory / placement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E5c-0174-mixq6-e8-q4kv-true1m](../bench/qwen4/results/release/strata-desktop.jsonl#L36) | 1,020,043 | 1,048,576 / q4_0 / 2 | 2,789.6 | 365.65 | 83.06 | Pass | 54.56 GiB RAM Â· Q8_0 read-only SSD Â· 1 GiB conversation cache; 8.5 GiB minimum available RAM; 80% of KV reads in VRAM |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L18) | 983,021 | 1,048,576 / int8 / 1 | 1,104.1 | 890.36 | 76.53 | Pass | 18.51 GiB RAM Â· IQ4_NL locked RAM Â· INT8 KV memory stress; insufficient sustained headroom |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L32) | 983,021 | 1,048,576 / q4_0 / 1 | 940.7 | 1,045.00 | 79.39 | Pass | 24.27 GiB RAM Â· IQ4_NL locked RAM Â· Qualified experimental capture, 24.3 GiB peak RAM |
| [E5b-0174-mixq6-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L35) | 846,782 | 1,048,576 / q4_0 / 2 | 3,035.6 | 278.95 | 82.85 | Pass | 54.25 GiB RAM Â· Q8_0 read-only SSD Â· 1 GiB conversation cache; 8.9 GiB minimum available RAM |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L14) | 811,392 | 1,048,576 / q4_0 / 2 | 2,097.8 | 386.79 | 96.68 | Pass | 59.19 GiB RAM Â· IQ4_NL OS file cache Â· Normal desktop; stable up to 811,392 tokens |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L17) | 479,610 | 1,048,576 / int8 / 1 | 1,325.5 | 361.84 | 80.32 | Pass | 18.94 GiB RAM Â· IQ4_NL locked RAM Â· INT8 KV memory stress; insufficient sustained headroom |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L31) | 479,610 | 1,048,576 / q4_0 / 1 | 1,054.8 | 454.69 | 95.28 | Pass | 24.14 GiB RAM Â· IQ4_NL locked RAM Â· Qualified experimental capture, 24.3 GiB peak RAM |
| [E5a-0174-q6kxl-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L28) | 415,175 | 1,048,576 / q4_0 / 2 | 3,774.4 | 110.00 | 113.37 | Pass | 53.08 GiB RAM Â· Q8_0 read-only SSD Â· The largest attempt overlapped a conversion and hit the RAM guard |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L13) | 415,173 | 1,048,576 / q4_0 / 2 | 2,690.7 | 154.30 | 113.76 | Pass | 55.93 GiB RAM Â· IQ4_NL OS file cache Â· Normal desktop; stable up to 811,392 tokens |
| [inkling-maximum-qualification](../docs/inkling-turing-20261122.md) | 242,134 | 262,144 / q8_0 / 0 | 437.3 | 556.10 | 26.80 | 3/3 follow-ups; 7/7 hidden tests | â€” GiB RAM Â· None |
| [gsq-256k-ub1024](../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L4) | 224,781 | 262,144 / q8_0 / 0 | 355.0 | 634.00 | 21.40 | â€” | â€” GiB RAM Â· None |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../bench/qwen4/results/strata-desk.jsonl#L21) | 213,099 | 262,144 / int8 / 2 | 3,825.8 | 55.70 | 151.61 | Pass | 41.66 GiB RAM Â· IQ4_NL locked RAM |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../bench/qwen4/results/strata.jsonl#L9) | 213,098 | 270,336 / int8 / 1 | 1,547.5 | 137.71 | 98.98 | Pass | 21.71 GiB RAM Â· IQ4_NL locked RAM |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../bench/qwen4/results/strata.jsonl#L22) | 213,097 | 270,336 / int8 / 1 | 1,510.3 | 141.10 | 103.43 | Pass | 11.93 GiB RAM Â· IQ4_NL locked RAM Â· First run; cold file/cache conditions |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../bench/qwen4/results/strata.jsonl#L28) | 213,097 | 270,336 / int8 / 1 | 1,507.3 | 141.38 | 104.12 | Pass | 22.67 GiB RAM Â· IQ4_NL locked RAM Â· Repeat after resident placement warmed |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L14) | 213,096 | 262,144 / None / 1 | 1,541.1 | 138.27 | 97.61 | Pass | 24.85 GiB RAM Â· Q5_1 locked RAM |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L10) | 213,096 | â€” / None / â€” | 2,595.7 | 82.10 | 122.76 | Pass | 49.80 GiB RAM Â· Q8_0 locked RAM |
| [S9-q4kxl-ple4nl-kvres-256k](../bench/qwen4/results/strata.jsonl#L54) | 211,918 | 270,336 / int8 / 1 | 1,416.3 | 149.62 | 82.04 | Pass | 24.62 GiB RAM Â· IQ4_NL locked RAM Â· Historical server Q4_K_XL trunk removed |
| [V3-B2-0174-prod-rep](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L22) | 211,913 | 262,144 / int8 / 2 | 1,489.1 | 142.31 | 94.72 | Pass | 22.85 GiB RAM Â· IQ4_NL locked RAM Â· Engine A/B, repeat |
| [V2-C-0174-kvfp8](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L16) | 211,912 | 262,144 / fp8 / 2 | 1,296.1 | 163.50 | 96.31 | Pass | 22.87 GiB RAM Â· IQ4_NL locked RAM Â· Experimental FP8 KV; software path on Turing |
| [V0-A-ac85058-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L4) | 211,911 | 262,144 / int8 / 2 | 1,523.6 | 139.09 | 89.25 | Pass | 22.74 GiB RAM Â· IQ4_NL locked RAM Â· Engine A/B control |
| [V1-B-0174-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L10) | 211,910 | 262,144 / int8 / 2 | 1,491.0 | 142.13 | 106.79 | Pass | 22.83 GiB RAM Â· IQ4_NL locked RAM Â· Engine A/B, first 0.1.74 run |
| [inkling-balanced-qualification](../docs/inkling-turing-20261122.md) | 185,099 | 204,800 / q8_0 / 0 | 652.5 | 285.70 | 30.50 | 3/3 follow-ups; 7/7 hidden tests | â€” GiB RAM Â· None |


## Frozen coding subset

Six selected SWE-bench Verified tasks, one run per configuration and a 40-minute timeout per task. Strict requires held-out test success and an agent that finished within the limit. Time is summed agent wall time. The grader replaces protected tests. The test edit audit flags suspicious removals or replacements of existing test lines and separates additive changes. It does not infer intent. A one-task difference cannot establish general coding ability.

| Run | Engine | Strict | Minutes | Tools / errors | Generated tokens | Timeouts | Runs with existing test removals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [qwen4-mixq6bf16d-desktop](models/desktop-mixq6.md) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 6/6 | 54.0 | 337 / 0 | 320,299 | 0 | 0 |
| [qwen4-iq4xs-server](models/server-256k.md) | Strata historical PR #7774 | 6/6 | 58.1 | 338 / 0 | 223,662 | 0 | 1 |
| [swift-server](models/swift.md) | llama.cpp b12519 | 6/6 | 99.2 | 245 / 1 | 130,425 | 0 | 0 |
| [qwen4-q4kxl-0174-desktop](models/desktop-q4kxl.md) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 5/6 | 37.4 | 240 / 0 | 280,757 | 0 | 0 |
| [qwen4-q4kxl-desktop](models/desktop-q4kxl.md) | Strata historical PR #7774 | 5/6 | 38.2 | 336 / 0 | 216,532 | 0 | 1 |
| [inkling-max-server](models/inkling-maximum.md) | llama.cpp fork (binary reports e4a7ea6) | 5/6 | 96.4 | 344 / 0 | 161,986 | 1 | 1 |


### inkling-max-server

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L1) | Pass / Pass | 397.6 | 34 / 0 | 16,066 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L2) | Pass / Pass | 901.2 | 74 / 0 | 35,623 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L3) | Pass / Pass | 503.5 | 43 / 0 | 16,147 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L4) | Pass / Pass | 412.0 | 37 / 0 | 10,190 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L5) | Pass / Fail | 2,401.6 | 101 / 0 | 60,792 | Yes | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L6) | Pass / Pass | 1,170.8 | 55 / 0 | 23,168 | No | 3 |


### qwen4-iq4xs-server

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L7) | Pass / Pass | 224.5 | 22 / 0 | 18,573 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L8) | Pass / Pass | 412.8 | 48 / 0 | 33,029 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L9) | Pass / Pass | 344.4 | 49 / 0 | 21,560 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L10) | Pass / Pass | 610.8 | 57 / 0 | 40,753 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L11) | Pass / Pass | 892.4 | 77 / 0 | 50,070 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L12) | Pass / Pass | 1,001.5 | 85 / 0 | 59,677 | No | 3 |


### qwen4-mixq6bf16d-desktop

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L13) | Pass / Pass | 238.6 | 34 / 0 | 30,091 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L14) | Pass / Pass | 277.6 | 30 / 0 | 36,772 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L15) | Pass / Pass | 380.6 | 41 / 0 | 44,721 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L16) | Pass / Pass | 727.7 | 55 / 0 | 50,447 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L17) | Pass / Pass | 764.5 | 97 / 0 | 77,651 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L18) | Pass / Pass | 852.9 | 80 / 0 | 80,617 | No | 0 |


### qwen4-q4kxl-0174-desktop

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L19) | Pass / Pass | 46.9 | 14 / 0 | 7,103 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L20) | Pass / Pass | 258.8 | 34 / 0 | 37,881 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L21) | Pass / Pass | 274.1 | 40 / 0 | 39,519 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L22) | Pass / Pass | 583.0 | 61 / 0 | 42,314 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L23) | Pass / Pass | 1,065.0 | 87 / 0 | 153,356 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L24) | Fail / Fail | 19.1 | 4 / 0 | 584 | No | 0 |


### qwen4-q4kxl-desktop

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L25) | Pass / Pass | 223.6 | 39 / 0 | 31,969 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L26) | Pass / Pass | 132.9 | 31 / 0 | 17,382 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L27) | Pass / Pass | 299.0 | 53 / 0 | 34,917 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L28) | Pass / Pass | 360.9 | 57 / 0 | 24,695 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L29) | Pass / Pass | 615.2 | 84 / 0 | 54,902 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L30) | Fail / Fail | 662.7 | 72 / 0 | 52,667 | No | 6 |


### swift-server

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L31) | Pass / Pass | 330.9 | 22 / 0 | 9,491 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L32) | Pass / Pass | 977.4 | 37 / 0 | 26,063 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L33) | Pass / Pass | 710.5 | 30 / 0 | 17,693 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L34) | Pass / Pass | 1,026.6 | 52 / 0 | 18,161 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L35) | Pass / Pass | 1,101.5 | 42 / 1 | 19,944 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L36) | Pass / Pass | 1,807.8 | 62 / 0 | 39,073 | No | 0 |
