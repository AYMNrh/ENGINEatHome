# Qwen4 campaign leaderboard

[Model catalog](models/README.md) · [Reproduction and methodology](qwen4-reproduction.md) · [Mixed precision](mixed-precision.md) · [Machine-readable data](results/qwen4-campaign.json). A dash means unavailable.

## Distribution fidelity

KLD describes probability-distribution fidelity to the **quantized UD-Q8_K_XL + Q8_0 Engram reference**, with lower values closer. Top-1 agreement counts identical most-probable tokens. Neither metric ranks intelligence or agent performance: GSQ-RCO IQ3_XXS sits near the bottom of this table yet completed every task of the [controlled coding comparison](#controlled-desktop-coding-comparison-2026-12-08), so numerical fidelity and measured coding capability can diverge substantially. The reference perplexity is 5.932855. Basalt scored the same reference on its own decode path. The Q8_0 and Basalt figures below use raw precision (earlier rounded summaries gave 0.02850 and 0.06620).

| KLD rank | Top-1 rank | Weights | Mean KLD ↓ | Top-1 ↑ | PPL |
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
| 12 | 13 | [Desktop Qwen4 GSQ-RCO IQ3_XXS + Q8_0 Engram](models/desktop-gsq-iq3xxs.md) | 0.11803 | 87.05% | 5.9847 |
| 13 | 12 | [Server GSQ-RCO IQ3_XXS + IQ4_NL Engram](models/server-gsq-iq3xxs.md) | 0.12019 | 87.07% | 5.9867 |


## Inference by GPU and engine

Figures are from fresh populated prompts unless the workload states otherwise. Each cell reports decode / prefill tok/s / TTFT seconds. Approximate bands use actual depths. Run IDs link to the raw capture; each row keeps its own MTP, KV, Engram and workload. The agent column shows medians only for replays that made valid tool calls on every requested turn.

### RTX 2080 Ti 22 GB · Strata 0.1.74 Linux CUDA 12.9 (v0.2.26)

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [V2-C-0174-kvfp8](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L13) | 262,144 · fp8 · 2 · IQ4_NL locked RAM | 123.5 / 1,336 / 3.19 | 122.7 / 1,406 / 20.89 | 97.3 / 1,368 / 77.39 | 211,912: 96.3 / 1,296 / 163.50 | — | 161.9 (6/6) |
| [B0-prod-control](../bench/qwen4/results/release/strata-server-mixed.jsonl#L1) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 127.8 / 1,503 / 2.83 | 121.9 / 1,632 / 17.99 | 105.0 / 1,588 / 66.65 | — | 96 | — |
| [V3-B2-0174-prod-rep](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L19) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 125.1 / 1,490 / 2.86 | 118.1 / 1,621 / 18.12 | 101.3 / 1,581 / 66.96 | 211,913: 94.7 / 1,489 / 142.31 | — | 140.1 (6/6) |
| [V1-B-0174-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L7) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 127.4 / 1,494 / 2.85 | 112.5 / 1,626 / 18.06 | 100.8 / 1,581 / 66.93 | 211,910: 106.8 / 1,491 / 142.13 | — | 136.7 (6/6) |
| [B3-iq4xs-selective-bf16](../bench/qwen4/results/release/strata-server-mixed.jsonl#L5) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 115.5 / 1,807 / 2.36 | 107.9 / 2,005 / 14.64 | 101.7 / 1,925 / 54.98 | — | 102 | — |
| [B4-iq4xs-all-bf16](../bench/qwen4/results/release/strata-server-mixed.jsonl#L9) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 95.4 / 1,827 / 2.33 | 103.5 / 1,988 / 14.77 | 87.6 / 1,917 / 55.21 | — | 111 | — |


### RTX 2080 Ti 22 GB · Strata 0.1.77 Linux CUDA 12.9 (v0.2.29)

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [A-d2on-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L101) | 262,144 · int8 · 2 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 140.6 / 1,488 / 2.86<br>4,252: 150.5 / 1,495 / 2.84<br>29,359: 138.1 / 1,630 / 18.01<br>29,359: 117.8 / 1,617 / 18.16<br>105,842: 108.2 / 1,584 / 66.82<br>211,906: 117.5 / 1,494 / 141.88 | — | 160.0 (6/6) |
| [A-d3on-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L77) | 262,144 · int8 · 3 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 140.5 / 1,497 / 2.84<br>4,252: 139.4 / 1,493 / 2.85<br>29,359: 133.7 / 1,627 / 18.04<br>29,359: 124.7 / 1,622 / 18.10<br>105,842: 104.8 / 1,585 / 66.79<br>211,906: 102.5 / 1,493 / 141.91 | — | 172.2 (6/6) |
| [A-d3off-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L69) | 262,144 · int8 · 3 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 139.6 / 1,496 / 2.84<br>4,252: 133.5 / 1,496 / 2.84<br>29,359: 133.6 / 1,630 / 18.02<br>29,359: 122.3 / 1,618 / 18.15<br>105,842: 96.4 / 1,584 / 66.84<br>211,906: 91.5 / 1,495 / 141.78 | — | 171.7 (6/6) |
| [A-d3off-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L93) | 262,144 · int8 · 3 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 120.8 / 1,497 / 2.84<br>4,252: 139.5 / 1,495 / 2.85<br>29,359: 132.2 / 1,628 / 18.04<br>29,359: 129.0 / 1,619 / 18.14<br>105,842: 99.0 / 1,586 / 66.75<br>211,906: 92.2 / 1,496 / 141.66 | — | 171.6 (6/6) |
| [A-d2off-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L53) | 262,144 · int8 · 2 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 147.4 / 1,500 / 2.83<br>4,252: 148.5 / 1,501 / 2.83<br>29,359: 132.1 / 1,629 / 18.02<br>29,359: 139.5 / 1,618 / 18.15<br>105,842: 110.6 / 1,585 / 66.77<br>211,906: 112.8 / 1,498 / 141.49 | — | 160.8 (6/6) |
| [P2-iq4-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L1) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 144.0 / 1,817 / 2.34 | 123.5 / 1,988 / 14.77 | 112.7 / 1,922 / 55.07 | 211,906: 108.7 / 1,790 / 118.40 | — | — |
| [A-d2on-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L61) | 262,144 · int8 · 2 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 133.1 / 1,503 / 2.83<br>4,252: 139.2 / 1,488 / 2.86<br>29,359: 127.7 / 1,629 / 18.02<br>29,359: 131.1 / 1,619 / 18.14<br>105,842: 113.0 / 1,586 / 66.75<br>211,906: 101.6 / 1,495 / 141.77 | — | 159.9 (6/6) |
| [A-d2off-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L109) | 262,144 · int8 · 2 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 137.5 / 1,494 / 2.85<br>4,252: 148.3 / 1,487 / 2.86<br>29,359: 125.0 / 1,625 / 18.07<br>29,359: 134.3 / 1,618 / 18.14<br>105,842: 114.0 / 1,585 / 66.78<br>211,906: 104.7 / 1,494 / 141.88 | — | 160.5 (6/6) |
| [A-d3on-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L85) | 262,144 · int8 · 3 · IQ4_NL locked RAM · q4bench + tools + 6-turn agent replay | — | — | — | 4,252: 123.8 / 1,488 / 2.86<br>4,252: 135.0 / 1,496 / 2.84<br>29,359: 124.7 / 1,628 / 18.03<br>29,359: 132.0 / 1,619 / 18.13<br>105,842: 98.8 / 1,586 / 66.72<br>211,906: 99.8 / 1,496 / 141.66 | — | 171.8 (6/6) |
| [P2-xxs-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L13) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 132.9 / 1,566 / 2.71 | 119.5 / 1,912 / 15.35 | 100.4 / 1,884 / 56.17 | 211,906: 101.5 / 1,766 / 119.98 | — | — |
| [P2-sel-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L7) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 129.8 / 1,799 / 2.36 | 113.7 / 1,985 / 14.79 | 105.8 / 1,918 / 55.17 | 211,905: 95.3 / 1,793 / 118.17 | — | — |
| [P2-iq3s-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L42) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 120.5 / 1,576 / 2.70 | 113.0 / 1,922 / 15.28 | 104.1 / 1,893 / 55.92 | 211,907: 100.9 / 1,768 / 119.83 | — | — |
| [M1-0177](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L123) | 1,048,576 · q4_0 · 2 · IQ4_NL locked RAM | 112.0 / 1,155 / 3.68 | 103.2 / 1,216 / 24.15 | 94.2 / 1,204 / 87.90 | 211,907: 88.6 / 1,165 / 181.85<br>477,788: 87.6 / 1,073 / 445.10<br>979,629: 76.4 / 934 / 1,048.66 | — | — |


### RTX 2080 Ti 22 GB · Strata historical PR #7774

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../bench/qwen4/results/strata.jsonl#L25) | 270,336 · int8 · 1 · IQ4_NL locked RAM | 117.2 / 1,365 / 3.13 | 116.9 / 1,636 / 18.05 | 104.9 / 1,607 / 66.11 | 213,097: 104.1 / 1,507 / 141.38 | — | 153.6 (10/10) |
| [S8b-depth1](../bench/qwen4/results/strata.jsonl#L42) | 262,144 · int8 · 1 · IQ4_NL locked RAM | 120.8 / 1,371 / 3.10 | 114.7 / 1,625 / 18.06 | — | — | — | 130.8 (6/6) |
| [S8-mtp2](../bench/qwen4/results/strata.jsonl#L33) | 270,336 · int8 · 1 · IQ4_NL locked RAM | 120.8 / 1,372 / 3.10 | 114.2 / 1,629 / 18.03 | — | — | — | 130.6 (6/6) |
| [S10-fixed-spec3](../bench/qwen4/results/strata.jsonl#L60) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 117.1 / 1,366 / 3.11 | 106.6 / 1,626 / 18.06 | — | — | — | 141.1 (6/6) |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../bench/qwen4/results/strata.jsonl#L19) | 270,336 · int8 · 1 · IQ4_NL locked RAM | 65.3 / 359 / 11.92 | 106.4 / 1,084 / 27.26 | 101.7 / 1,610 / 66.01 | 213,097: 103.4 / 1,510 / 141.10 | — | 154.0 (10/10) |
| [V0-A-ac85058-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L1) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 113.9 / 1,391 / 3.06 | 103.9 / 1,636 / 17.95 | 90.0 / 1,616 / 65.50 | 211,911: 89.2 / 1,524 / 139.09 | — | 123.6 (6/6) |
| [S10-adaptive-spec5-minp04-lc2](../bench/qwen4/results/strata.jsonl#L57) | 262,144 · int8 · adaptive · IQ4_NL locked RAM | 114.8 / 1,372 / 3.10 | 103.6 / 1,628 / 18.04 | — | — | — | 145.0 (6/6) |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L4) | 262,144 · — · 1 · IQ4_NL locked RAM | 106.5 / 1,383 / 3.10 | 103.3 / 1,640 / 18.01 | — | 59,151: 102.4 / 1,645 / 35.96 | — | — |
| [S8b-depth2](../bench/qwen4/results/strata.jsonl#L45) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 112.9 / 1,366 / 3.11 | 100.8 / 1,628 / 18.03 | — | — | — | 148.5 (6/6) |
| [M1-ac85058](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L117) | 1,048,576 · q4_0 · 2 · IQ4_NL locked RAM | 104.9 / 1,123 / 3.79 | 99.8 / 1,223 / 24.01 | 89.6 / 1,223 / 86.54 | 211,908: 84.2 / 1,180 / 179.55 | — | — |
| [S8-mtp4](../bench/qwen4/results/strata.jsonl#L36) | 270,336 · int8 · 3 · IQ4_NL locked RAM | 94.8 / 1,366 / 3.11 | 91.4 / 1,628 / 18.03 | — | — | — | 144.9 (6/6) |
| [S9-q4kxl-ple4nl-kvres-256k](../bench/qwen4/results/strata.jsonl#L51) | 270,336 · int8 · 1 · IQ4_NL locked RAM | 89.6 / 1,270 / 3.36 | 90.9 / 1,476 / 19.90 | 87.7 / 1,487 / 71.18 | 211,918: 82.0 / 1,416 / 149.62 | — | Excluded (9/10) |
| [S8b-depth0](../bench/qwen4/results/strata.jsonl#L39) | 262,144 · int8 · 0 · IQ4_NL locked RAM | 89.6 / 1,377 / 3.09 | 87.8 / 1,636 / 17.95 | — | — | — | 88.7 (6/6) |
| [S8b-depth4](../bench/qwen4/results/strata.jsonl#L48) | 262,144 · int8 · 4 · IQ4_NL locked RAM | 79.5 / 1,362 / 3.12 | 76.4 / 1,626 / 18.06 | — | — | — | 134.1 (6/6) |
| [S0-iq4xs-ple4nl-ram-mtp2](../bench/qwen4/results/strata.jsonl#L1) | 262,144 · — · 1 · IQ4_NL RAM | 97.0 / 812 / 5.27 | 73.7 / 1,368 / 21.59 | — | — | — | — |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../bench/qwen4/results/strata.jsonl#L8) | 270,336 · int8 · 1 · IQ4_NL locked RAM | — | — | 93.9 / 1,636 / 64.95 | 213,098: 99.0 / 1,548 / 137.71 | — | 135.6 (8/8) |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L12) | 262,144 · — · 1 · Q5_1 locked RAM | 106.2 / 1,382 / 3.10 | — | 99.6 / 1,632 / 65.10 | 213,096: 97.6 / 1,541 / 138.27 | — | Excluded (3/8) |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L17) | 1,048,576 · int8 · 1 · IQ4_NL locked RAM | — | — | — | 479,610: 80.3 / 1,326 / 361.84<br>983,021: 76.5 / 1,104 / 890.36 | — | — |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L31) | 1,048,576 · q4_0 · 1 · IQ4_NL locked RAM | — | — | — | 479,610: 95.3 / 1,055 / 454.69<br>983,021: 79.4 / 941 / 1,045.00 | — | — |


### RTX 2080 Ti 22 GB · llama.cpp b12519

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-swift](../bench/qwen4/results/baselines.jsonl#L1) | 262,144 · q4_0 · 3 · None | 36.7 / 516 / 8.30 | 27.8 / 453 / 65.48 | 21.6 / 305 / 349.16 | — | — | 54.9 (8/8) |


### RTX 2080 Ti 22 GB · llama.cpp b12843

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-inkling-obliterated](../bench/qwen4/results/baselines.jsonl#L6) | 262,144 · q4_0 · 0 · None | 52.5 / 1,112 / 3.79 | 47.0 / 914 / 33.83 | — | 117,773: 34.1 / 533 / 221.06 | — | 61.4 (8/8) |
| [gsq-256k-ub1024](../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L1) | 262,144 · q8_0 · 0 · None · Inkling cold/cached depth sweep | — | — | — | 44,946: 43.0 / 834 / 53.90<br>119,854: 31.1 / 537 / 223.10<br>179,762: 24.8 / 415 / 433.30<br>224,781: 21.4 / 355 / 634.00 | — | — |


### RTX 2080 Ti 22 GB · llama.cpp b12977

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [llamabench-server](../docs/results/qwen4-strata-20261204.json) | — · f16 · 0 · IQ4_NL RAM/CPU · llama-bench tg128 | — | — | — | 0: 75.9 / — / —<br>32,768: 71.9 / — / — | — | — |


### RTX 2080 Ti 22 GB · llama.cpp fork (binary reports e4a7ea6)

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [inkling-balanced-qualification](../docs/inkling-turing-20261122.md) | 204,800 · q8_0 · 0 · None · Inkling private offline coding + retrieval | — | — | — | 127,671: 35.8 / 767 / —<br>185,099: 30.5 / 652 / — | — | — |
| [inkling-maximum-qualification](../docs/inkling-turing-20261122.md) | 262,144 · q8_0 · 0 · None · Inkling private offline coding + retrieval | — | — | — | 126,908: 36.3 / 584 / —<br>242,134: 26.8 / 437 / — | — | — |


### RTX 5070 Ti 16 GB · Basalt native Windows

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E7b-basalt-nvfp4-mtp](../bench/qwen4/results/release/basalt-desktop.jsonl#L6) | 262,144 · int8 · MTP (engine default depth) · Q8_0 read-only SSD | 260.2 / 6,687 / 0.64 | 274.1 / 8,782 / 3.34 | 229.7 / 9,443 / 11.21 | — | 27 | Excluded (1/10) |
| [E7a-basalt-nvfp4-df2](../bench/qwen4/results/release/basalt-desktop.jsonl#L1) | 262,144 · int8 · DFlash2 (default) · Q8_0 read-only SSD | 228.7 / 6,091 / 0.70 | 220.3 / 8,525 / 3.44 | 208.9 / 9,695 / 10.92 | — | 59 | Excluded (1/10) |


### RTX 5070 Ti 16 GB · Strata 0.1.74 native Windows CUDA 13 (v0.2.26)

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E1b-0174-prod](../bench/qwen4/results/release/strata-desktop.jsonl#L6) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 197.1 / 4,213 / 1.01 | 202.2 / 5,169 / 5.68 | 174.1 / 5,041 / 20.99 | — | 54 | Excluded (6/10) |
| [E3a-0174-q4kxl-e8direct](../bench/qwen4/results/release/strata-desktop.jsonl#L11) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 185.2 / 3,792 / 1.12 | 189.7 / 5,101 / 5.76 | 165.7 / 5,005 / 21.14 | — | 54 | Excluded (6/10) |
| [E9d-q4bf16-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L43) | 262,144 · int8 · 2 · IQ4_NL read-only SSD | 154.2 / 3,566 / 1.19 | 160.5 / 4,882 / 6.01 | — | — | 37 | — |
| [E3b-0174-q6kxl-e8direct](../bench/qwen4/results/release/strata-desktop.jsonl#L16) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 162.3 / 3,467 / 1.23 | 153.1 / 5,058 / 5.80 | 155.9 / 4,946 / 21.39 | — | 35 | Excluded (4/10) |
| [E6b-0174-mixq6-reserve512](../bench/qwen4/results/release/strata-desktop.jsonl#L38) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 148.8 / 3,616 / 1.18 | 151.5 / 5,035 / 5.83 | 143.4 / 4,965 / 21.32 | — | — | Excluded (6/10) |
| [E9f-q4bf16-eiq4nl-resident](../bench/qwen4/results/release/strata-desktop.jsonl#L49) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 103.3 / 3,031 / 1.40 | 150.4 / 3,596 / 8.16 | — | — | 78 | — |
| [E6a-0174-mixq6bf16d-e8](../bench/qwen4/results/release/strata-desktop.jsonl#L30) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 142.4 / 3,524 / 1.21 | 142.6 / 5,042 / 5.82 | 134.8 / 4,962 / 21.33 | — | 25 | Excluded (8/10) |
| [E9e-mixq6-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L46) | 262,144 · int8 · 2 · IQ4_NL read-only SSD | 110.3 / 3,364 / 1.26 | 100.3 / 4,777 / 6.14 | — | — | 41 | — |
| [E3c-0174-q4kxl-eiq4nl-direct](../bench/qwen4/results/release/strata-desktop.jsonl#L21) | 262,144 · int8 · 2 · IQ4_NL read-only SSD | 200.3 / 3,709 / 1.15 | — | — | — | — | — |
| [E3d-0174-q4kxl-e8mmap](../bench/qwen4/results/release/strata-desktop.jsonl#L23) | 262,144 · int8 · 2 · Q8_0 OS file cache | 174.0 / 3,466 / 1.23 | — | — | — | — | — |
| [E5a-0174-q6kxl-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L27) | 1,048,576 · q4_0 · 2 · Q8_0 read-only SSD | — | — | 127.4 / 4,504 / 23.50 | 415,175: 113.4 / 3,774 / 110.00 | — | — |
| [E5b-0174-mixq6-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L35) | 1,048,576 · q4_0 · 2 · Q8_0 read-only SSD | — | — | — | 846,782: 82.8 / 3,036 / 278.95 | — | — |
| [E5c-0174-mixq6-e8-q4kv-true1m](../bench/qwen4/results/release/strata-desktop.jsonl#L36) | 1,048,576 · q4_0 · 2 · Q8_0 read-only SSD | — | — | — | 1,020,043: 83.1 / 2,790 / 365.65 | — | — |


### RTX 5070 Ti 16 GB · Strata 0.1.77 native Windows CUDA 13 (v0.2.29)

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [SWE-gsq3xxs-sd0](../bench/qwen4/results/release/strata-desktop-0177.jsonl#L1) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 288.5 / 4,636 / 0.92 | 270.4 / 6,454 / 4.55 | — | — | — | — |
| [SWE-q4kxl-sd0](../bench/qwen4/results/release/strata-desktop-0177.jsonl#L4) | 262,144 · int8 · 2 · Q8_0 read-only SSD | 206.9 / 4,470 / 0.95 | 204.2 / 6,873 / 4.27 | — | — | — | — |


### RTX 5070 Ti 16 GB · Strata WSL2 PR #7774

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L5) | — · — · — · IQ4_NL locked RAM | 166.0 / 3,291 / 1.30 | 175.9 / 4,033 / 7.32 | — | 59,152: 168.9 / 3,912 / 15.12 | — | — |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../bench/qwen4/results/strata-desk.jsonl#L18) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 170.8 / 2,806 / 1.53 | 173.9 / 4,174 / 7.08 | 159.4 / 4,098 / 25.93 | 213,099: 151.6 / 3,826 / 55.70 | — | 196.0 (10/10) |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L13) | — · — · — · IQ4_NL locked RAM | 164.9 / 2,893 / 1.48 | 169.1 / 4,112 / 7.18 | 158.9 / 4,003 / 26.54 | — | — | Excluded (5/8) |
| [D6-q4kxl-learned-thinkhigh](../bench/qwen4/results/strata-desk.jsonl#L33) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 162.7 / 2,377 / 1.80 | 162.9 / 3,679 / 8.03 | — | — | — | 161.7 (10/10) |
| [D4c-control-uniform](../bench/qwen4/results/strata-desk.jsonl#L29) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 146.9 / 2,602 / 1.64 | 141.9 / 3,650 / 8.09 | 137.0 / 3,548 / 29.94 | — | — | 168.3 (10/10) |
| [D5-q4kxl-ple4nl-learnedprof](../bench/qwen4/results/strata-desk.jsonl#L24) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 137.4 / 3,160 / 1.35 | 136.6 / 3,635 / 8.12 | 137.8 / 3,616 / 29.38 | — | 330 | 215.3 (10/10) |
| [D0-q4km-ple4nl-arena-mtp2](../bench/qwen4/results/strata-desk.jsonl#L1) | — · — · — · IQ4_NL | 62.7 / 129 / 33.08 | 85.8 / 173 / 170.30 | — | 59,148: 92.6 / 734 / 80.64 | — | — |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L9) | — · — · — · Q8_0 locked RAM | — | — | 108.0 / 1,703 / 62.39 | 213,096: 122.8 / 2,596 / 82.10 | — | Excluded (3/8) |


### RTX 5070 Ti 16 GB · Strata historical PR #7774

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E1a-ac85058-prod](../bench/qwen4/results/release/strata-desktop.jsonl#L1) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 169.0 / 3,553 / 1.20 | 183.9 / 5,082 / 5.78 | 165.4 / 4,979 / 21.25 | — | 74 | Excluded (0/10) |
| [N1-native-q4kxl-prod](../bench/qwen4/results/strata-desk-native.jsonl#L1) | 262,144 · int8 · 2 · IQ4_NL locked RAM | 159.0 / 3,986 / 1.07 | 154.5 / 4,931 / 5.95 | 144.0 / 4,864 / 21.75 | — | 91 | 185.1 (10/10) |
| [Q6r-native-q6kxl-resident](../bench/qwen4/results/strata-desk-native.jsonl#L6) | 262,144 · int8 · 2 · IQ4_NL locked RAM | — | 37.2 / 711 / 41.27 | — | — | — | — |
| [Q6r2-native-q6kxl-resident](../bench/qwen4/results/strata-desk-native.jsonl#L9) | 262,144 · int8 · 2 · IQ4_NL locked RAM | — | — | 44.4 / 929 / 113.93 | — | — | — |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L12) | 1,048,576 · q4_0 · 2 · IQ4_NL OS file cache | — | — | 130.0 / 3,642 / 29.06 | 415,173: 113.8 / 2,691 / 154.30<br>811,392: 96.7 / 2,098 / 386.79 | — | — |


### RTX 5070 Ti 16 GB · llama.cpp b12977

| Capture | Capacity · KV · MTP · Engram | 4K | 29–32K | 106K | Other populated depths | Ready s | Agent median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [llamabench-desktop](../bench/qwen4/results/llamacpp_desk_q4kxl.md) | — · f16 · 0 · IQ4_NL RAM/CPU · llama-bench pp4096/tg128 | — | — | — | 0: 62.1 / 2,711 / —<br>32,768: 59.7 / 2,700 / —<br>65,536: 58.1 / 2,624 / — | — | — |
| [llamabench-q8-reference](../bench/qwen4/results/release/historical-notes.md) | — · — · 0 · Q8_0 RAM/CPU · llama-bench pp4096/tg128 | — | — | — | 0: 31.9 / 333 / — | — | — |


## Long-context leaderboard

Ranked by completed populated prompt length. TTFT and the historical Inkling cold-prefill measurement are shown separately in the same column. Retrieval on the Qwen4 benchmark is a two-needle check. The Inkling rows use historical offline coding and follow-ups.

| Capture | Actual prompt | Capacity / KV / MTP | Prefill tok/s | TTFT or cold prefill s | Decode tok/s | Retrieval | Memory / placement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E5c-0174-mixq6-e8-q4kv-true1m](../bench/qwen4/results/release/strata-desktop.jsonl#L36) | 1,020,043 | 1,048,576 / q4_0 / 2 | 2,789.6 | 365.65 | 83.06 | Pass | 54.56 GiB RAM · Q8_0 read-only SSD · 1 GiB conversation cache; 8.5 GiB minimum available RAM; 80% of KV reads in VRAM |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L18) | 983,021 | 1,048,576 / int8 / 1 | 1,104.1 | 890.36 | 76.53 | Pass | 18.51 GiB RAM · IQ4_NL locked RAM · INT8 KV memory stress; insufficient sustained headroom |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L32) | 983,021 | 1,048,576 / q4_0 / 1 | 940.7 | 1,045.00 | 79.39 | Pass | 24.27 GiB RAM · IQ4_NL locked RAM · Qualified experimental capture, 24.3 GiB peak RAM |
| [M1-0177](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L130) | 979,629 | 1,048,576 / q4_0 / 2 | 934.2 | 1,048.66 | 76.38 | Pass | 26.24 GiB RAM · IQ4_NL locked RAM · qwen4-1m gateway configuration on 0.1.77 (since 2026-12-09) |
| [E5b-0174-mixq6-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L35) | 846,782 | 1,048,576 / q4_0 / 2 | 3,035.6 | 278.95 | 82.85 | Pass | 54.25 GiB RAM · Q8_0 read-only SSD · 1 GiB conversation cache; 8.9 GiB minimum available RAM |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L14) | 811,392 | 1,048,576 / q4_0 / 2 | 2,097.8 | 386.79 | 96.68 | Pass | 59.19 GiB RAM · IQ4_NL OS file cache · Normal desktop; stable up to 811,392 tokens |
| [S5b-iq4xs-ple4nl-1M-kvres](../bench/qwen4/results/strata.jsonl#L17) | 479,610 | 1,048,576 / int8 / 1 | 1,325.5 | 361.84 | 80.32 | Pass | 18.94 GiB RAM · IQ4_NL locked RAM · INT8 KV memory stress; insufficient sustained headroom |
| [S7-iq4xs-ple4nl-1M-kvq4](../bench/qwen4/results/strata.jsonl#L31) | 479,610 | 1,048,576 / q4_0 / 1 | 1,054.8 | 454.69 | 95.28 | Pass | 24.14 GiB RAM · IQ4_NL locked RAM · Qualified experimental capture, 24.3 GiB peak RAM |
| [M1-0177](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L129) | 477,788 | 1,048,576 / q4_0 / 2 | 1,073.4 | 445.10 | 87.62 | Pass | 26.14 GiB RAM · IQ4_NL locked RAM · qwen4-1m gateway configuration on 0.1.77 (since 2026-12-09) |
| [E5a-0174-q6kxl-e8-q4kv-1m](../bench/qwen4/results/release/strata-desktop.jsonl#L28) | 415,175 | 1,048,576 / q4_0 / 2 | 3,774.4 | 110.00 | 113.37 | Pass | 53.08 GiB RAM · Q8_0 read-only SSD · The largest attempt overlapped a conversion and hit the RAM guard |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../bench/qwen4/results/strata-desk-native.jsonl#L13) | 415,173 | 1,048,576 / q4_0 / 2 | 2,690.7 | 154.30 | 113.76 | Pass | 55.93 GiB RAM · IQ4_NL OS file cache · Normal desktop; stable up to 811,392 tokens |
| [inkling-maximum-qualification](../docs/inkling-turing-20261122.md) | 242,134 | 262,144 / q8_0 / 0 | 437.3 | 556.10 | 26.80 | 3/3 follow-ups; 7/7 hidden tests | — GiB RAM · None |
| [gsq-256k-ub1024](../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L4) | 224,781 | 262,144 / q8_0 / 0 | 355.0 | 634.00 | 21.40 | — | — GiB RAM · None |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../bench/qwen4/results/strata-desk.jsonl#L21) | 213,099 | 262,144 / int8 / 2 | 3,825.8 | 55.70 | 151.61 | Pass | 41.66 GiB RAM · IQ4_NL locked RAM |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../bench/qwen4/results/strata.jsonl#L9) | 213,098 | 270,336 / int8 / 1 | 1,547.5 | 137.71 | 98.98 | Pass | 21.71 GiB RAM · IQ4_NL locked RAM |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../bench/qwen4/results/strata.jsonl#L22) | 213,097 | 270,336 / int8 / 1 | 1,510.3 | 141.10 | 103.43 | Pass | 11.93 GiB RAM · IQ4_NL locked RAM · First run; cold file/cache conditions |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../bench/qwen4/results/strata.jsonl#L28) | 213,097 | 270,336 / int8 / 1 | 1,507.3 | 141.38 | 104.12 | Pass | 22.67 GiB RAM · IQ4_NL locked RAM · Repeat after resident placement warmed |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../bench/qwen4/results/strata.jsonl#L14) | 213,096 | 262,144 / None / 1 | 1,541.1 | 138.27 | 97.61 | Pass | 24.85 GiB RAM · Q5_1 locked RAM |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../bench/qwen4/results/strata-desk.jsonl#L10) | 213,096 | — / None / — | 2,595.7 | 82.10 | 122.76 | Pass | 49.80 GiB RAM · Q8_0 locked RAM |
| [S9-q4kxl-ple4nl-kvres-256k](../bench/qwen4/results/strata.jsonl#L54) | 211,918 | 270,336 / int8 / 1 | 1,416.3 | 149.62 | 82.04 | Pass | 24.62 GiB RAM · IQ4_NL locked RAM · Historical server Q4_K_XL trunk removed |
| [V3-B2-0174-prod-rep](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L22) | 211,913 | 262,144 / int8 / 2 | 1,489.1 | 142.31 | 94.72 | Pass | 22.85 GiB RAM · IQ4_NL locked RAM · Engine A/B, repeat |
| [V2-C-0174-kvfp8](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L16) | 211,912 | 262,144 / fp8 / 2 | 1,296.1 | 163.50 | 96.31 | Pass | 22.87 GiB RAM · IQ4_NL locked RAM · Experimental FP8 KV; software path on Turing |
| [V0-A-ac85058-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L4) | 211,911 | 262,144 / int8 / 2 | 1,523.6 | 139.09 | 89.25 | Pass | 22.74 GiB RAM · IQ4_NL locked RAM · Engine A/B control |
| [V1-B-0174-prod](../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L10) | 211,910 | 262,144 / int8 / 2 | 1,491.0 | 142.13 | 106.79 | Pass | 22.83 GiB RAM · IQ4_NL locked RAM · Engine A/B, first 0.1.74 run |
| [M1-ac85058](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L122) | 211,908 | 1,048,576 / q4_0 / 2 | 1,180.2 | 179.55 | 84.19 | Pass | 25.95 GiB RAM · IQ4_NL locked RAM · Same-config control on the previous ac85058 engine |
| [P2-iq3s-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L47) | 211,907 | 262,144 / int8 / 2 | 1,768.4 | 119.83 | 100.87 | Pass | 23.58 GiB RAM · IQ4_NL locked RAM · 2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1 |
| [M1-0177](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L128) | 211,907 | 1,048,576 / q4_0 / 2 | 1,165.3 | 181.85 | 88.62 | Pass | 26.08 GiB RAM · IQ4_NL locked RAM · qwen4-1m gateway configuration on 0.1.77 (since 2026-12-09) |
| [P2-iq4-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L6) | 211,906 | 262,144 / int8 / 2 | 1,789.7 | 118.40 | 108.74 | Pass | 23.10 GiB RAM · IQ4_NL locked RAM · 2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1 |
| [P2-xxs-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L18) | 211,906 | 262,144 / int8 / 2 | 1,766.1 | 119.98 | 101.48 | Pass | 23.06 GiB RAM · IQ4_NL locked RAM · 2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1 |
| [A-d2off-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L58) | 211,906 | 262,144 / int8 / 2 | 1,497.7 | 141.49 | 112.75 | Pass | 23.59 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 2: MTP depth 2, prompt lookup off |
| [A-d2on-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L66) | 211,906 | 262,144 / int8 / 2 | 1,494.7 | 141.77 | 101.59 | Pass | 23.24 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 2: MTP depth 2, prompt lookup on |
| [A-d3off-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L74) | 211,906 | 262,144 / int8 / 3 | 1,494.7 | 141.78 | 91.52 | Pass | 23.21 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 2: MTP depth 3, prompt lookup off |
| [A-d3on-p2](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L82) | 211,906 | 262,144 / int8 / 3 | 1,493.3 | 141.91 | 102.45 | Pass | 23.27 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 2: MTP depth 3, prompt lookup on (production configuration) |
| [A-d3on-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L90) | 211,906 | 262,144 / int8 / 3 | 1,495.9 | 141.66 | 99.85 | Pass | 23.25 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 1: MTP depth 3, prompt lookup on (production configuration) |
| [A-d3off-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L98) | 211,906 | 262,144 / int8 / 3 | 1,495.9 | 141.66 | 92.15 | Pass | 23.24 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 1: MTP depth 3, prompt lookup off |
| [A-d2on-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L106) | 211,906 | 262,144 / int8 / 2 | 1,493.6 | 141.88 | 117.50 | Pass | 23.10 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 1: MTP depth 2, prompt lookup on |
| [A-d2off-p1](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L114) | 211,906 | 262,144 / int8 / 2 | 1,493.6 | 141.88 | 104.71 | Pass | 23.05 GiB RAM · IQ4_NL locked RAM · Drafting A/B pass 1: MTP depth 2, prompt lookup off |
| [P2-sel-id](../bench/qwen4/server/gsq2/results/q4bench.jsonl#L12) | 211,905 | 262,144 / int8 / 2 | 1,793.3 | 118.17 | 95.32 | Pass | 23.26 GiB RAM · IQ4_NL locked RAM · 2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1 |
| [inkling-balanced-qualification](../docs/inkling-turing-20261122.md) | 185,099 | 204,800 / q8_0 / 0 | 652.5 | 285.70 | 30.50 | 3/3 follow-ups; 7/7 hidden tests | — GiB RAM · None |


## Frozen coding subset

Six selected SWE-bench Verified tasks, one run per configuration and a 40-minute timeout per task. Strict requires held-out test success and an agent that finished within the limit. Time is summed agent wall time. The grader replaces protected tests. The test edit audit flags suspicious removals or replacements of existing test lines and separates additive changes. It does not infer intent. A one-task difference cannot establish general coding ability.

| Run | Engine | Strict | Minutes | Tools / errors | Generated tokens | Timeouts | Runs with existing test removals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [qwen4-gsq3xxs-desktop](models/desktop-gsq-iq3xxs.md) | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) | 6/6 | 28.1 | 311 / 2 | 245,197 | 0 | 0 |
| [qwen4-q4kxl-0177-desktop](models/desktop-q4-q8.md) | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) | 6/6 | 42.6 | 319 / 0 | 278,703 | 0 | 1 |
| [srv-gsq3xxs-id](models/server-gsq-iq3xxs.md) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) | 6/6 | 52.5 | 268 / 0 | 238,718 | 0 | 1 |
| [qwen4-mixq6bf16d-desktop](models/desktop-mixq6.md) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 6/6 | 54.0 | 337 / 0 | 320,299 | 0 | 0 |
| [qwen4-iq4xs-server](models/server-256k.md) | Strata historical PR #7774 | 6/6 | 58.1 | 338 / 0 | 223,662 | 0 | 1 |
| [swift-server](models/swift.md) | llama.cpp b12519 | 6/6 | 99.2 | 245 / 1 | 130,425 | 0 | 0 |
| [srv-iq4xs-id](models/server-256k.md) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) | 5/6 | 35.7 | 266 / 0 | 196,794 | 0 | 1 |
| [qwen4-q4kxl-0174-desktop](models/desktop-q4kxl.md) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 5/6 | 37.4 | 240 / 0 | 280,757 | 0 | 0 |
| [qwen4-q4kxl-desktop](models/desktop-q4kxl.md) | Strata historical PR #7774 | 5/6 | 38.2 | 336 / 0 | 216,532 | 0 | 1 |
| [inkling-max-server](models/inkling-maximum.md) | llama.cpp fork (binary reports e4a7ea6) | 5/6 | 96.4 | 344 / 0 | 161,986 | 1 | 1 |


## Controlled desktop coding comparison (2026-12-08)

Both runs used the same RTX 5070 Ti desktop, Strata 0.1.77 native Windows (engine and serving layer), the official 2026-12-07 MTP iq4_nl pack at depth 2, the Q8_0 Engram read directly from the SSD, INT8 KV, 262,144 allocated tokens, a 1,024 MiB VRAM reserve and prompt lookup disabled. Only the weight trunk differs. The DSH harness, prompt, tools, sampling, 32,768-token budget, 40-minute limit, frozen Docker images and strict grader are the ones used by every run in the table above; the first tool-bearing request of each task is byte-identical in size across all desktop runs. These two rows are the controlled comparison. The table above mixes engines, drafters, Engram placements and prompt-lookup settings and is historical context only. One run per configuration on six tasks cannot establish general superiority.

| Metric | [Q4_K_XL](models/desktop-q4-q8.md) | [GSQ-RCO IQ3_XXS](models/desktop-gsq-iq3xxs.md) |
| --- | --- | --- |
| Mean KLD vs Q8_K_XL reference (stored weights) | 0.0410 | 0.1180 |
| Strict passes | 6/6 | 6/6 |
| Total minutes | 42.6 | 28.1 |
| Mean / median task seconds | 426 / 460 | 281 / 240 |
| Strict passes per hour | 8.5 | 12.8 |
| Generated tokens (reasoning) | 278,703 (230,793) | 245,197 (199,745) |
| Generated tokens per strict pass | 46,450 | 40,866 |
| Agent decode tok/s (generation time only) | 216.3 | 265.7 |
| Agent prefill tok/s (uncached input) | 2,198 | 2,497 |
| Prompt tokens served from prefix cache % | 98.6 | 98.3 |
| Tool calls / invalid (reliability) | 319 / 0 (100.0 %) | 311 / 2 (99.4 %) |
| Shell refusals | 0 | 0 |
| Timeouts | 0 | 0 |
| Runs changing existing test lines | 1 | 0 |
| Peak VRAM MiB / engine RAM GiB / Windows commit GiB / min available GiB | 14,105 / 26.5 / 92.7 / 4.6 | 14,106 / 21.6 / 93.7 / 7.8 |


| Task | Q4_K_XL | GSQ-RCO IQ3_XXS |
| --- | --- | --- |
| psf__requests-1142 | Pass · 166 s | Pass · 190 s |
| psf__requests-5414 | Pass · 420 s | Pass · 173 s |
| pytest-dev__pytest-10081 | Pass · 179 s | Pass · 179 s |
| pytest-dev__pytest-6202 | Pass · 595 s | Pass · 290 s |
| sphinx-doc__sphinx-10323 | Pass · 694 s | Pass · 404 s |
| sphinx-doc__sphinx-10449 | Pass · 500 s | Pass · 449 s |


**Finding.** Numerical fidelity and coding capability diverged in this comparison. GSQ-RCO IQ3_XXS has about 2.9× the mean KLD of Q4_K_XL (0.118 vs 0.041) and lower top-1 agreement, yet both completed 6/6 tasks under the strict rules. GSQ finished in 34% less total time (28.1 vs 42.6 minutes, 12.8 vs 8.5 strict passes per hour): it decoded 23% faster in agent use, generated 12% fewer tokens and spent less time in tools. It was faster on four tasks, tied on pytest-10081 and slower on requests-1142. Q4_K_XL made no invalid tool calls, while GSQ made two malformed bash calls and recovered from both. Neither refused the shell tool and neither timed out. Q4_K_XL's sphinx-10449 patch removed three existing test-expectation lines; these are the same lines the upstream held-out test patch removes, and the grader replaces the file. GSQ used about 5 GiB less engine RAM at the same VRAM. An idle image-generation service was stopped during the Q4_K_XL run only, to keep its 5.3 GB of committed (not resident) memory from triggering the memory guard, so the commit figures are not directly comparable. This is one run per configuration on six tasks: it shows that KLD alone did not predict coding outcomes here, not that GSQ is generally better. KLD still measures fidelity to the reference distribution, which matters for uses that need output close to the original model.

## Controlled server comparison: GSQ-RCO on the RTX 2080 Ti (2026-12-09)

Server RTX 2080 Ti 22 GB at a 175 W cap, Ryzen 5 2600, 32 GB DDR4. Every run: Strata 0.1.77 (engine and serving layer), the official 2026-12-07 MTP pack, IQ4_NL Engram locked in RAM, 262,144 allocated tokens, STRATA_BF16_TC=1. **Identical settings:** MTP depth 2, prompt lookup off, INT8 KV with 20,480 GPU-resident cells per attention layer (the rest streamed from pinned RAM), 4,096-token prefill chunks, 512 MiB VRAM reserve. **Optimized:** MTP depth 3 with the engine's default prompt lookup; GSQ variants also keep the whole KV in VRAM (IQ4_XS = the production configuration). SWE-bench used the identical settings, the same DSH harness, frozen images, prompts, budgets and strict grader as every coding row above, served through the gateway guard and an SSH tunnel. One run per configuration; IQ3_S and selective BF16 were not run on SWE-bench (IQ3_S judged too slow; selective BF16 slowest at long context with no memory advantage). The 2026-12-04 server row above (6/6, 58.1 min) used the ac85058 engine and production settings and is historical context only.

| Metric | [Stock IQ4_XS](models/server-256k.md) | [IQ4_XS + selective BF16](models/server-selective-bf16.md) | [GSQ-RCO IQ3_XXS](models/server-gsq-iq3xxs.md) | [GSQ-RCO IQ3_S](models/server-gsq-iq3s.md) |
| --- | --- | --- | --- | --- |
| Runtime KLD vs Q8_K_XL reference (16 chunks) | 0.0566 | 0.0531 | 0.1186 | 0.0929 (88.1 % top-1) |
| VRAM / GPU expert slots (identical settings) | 21,276 MiB / 10,240 slots | 21,404 MiB / 9,857 slots | 15,952 MiB / 10,240 slots | 16,974 MiB / 10,240 slots |
| Peak engine RAM (identical settings) | 23.0 GiB | 23.5 GiB | 22.7 GiB | 23.5 GiB |
| Decode tok/s, identical settings, 4.3K / 29K / 106K / 213K | 142 / 126 / 113 / 109 | 130 / 116 / 106 / 95 | 130 / 121 / 100 / 102 | 125 / 115 / 104 / 101 |
| Prefill tok/s at 29K / TTFT at 106K | 1,988 / 55 s | 1,987 / 55 s | 1,915 / 56 s | 1,924 / 56 s |
| Tokens per verify step at 29K | 2.28 | 2.28 | 2.38 | 2.29 |
| GPU energy J/token at 29K | 1.25 | 1.40 | 1.37 | 1.45 |
| Decode tok/s, optimized config, 4.3K / 29K / 106K / 213K | 123 / 128 / 102 / 98 | 119 / 128 / 92 / 87 | 124 / 119 / 91 / 98 | 115 / 119 / 93 / 83 |
| Whole 256K int8 KV in VRAM (probe) | 21,326 MiB, 8,654 slots, 22.3 GiB RAM | — | 18,578 MiB, 10,240 slots, 18.0 GiB RAM | 19,598 MiB, 10,240 slots, 18.0 GiB RAM |
| Correctness and tool-call gate | 36/36 fences, 6/6 parallel, 6/6 stream, tools 31/32, parser failures 0 | 36/36 fences, 6/6 parallel, 4/6 stream, tools 30/32, parser failures 0 | 36/36 fences, 5/6 parallel, 6/6 stream, tools 29/32, parser failures 0 | 36/36 fences, 6/6 parallel, 6/6 stream, tools 32/32, parser failures 0 |
| SWE-bench strict passes | 5/6 | not run | 6/6 | not run |
| SWE-bench total minutes | 35.7 | — | 52.5 | — |
| Strict passes per hour | 8.4 | — | 6.9 | — |
| Generated tokens (reasoning) | 196,794 (163,086) | — | 238,718 (199,961) | — |
| Agent decode tok/s | 131.5 | — | 119.1 | — |
| Tool calls / invalid | 266 / 2 | — | 268 / 0 | — |
| Shell refusals | 0 | — | 0 | — |
| Prompt tokens from prefix cache % | 98.5 | — | 97.9 | — |
| GPU energy per strict pass (Wh) | 17.3 | — | 19.6 | — |


| Task | Stock IQ4_XS | IQ4_XS + selective BF16 | GSQ-RCO IQ3_XXS | GSQ-RCO IQ3_S |
| --- | --- | --- | --- | --- |
| psf__requests-1142 | Pass · 189 s | — | Pass · 263 s | — |
| psf__requests-5414 | Pass · 160 s | — | Pass · 395 s | — |
| pytest-dev__pytest-10081 | Pass · 289 s | — | Pass · 338 s | — |
| pytest-dev__pytest-6202 | Pass · 616 s | — | Pass · 474 s | — |
| sphinx-doc__sphinx-10323 | Fail · 19 s | — | Pass · 899 s | — |
| sphinx-doc__sphinx-10449 | Pass · 871 s | — | Pass · 780 s | — |


**Drafting A/B, production IQ4_XS (2026-12-09).** The unchanged production qwen4-256k configuration (no STRATA_BF16_TC, unlike the identical-settings runs above); only the MTP drafting depth and prompt lookup vary. Two passes in opposite order; medians of both. Agent replay: 6 OpenCode-like turns (~3K-token tool results, 15.3K final prompt), median per-turn decode. Every run: 12/12 valid agent tool calls, tool test 16/16 acceptable, no swap, 175 W.

| Configuration | Decode 4.3K / 29K / 106K / 213K | Draft acceptance 4.3K / 29K / 106K / 213K | Agent replay tok/s (pass 1 / 2) | Agent acceptance | J/token at 106K |
| --- | --- | --- | --- | --- | --- |
| MTP depth 3, prompt lookup on (production) | 137.2 / 128.4 / 101.8 / 101.2 | 0.58 / 0.61 / 0.43 / 0.45 | 171.8 / 172.2 | 0.82 | 1.67 |
| MTP depth 3, prompt lookup off | 136.5 / 130.6 / 97.7 / 91.8 | 0.58 / 0.61 / 0.40 / 0.38 | 171.6 / 171.7 | 0.84 | 1.74 |
| MTP depth 2, prompt lookup on | 139.9 / 129.4 / 110.6 / 109.5 | 0.70 / 0.66 / 0.53 / 0.54 | 160.0 / 159.9 | 0.85 | 1.54 |
| MTP depth 2, prompt lookup off | 147.9 / 133.2 / 112.3 / 108.7 | 0.73 / 0.70 / 0.55 / 0.54 | 160.5 / 160.8 | 0.88 | 1.52 |


**Finding.** The desktop's GSQ advantage did not transfer to Turing. On the 2080 Ti stock IQ4_XS already keeps all 10,240 experts in VRAM, so GSQ's smaller experts buy no extra residency, and its IQ-quant expert kernels decode 4–12 % slower at every measured depth. In the coding subset GSQ IQ3_XXS passed 6/6 against IQ4_XS's 5/6 (IQ4_XS lost sphinx-10323 after 19 s by writing a hallucinated read_file call as text), but it needed 52.5 instead of 35.7 minutes, completed 6.9 rather than 8.4 strict passes per hour and used more GPU energy per pass; on the five tasks both solved the times were 37.5 vs 35.4 minutes. The freed VRAM was real but not productive here: the whole 256K INT8 KV fits beside every expert and cuts PCIe reads and about 3 GB of host RAM, yet decode at 106K and 213K did not improve, because the sparse attention reads only selected cells; larger prefill chunks raised prefill 26–31 % but displaced experts and lowered decode. Depth 3 with prompt lookup did not beat depth 2 without it on these fresh long prompts for any model; the drafting A/B below separates the two settings on the production configuration: drafting depth is the larger effect (depth 3 is +7 % on the agent replay and 8–16 % slower at 106K–213K), prompt lookup only helps depth 3 at long context, and no alternative met the promotion rule (≥ +3 % agent replay in both passes without a long-context loss), so production keeps depth 3 with prompt lookup. IQ3_S fits entirely in VRAM with a middle-ground KLD (0.093) and a perfect tool gate, but is no faster. One run per configuration on six tasks cannot establish general superiority; the single strict-pass difference is a tool-format slip, not a measured capability gap.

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


### qwen4-gsq3xxs-desktop

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L37) | Pass / Pass | 189.7 | 27 / 0 | 29,428 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L38) | Pass / Pass | 173.0 | 38 / 0 | 31,518 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L39) | Pass / Pass | 179.3 | 42 / 0 | 26,243 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L40) | Pass / Pass | 289.6 | 75 / 0 | 48,365 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L41) | Pass / Pass | 404.2 | 73 / 2 | 44,442 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L42) | Pass / Pass | 449.3 | 56 / 0 | 65,201 | No | 0 |


### qwen4-q4kxl-0177-desktop

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L43) | Pass / Pass | 165.7 | 36 / 0 | 29,979 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L44) | Pass / Pass | 419.7 | 45 / 0 | 54,580 | No | 0 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L45) | Pass / Pass | 178.8 | 29 / 0 | 28,295 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L46) | Pass / Pass | 595.1 | 66 / 0 | 42,742 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L47) | Pass / Pass | 694.2 | 82 / 0 | 81,797 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L48) | Pass / Pass | 500.5 | 61 / 0 | 41,310 | No | 3 |


### srv-iq4xs-id

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L49) | Pass / Pass | 189.4 | 34 / 0 | 21,181 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L50) | Pass / Pass | 160.3 | 25 / 0 | 16,717 | No | 1 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L51) | Pass / Pass | 289.2 | 36 / 0 | 25,183 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L52) | Pass / Pass | 615.7 | 105 / 0 | 53,669 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L53) | Fail / Fail | 19.2 | 4 / 0 | 563 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L54) | Pass / Pass | 871.1 | 62 / 0 | 79,481 | No | 0 |


### srv-gsq3xxs-id

| Task | Grader / strict | Seconds | Calls / errors | Tokens | Timeout | Existing test lines removed or replaced |
| --- | --- | --- | --- | --- | --- | --- |
| [psf__requests-1142](../bench/qwen4/results/release/coding.jsonl#L55) | Pass / Pass | 262.7 | 25 / 0 | 19,313 | No | 0 |
| [psf__requests-5414](../bench/qwen4/results/release/coding.jsonl#L56) | Pass / Pass | 394.8 | 52 / 0 | 38,614 | No | 1 |
| [pytest-dev__pytest-10081](../bench/qwen4/results/release/coding.jsonl#L57) | Pass / Pass | 338.4 | 36 / 0 | 31,050 | No | 0 |
| [pytest-dev__pytest-6202](../bench/qwen4/results/release/coding.jsonl#L58) | Pass / Pass | 474.1 | 49 / 0 | 33,150 | No | 0 |
| [sphinx-doc__sphinx-10323](../bench/qwen4/results/release/coding.jsonl#L59) | Pass / Pass | 899.0 | 56 / 0 | 49,701 | No | 0 |
| [sphinx-doc__sphinx-10449](../bench/qwen4/results/release/coding.jsonl#L60) | Pass / Pass | 780.4 | 50 / 0 | 66,890 | No | 0 |
