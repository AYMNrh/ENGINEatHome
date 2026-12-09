# Model catalog

[Leaderboard](../leaderboard.md) · [Reproduction](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json)

| Configuration | Status | Hardware |
| --- | --- | --- |
| [Server Qwen4 UD-IQ4_XS](server-iq4xs.md) | Qualified production weights | RTX 2080 Ti 22 GB |
| [Server Qwen4 256K INT8 KV](server-256k.md) | Server production (gateway default) | RTX 2080 Ti 22 GB |
| [Server IQ4_XS + selective BF16](server-selective-bf16.md) | Experimental | RTX 2080 Ti 22 GB |
| [Server IQ4_XS + full BF16 dense](server-full-bf16.md) | Experimental | RTX 2080 Ti 22 GB |
| [Server Qwen4 1M Q4 KV](server-1m.md) | Experimental validated long-context profile | RTX 2080 Ti 22 GB |
| [Inkling 2 Mini Balanced](inkling-balanced.md) | Available alternative | RTX 2080 Ti 22 GB |
| [Inkling 2 Mini Maximum](inkling-maximum.md) | Available alternative | RTX 2080 Ti 22 GB |
| [Inkling 2 Mini GSQ 256K](inkling-gsq.md) | Historical benchmark; checkpoint removed, profile retired 2026-12-09 | RTX 2080 Ti 22 GB |
| [Inkling 2 Mini OBLITERATED](inkling-obliterated.md) | Available experimental profile | RTX 2080 Ti 22 GB |
| [Qwen3.8 27B OBLITERATED](qwen38-obliterated.md) | Historical benchmark and optional profile | RTX 2080 Ti 22 GB |
| [Swift 1.5 Qwen3.8 27B](swift.md) | Retired historical baseline | RTX 2080 Ti 22 GB |
| [Ternary Bonsai 2 27B PQ2_0](bonsai2-pq2.md) | Historical benchmark; checkpoint removed | RTX 5070 Ti 16 GB |
| [Ternary Bonsai 2 27B Uncensored Heretic PTQ1_0](bonsai2-heretic-ptq1.md) | Not benchmarked; checkpoint removed 2026-12-09 | RTX 5070 Ti 16 GB |
| [Qwen3.8 27B DSpine b16 drafter](dspine-drafter.md) | Historical benchmark; checkpoint removed 2026-12-09 | RTX 5070 Ti 16 GB |
| [Ornith 1.5 9B DFlash drafter](ornith-dflash.md) | Historical benchmark; checkpoint removed 2026-12-09 | RTX 5070 Ti 16 GB |
| [EAGLE-3 Qwen3.5 9B head](eagle3-qwen35-9b.md) | Historical benchmark; checkpoint removed 2026-12-09 | RTX 5070 Ti 16 GB |
| [Desktop Qwen4 UD-Q4_K_XL](desktop-q4kxl.md) | Previous desktop default (until 2026-12-09); rollback launcher | RTX 5070 Ti 16 GB |
| [Desktop Qwen4 GSQ-RCO IQ3_XXS + Q8_0 Engram](desktop-gsq-iq3xxs.md) | Desktop default coding profile since 2026-12-09 (gsq-fast); best measured coding productivity | RTX 5070 Ti 16 GB |
| [Server GSQ-RCO IQ3_XXS + IQ4_NL Engram](server-gsq-iq3xxs.md) | Measured 2026-12-09; not adopted | RTX 2080 Ti 22 GB |
| [Server GSQ-RCO IQ3_S + IQ4_NL Engram](server-gsq-iq3s.md) | Measured 2026-12-09; not adopted | RTX 2080 Ti 22 GB |
| [Desktop Q4_K_XL + Q8_0 Engram](desktop-q4-q8.md) | Higher-fidelity general-purpose desktop alternative (q4kxl-0177) | RTX 5070 Ti 16 GB |
| [Desktop custom Q6_K + BF16 + Q8_0 Engram](desktop-mixq6.md) | Highest measured numerical fidelity (max-intelligence) | RTX 5070 Ti 16 GB |
| [Desktop custom Q6 + BF16 maximum context](desktop-mixq6-1m.md) | Recommended long-context alternative | RTX 5070 Ti 16 GB |
| [Desktop custom Q6 + BF16 + IQ4_NL Engram](desktop-mixq6-iq4.md) | Experimental; RAM variant blocked | RTX 5070 Ti 16 GB |
| [Desktop Q4_K_XL + BF16 dense](desktop-q4-bf16.md) | Historical benchmark; checkpoint removed 2026-12-09 | RTX 5070 Ti 16 GB |
| [Desktop Qwen4 UD-Q6_K_XL](desktop-q6kxl.md) | Historical benchmark; converted trunk removed | RTX 5070 Ti 16 GB |
| [Qwen4 Q8_0 quality control](q80.md) | Historical quality reference | RTX 5070 Ti 16 GB |
| [Qwen4 UD-Q8_K_XL logit reference](q8kxl.md) | Quality reference | RTX 5070 Ti 16 GB |
| [Desktop Basalt NVFP4 + MTP](basalt-mtp.md) | Historical benchmark; checkpoint removed | RTX 5070 Ti 16 GB |
| [Desktop Basalt NVFP4 + DFlash2](basalt-dflash2.md) | Historical benchmark; checkpoint removed | RTX 5070 Ti 16 GB |
| [Desktop Strata on WSL2](desktop-wsl.md) | Superseded by native Windows | RTX 5070 Ti 16 GB |
| [Desktop llama.cpp CUDA baseline](desktop-llama.md) | Historical benchmark | RTX 5070 Ti 16 GB |
| [Server llama.cpp Qwen4 baseline](server-llama.md) | Historical benchmark | RTX 2080 Ti 22 GB |
