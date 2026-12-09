# Model cards

Every card lists the pinned upstream file (repository, revision, size, SHA256), the measurements, and the known issues.
Status labels: **recommended**, **alternative**, **experimental**, **rejected**, **historical** (checkpoint removed or
superseded). No weights are included in this kit.

| Card | Status | Machine | One-line verdict |
|---|---|---|---|
| [GSQ-RCO IQ3_XXS](gsq-rco-iq3xxs.md) | recommended (16 GB); rejected (22 GB Turing) | desktop | fastest agentic coding on 16 GB; 2.9x Q4_K_XL's KLD |
| [UD-IQ4_XS](ud-iq4xs.md) | recommended (22 GB) | server | all experts resident; best server speed and energy |
| [UD-Q4_K_XL](ud-q4kxl.md) | alternative | desktop | higher fidelity, about 25 % slower than GSQ on 16 GB |
| [Custom Q6_K + BF16 dense](custom-q6-bf16.md) | alternative (max fidelity, 1M) | desktop | best KLD measured (0.0236); slowest; dedicated machine |
| [GSQ-RCO IQ3_S](gsq-rco-iq3s.md) | experimental, not adopted | server | fits fully in VRAM, perfect tool suite, 7-12 % slower |
| [Selective / full BF16 (server)](selective-bf16.md) | experimental, not adopted | server | small KLD gain; costs residency or speed on Turing |
| [Basalt NVFP4](basalt-nvfp4.md) | historical; rejected for agents | desktop | fastest decode; lowest fidelity; 1/10 valid replay tool calls |
| [llama.cpp baselines](llama-cpp-baseline.md) | historical | both | dense-masked QSA; Strata 1.5-2.8x faster |
| [Swift 1.5 / Inkling 2 Mini](historical-swift-inkling.md) | historical | server | previous production models; Qwen4 3-4x faster |
| [UD-Q8_K_XL reference](q8kxl-reference.md) | reference | desktop | KLD reference; not servable here |

The six-task coding results are a small frozen subset of SWE-bench Verified with one attempt per task. They are not a
SWE-bench score. Controlled comparisons and historical runs are kept separate in
[../benchmarks/LEADERBOARD.md](../benchmarks/LEADERBOARD.md).
