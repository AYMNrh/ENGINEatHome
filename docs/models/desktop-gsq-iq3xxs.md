# Desktop Qwen4 GSQ-RCO IQ3_XXS + Q8_0 Engram

**Desktop default coding profile since 2026-12-09 (gsq-fast); best measured coding productivity.** Numerical fidelity and measured coding capability diverged: this checkpoint has about 2.9x the KLD of Q4_K_XL with the same Q8_0 Engram (0.118 vs 0.041; 87.0% vs 92.5% top-1), yet in the controlled six-task SWE-bench comparison it passed 6/6 strict, like Q4_K_XL, in 28.1 minutes instead of 42.6, with fewer generated tokens and about 5 GiB less engine RAM. Six tasks and one run per configuration do not establish general superiority, and KLD remains the better measure of output fidelity. Profile `gsq-fast` (bench/qwen4/desktop/maxq/serve_profile.sh): Strata 0.1.77, shard 1 of the GSQ file, the official 2026-12-07 MTP iq4_nl pack at depth 2, the Unsloth Q8_0 Engram read directly from the SSD (same tensor and PLE metadata as the GSQ shard 2), INT8 KV, 262,144 tokens and prompt lookup disabled. Ledger: bench/qwen4/gsq/LEDGER.md.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** ISTA-DASLab GSQ-RCO IQ3_XXS
- **Routed experts** GSQ mixed IQ1_M to IQ3_S, RCO-searched per layer
- **Dense weights** Published GSQ allocation, kept exactly (format check: 911/911 types)

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · `57c1c9fe` | [`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [gsq-iq3xxs-e8](../../bench/qwen4/results/release/quality.json) | 0.118032 | 87.047 | 5.984729 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [SWE-gsq3xxs-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L1) | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) · `84b1e8307f54` · 262,144 ctx · int8 KV · 2 MTP · Q8_0 read-only SSD | — | — / — | 51.09 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [SWE-gsq3xxs-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L1) | 4,252 | 4,635.5 | 288.47 | 0.917 | 14,069 | 111.6 | Pass |
| [SWE-gsq3xxs-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L2) | 29,354 | 6,512.9 | 271.42 | 4.507 | 14,069 | 442.8 | Pass |
| [SWE-gsq3xxs-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L3) | 29,354 | 6,454.4 | 270.43 | 4.548 | 14,069 | 13.8 | Pass |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| qwen4-gsq3xxs-desktop | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) | 6/6 | 28.1 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
