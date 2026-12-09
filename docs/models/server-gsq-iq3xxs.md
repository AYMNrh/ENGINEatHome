# Server GSQ-RCO IQ3_XXS + IQ4_NL Engram

**Measured 2026-12-09; not adopted.** On the 2080 Ti all 10,240 experts fit in 15.9 GB of VRAM (IQ4_XS: 21.3 GB). With identical settings it decoded 4-11 % slower than stock IQ4_XS at 4.3K-213K. It completed the six-task SWE-bench subset 6/6 (IQ4_XS 5/6, one hallucinated tool call) but took 52.5 instead of 35.7 minutes and more energy per strict pass. Keeping the whole 256K INT8 KV in VRAM (18.6 GB) cut PCIe traffic and about 3 GB of RAM without improving decode. One run per configuration. Ledger: bench/qwen4/server/gsq2/LEDGER.md.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** ISTA-DASLab GSQ-RCO IQ3_XXS
- **Routed experts** GSQ mixed IQ1_M to IQ3_S, RCO-searched per layer
- **Dense weights** Published GSQ allocation, kept exactly

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · `57c1c9fe` | [`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [gsq-iq3xxs-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.120188 | 87.071 | 5.986688 |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| srv-gsq3xxs-id | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) | 6/6 | 52.5 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
