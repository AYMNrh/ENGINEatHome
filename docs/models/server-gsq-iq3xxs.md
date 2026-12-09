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


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L13) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.06 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L13) | 4,252 | 1,559.2 | 126.95 | 2.727 | 15,952 | 0.0 | Pass |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L14) | 4,252 | 1,566.5 | 132.90 | 2.714 | 15,952 | 23.6 | Pass |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L15) | 29,359 | 1,917.7 | 122.89 | 15.309 | 15,952 | 11.9 | Pass |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L16) | 29,359 | 1,912.4 | 119.46 | 15.352 | 15,952 | 0.1 | Pass |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L17) | 105,842 | 1,884.4 | 100.41 | 56.166 | 15,952 | 0.2 | Pass |
| [P2-xxs-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L18) | 211,906 | 1,766.1 | 101.48 | 119.985 | 15,952 | 0.8 | Pass |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| srv-gsq3xxs-id | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) | 6/6 | 52.5 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
