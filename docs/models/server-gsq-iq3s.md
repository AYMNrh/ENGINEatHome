# Server GSQ-RCO IQ3_S + IQ4_NL Engram

**Measured 2026-12-09; not adopted.** Fits entirely in VRAM: all 10,240 experts in 16.9 GB, or 19.6 GB with the whole 256K INT8 KV. Runtime KLD 0.0929 (88.1 % top-1, 16 chunks) sits between IQ3_XXS (0.119) and IQ4_XS (0.057); the tool-call gate scored 32/32. With identical settings it decoded 7-12 % slower than IQ4_XS at every depth, so no SWE-bench run was made and no profile was kept. Ledger: bench/qwen4/server/gsq2/LEDGER.md.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** ISTA-DASLab GSQ-RCO IQ3_S
- **Routed experts** GSQ mixed IQ1_M to IQ3_S (mostly IQ3_S), RCO-searched per layer
- **Dense weights** Published GSQ allocation, kept exactly; dense pack identical to IQ3_XXS

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · `5ad37d06` | [`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L42) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.58 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L42) | 4,253 | 1,566.5 | 128.65 | 2.715 | 16,974 | 0.2 | Pass |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L43) | 4,253 | 1,576.2 | 120.49 | 2.698 | 16,974 | 0.0 | Pass |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L44) | 29,360 | 1,927.1 | 117.25 | 15.236 | 16,974 | 0.0 | Pass |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L45) | 29,360 | 1,921.6 | 113.03 | 15.279 | 16,974 | 0.0 | Pass |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L46) | 105,843 | 1,892.9 | 104.13 | 55.916 | 16,974 | 0.0 | Pass |
| [P2-iq3s-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L47) | 211,907 | 1,768.4 | 100.87 | 119.831 | 16,974 | 0.1 | Pass |
