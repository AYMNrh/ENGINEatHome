# Inkling 2 Mini GSQ 256K

**Historical benchmark; checkpoint removed, profile retired 2026-12-09.** The 256K capture uses microbatch 1,024 and no speculation. The cold/cached depth sweep is a separate workload. The checkpoint is no longer on the server, so the gateway profile was removed on 2026-12-09 and the profile generator refuses to rebuild it; the measurements remain as a historical record.

- **Architecture** Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** GSQ-RCO IQ3_S
- **Routed experts** GSQ-RCO checkpoint blend
- **Dense weights** Stock GSQ GGUF

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · `f0da1097633dd7c2f5733e4077cff861be122245` | [`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf) | `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [gsq-256k-ub1024](../../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L1) | llama.cpp b12843 · `918fe46` · 262,144 ctx · q8_0 KV · 0 MTP · None | — | — / — | — / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [gsq-256k-ub1024](../../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L1) | 44,946 | 834.0 | 43.00 | 53.900 | — | — | — |
| [gsq-256k-ub1024](../../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L2) | 119,854 | 537.0 | 31.10 | 223.100 | — | — | — |
| [gsq-256k-ub1024](../../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L3) | 179,762 | 415.0 | 24.80 | 433.300 | — | — | — |
| [gsq-256k-ub1024](../../research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl#L4) | 224,781 | 355.0 | 21.40 | 634.000 | — | — | — |
