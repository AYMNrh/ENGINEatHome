# Inkling 2 Mini OBLITERATED

**Available experimental profile.** The gateway supplies the chat template from stock Inkling. Its template used reasoning effort none for this replay; speed and tool behavior can differ from fully disabled thinking.

- **Architecture** Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** v2e IQ4_NL
- **Routed experts** IQ4_NL checkpoint blend
- **Dense weights** Stock v2e GGUF

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [OBLITERATUS/Inkling-2-Mini-OBLITERATED](https://huggingface.co/OBLITERATUS/Inkling-2-Mini-OBLITERATED) Â· `c36a0ec6815b53feb95be185bdab6fac0241bcc0` | [`Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf`](https://huggingface.co/OBLITERATUS/Inkling-2-Mini-OBLITERATED/blob/c36a0ec6815b53feb95be185bdab6fac0241bcc0/Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf) | `94bc6170c525c67a679c49b01c596b3474ed2ebb1f70c0d74cf7ae84` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L6) | llama.cpp b12843 Â· `918fe46` Â· 262,144 ctx Â· q4_0 KV Â· 0 MTP Â· None | â€” | â€” / â€” | 10.09 / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L6) | â€” | â€” | â€” | 8.422 | 19,674 | 1.1 | First capture was served by the preceding model; replaced by the second run. |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L7) | â€” | â€” | â€” | 65.923 | 19,674 | 6.4 | First capture was served by the preceding model; replaced by the second run. |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L8) | â€” | â€” | â€” | 350.101 | 19,674 | 25.1 | First capture was served by the preceding model; replaced by the second run. |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L11) | 4,215 | 1,112.3 | 52.46 | 3.790 | 19,874 | 0.2 | Miss |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L12) | 30,940 | 914.5 | 47.01 | 33.834 | 19,876 | 0.8 | Miss |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L13) | 117,773 | 532.8 | 34.11 | 221.065 | 19,876 | 4.5 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L14) | tools | 2/8 exact, 2 acceptable |
| [base-inkling-obliterated](../../bench/qwen4/results/baselines.jsonl#L15) | agent | 61.4 tok/s median, 8/8 valid turns |
