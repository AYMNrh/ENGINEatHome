# Swift 1.5 Qwen3.8 27B

**Retired historical baseline.** Removed on 2026-12-04. The checkpoint URL and hash are historical provenance.

- **Architecture** Qwen3.8, 27B
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** GSQ-RCO IQ3_S MTP GGUF
- **Routed experts** Dense model
- **Dense weights** GSQ-RCO IQ3_S mixture

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF) Â· `d74895bbe5db4bec1e0024e7cc87d59c02d7631a` | [`Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/blob/d74895bbe5db4bec1e0024e7cc87d59c02d7631a/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf) | `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5` |


## Reproduction

[Commands and benchmark conditions](../removed-models-20261115.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L1) | llama.cpp b12519 Â· `98d67c8d536dc584897c4adb2510509796517222` Â· 262,144 ctx Â· q4_0 KV Â· 3 MTP Â· None | â€” | â€” / â€” | 5.08 / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L1) | 4,278 | 515.5 | 36.68 | 8.299 | 19,672 | 11.6 | Pass |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L2) | 29,672 | 453.1 | 27.83 | 65.480 | 19,672 | 2.0 | Pass |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L3) | 106,538 | 305.1 | 21.56 | 349.156 | 19,672 | 7.0 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L4) | tools | 5/8 exact, 6 acceptable |
| [base-swift](../../bench/qwen4/results/baselines.jsonl#L5) | agent | 54.9 tok/s median, 8/8 valid turns |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| swift-server | llama.cpp b12519 | 6/6 | 99.2 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
