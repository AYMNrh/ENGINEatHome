# Inkling 2 Mini Maximum

**Available alternative.** The 262,144-token profile has 242,134 populated tokens in the historical qualification. The agent sweep had one passing patch that timed out.

- **Architecture** Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** Unsloth UD-IQ3_XXS
- **Routed experts** IQ3_XXS mixture
- **Dense weights** Stock GGUF

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) Â· `8078d149286eec7193795413b9e0643da6d11fa1` | [`Inkling-2-Mini-UD-IQ3_XXS.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf) | `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` |


## Reproduction

[Commands and benchmark conditions](../inkling-turing-20261122.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [inkling-maximum-qualification](../../docs/inkling-turing-20261122.md) | llama.cpp fork (binary reports e4a7ea6) Â· `7d3e5b1` Â· 262,144 ctx Â· q8_0 KV Â· 0 MTP Â· None | â€” | â€” / â€” | â€” / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [inkling-maximum-qualification](../../docs/inkling-turing-20261122.md) | 126,908 | 583.7 | 36.30 | 220.300 | 19,852 | â€” | 3/3 follow-ups; 7/7 hidden tests |
| [inkling-maximum-qualification](../../docs/inkling-turing-20261122.md) | 242,134 | 437.3 | 26.80 | 556.100 | 19,846 | â€” | 3/3 follow-ups; 7/7 hidden tests |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| inkling-max-server | llama.cpp fork (binary reports e4a7ea6) | 5/6 | 96.4 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
