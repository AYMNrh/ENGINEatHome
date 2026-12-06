# Inkling 2 Mini Balanced

**Available alternative.** Shares the original weight file and runtime with Maximum. The original qualification used Q8_0 KV and 204,800 configured tokens.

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
| [inkling-balanced-qualification](../../docs/inkling-turing-20261122.md) | llama.cpp fork (binary reports e4a7ea6) Â· `7d3e5b1` Â· 204,800 ctx Â· q8_0 KV Â· 0 MTP Â· None | â€” | â€” / â€” | â€” / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [inkling-balanced-qualification](../../docs/inkling-turing-20261122.md) | 127,671 | 766.7 | 35.80 | 167.900 | 20,570 | â€” | 3/3 follow-ups; 7/7 hidden tests |
| [inkling-balanced-qualification](../../docs/inkling-turing-20261122.md) | 185,099 | 652.5 | 30.50 | 285.700 | 20,572 | â€” | 3/3 follow-ups; 7/7 hidden tests |
