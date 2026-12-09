# Qwen3.8 27B DSpine b16 drafter

**Historical benchmark; checkpoint removed 2026-12-09.** Tencent DSpine block-16 drafter, run with the Huihui Qwen3.8-27B abliterated GSQ-RCO IQ3_S MTP target under WSL on a community llama.cpp port (2026-11-09): with the draft limited to three tokens it decoded 95.8 vs 79.8 tok/s for MTP3 on a near-filled 8K probe (+20.0 %, one probe per profile). Unused since the Qwen3.8 / Swift profiles were retired.

- **Architecture** DSpine drafter for Qwen3.8 27B: five layers, block 16, 8,192-token draft window
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Q4_K_M community GGUF
- **Routed experts** Drafter (no routed experts)
- **Dense weights** Q4_K_M

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [aj9o9/Qwen3.8-27B-DSpine-b16-GGUF](https://huggingface.co/aj9o9/Qwen3.8-27B-DSpine-b16-GGUF) · `62e92414e114702e792ea7a4c37eba57b25bac8b` | [`Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf`](https://huggingface.co/aj9o9/Qwen3.8-27B-DSpine-b16-GGUF/blob/62e92414e114702e792ea7a4c37eba57b25bac8b/Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf) | `0c6c984ac18611288d7b8f497bc347c4921e8231b1b6abf28650481eaf35ff55` |


## Reproduction

[Commands and benchmark conditions](../dspine-results.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.
