# Desktop llama.cpp CUDA baseline

**Historical benchmark.** llama-bench fixed token workloads. Depth is the pre-populated llama-bench KV, while prefill processes a further 4,096 tokens. Figures are separate from API prompt measurements.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Unsloth UD-Q4_K_XL
- **Routed experts** Q4_K/Q5_K with CPU placement on layers 16–39
- **Dense weights** Stock Q8_0

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [llamabench-desktop](../../bench/qwen4/results/llamacpp_desk_q4kxl.md) | llama.cpp b12977 Â· `1579b0254` Â· â€” ctx Â· f16 KV Â· 0 MTP Â· IQ4_NL RAM/CPU | â€” | â€” / â€” | â€” / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [llamabench-desktop](../../bench/qwen4/results/llamacpp_desk_q4kxl.md) | 0 | 2,710.5 | 62.08 | â€” | â€” | â€” | â€” |
| [llamabench-desktop](../../bench/qwen4/results/llamacpp_desk_q4kxl.md) | 32,768 | 2,700.0 | 59.69 | â€” | â€” | â€” | â€” |
| [llamabench-desktop](../../bench/qwen4/results/llamacpp_desk_q4kxl.md) | 65,536 | 2,623.8 | 58.11 | â€” | â€” | â€” | â€” |
