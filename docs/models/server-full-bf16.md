# Server IQ4_XS + full BF16 dense

**Experimental.** B4 fits with 4.36 GiB of pinned expert complement. Early native-dense launch attempts failed. The corrected configuration creates Q8_0 verification copies and uses the FP16 tensor-core prefill path on SM75.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** Custom IQ4_XS plus BF16
- **Routed experts** IQ4_XS, original trunk
- **Dense weights** 300 replacements in the source GGUF, covering selected attention, GDN, shared and HC tensors

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../mixed-precision.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata B4-iq4xs-all-bf16 --root "$LAB_ROOT" --output B4-iq4xs-all-bf16.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [iq4xs-bf16d-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.048911 | 91.777 | 5.979207 |


## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [B4-iq4xs-all-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L9) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) Â· `119f81f2e` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | 111 | 8,491 / 99 | 24.20 / â€” | 21.51 / 18.25 MiB requests | 2.67 / 0.71 MiB swap in/out |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [B4-iq4xs-all-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L9) | 4,257 | 1,827.2 | 95.36 | 2.330 | 21,504 | 4.1 | Pass |
| [B4-iq4xs-all-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L10) | 29,364 | 1,987.8 | 103.50 | 14.772 | 21,504 | 1.8 | Pass |
| [B4-iq4xs-all-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L11) | 105,847 | 1,917.3 | 87.59 | 55.206 | 21,504 | 16.7 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [B4-iq4xs-all-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L12) | tools | 5/8 exact, 5 acceptable |
