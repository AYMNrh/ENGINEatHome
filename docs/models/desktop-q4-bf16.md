# Desktop Q4_K_XL + BF16 dense

**Historical benchmark; checkpoint removed 2026-12-09.** The successful RAM run used resident experts, a 2,048-token prefill chunk and 512 MiB VRAM reserve. The direct run used a 4,096-token chunk and 1,024 MiB reserve. The earlier zero-copy launch failed; the surviving desktop benchmark uses a full converted trunk. Both converted variants (full and zero-copy) and the IQ4_XS + BF16 desktop pack were deleted on 2026-12-09 (unused by any profile); the recipe rebuilds them from the listed checkpoints.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Custom Q4_K_XL plus BF16
- **Routed experts** Original Q4_K_XL mixture
- **Dense weights** Selected BF16 projections

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../mixed-precision.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E9d-q4bf16-eiq4nl-direct --root "$LAB_ROOT" --output E9d-q4bf16-eiq4nl-direct.runtime.json
python -m bench.qwen4.recipes.prepare_strata E9f-q4bf16-eiq4nl-resident --root "$LAB_ROOT" --output E9f-q4bf16-eiq4nl-resident.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [q4bf16-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.040822 | 92.181 | 5.970308 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E9d-q4bf16-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L43) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL read-only SSD | 37 | 2,795 / 87.7 | 49.97 / 89.7 | 26.98 / 0.19 GiB run | 0 MiB page-outs |
| [E9f-q4bf16-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L49) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 78 | 3,073 / 88.2 | 56.25 / 97.4 | 40.18 / 0.15 GiB run | 0 MiB page-outs |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E9d-q4bf16-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L43) | 4,255 | 3,566.1 | 154.24 | 1.193 | 14,975 | 121.8 | Pass |
| [E9d-q4bf16-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L44) | 29,357 | 4,882.0 | 160.48 | 6.013 | 14,975 | 460.6 | Pass |
| [E9f-q4bf16-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L49) | 4,256 | 3,031.0 | 103.34 | 1.404 | 15,444 | 11.7 | Pass |
| [E9f-q4bf16-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L50) | 29,358 | 3,595.7 | 150.42 | 8.165 | 15,444 | 31.0 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E9d-q4bf16-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L45) | tools | 6/8 exact, 8 acceptable |
| [E9f-q4bf16-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L51) | tools | 5/8 exact, 6 acceptable |
