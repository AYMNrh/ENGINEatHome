# Desktop custom Q6 + BF16 maximum context

**Recommended long-context alternative.** Validated with 1,020,043 prompt tokens and strict retrieval. 366 s first-token latency at that depth. KV streaming and a dedicated desktop are part of the measured setup.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Custom Q6_K experts plus BF16 dense
- **Routed experts** Q6_K
- **Dense weights** BF16 selected projections

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf) | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../mixed-precision.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E5b-0174-mixq6-e8-q4kv-1m --root "$LAB_ROOT" --output E5b-0174-mixq6-e8-q4kv-1m.runtime.json
python -m bench.qwen4.recipes.prepare_strata E5c-0174-mixq6-e8-q4kv-true1m --root "$LAB_ROOT" --output E5c-0174-mixq6-e8-q4kv-true1m.runtime.json
```

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E5b-0174-mixq6-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L35) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 1,048,576 ctx Â· q4_0 KV Â· 2 MTP Â· Q8_0 read-only SSD | â€” | â€” / â€” | 54.25 / 92.3 | â€” | â€” |
| [E5c-0174-mixq6-e8-q4kv-true1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L36) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 1,048,576 ctx Â· q4_0 KV Â· 2 MTP Â· Q8_0 read-only SSD | â€” | â€” / â€” | 54.56 / 92.2 | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E5b-0174-mixq6-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L35) | 846,782 | 3,035.6 | 82.85 | 278.952 | 14,559 | 14355.8 | Pass |
| [E5c-0174-mixq6-e8-q4kv-true1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L36) | 1,020,043 | 2,789.6 | 83.06 | 365.653 | 14,573 | 60902.9 | Pass |
