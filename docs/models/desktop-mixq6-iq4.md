# Desktop custom Q6 + BF16 + IQ4_NL Engram

**Experimental; RAM variant blocked.** The SSD variant completed. The RAM variant hit the Windows watchdog twice, including 99.7 GiB committed and 1.85 GiB available. No timed RAM depth is valid.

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
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../mixed-precision.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E9e-mixq6-eiq4nl-direct --root "$LAB_ROOT" --output E9e-mixq6-eiq4nl-direct.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [mixq6-bf16-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.029648 | 93.339 | 5.957919 |


## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E9e-mixq6-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L46) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL read-only SSD | 41 | 2,392 / 88.5 | 55.33 / 95 | 31.31 / 0.35 GiB run | 0 MiB page-outs |
| [E9g-mixq6-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L52) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | 50 | 2,356 / â€” | 61.20 / 99.7 | 70.83 / 0.32 GiB run | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E9e-mixq6-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L46) | 4,254 | 3,363.5 | 110.30 | 1.265 | 15,363 | 637.6 | Pass |
| [E9e-mixq6-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L47) | 29,356 | 4,777.2 | 100.30 | 6.145 | 15,364 | 626.0 | Pass |
| [E9g-mixq6-eiq4nl-resident](../../bench/qwen4/results/release/strata-desktop.jsonl#L52) | â€” | â€” | â€” | 10.654 | 15,404 | 2955.7 | Incomplete request or unverified prompt depth. |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E9e-mixq6-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L48) | tools | 5/8 exact, 7 acceptable |
