# Desktop custom Q6_K + BF16 + Q8_0 Engram

**Recommended maximum-fidelity alternative.** Best measured practical distribution fidelity. The 512 MiB VRAM reserve assumes a dedicated GPU. The Q8_0 Engram is read-only SSD backed.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Custom GGUF from UD-Q6_K_XL and UD-Q8_K_XL
- **Routed experts** Q6_K (original routed experts)
- **Dense weights** BF16 selected projections; other Q6 base tensors unchanged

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
python -m bench.qwen4.recipes.prepare_strata E6a-0174-mixq6bf16d-e8 --root "$LAB_ROOT" --output E6a-0174-mixq6bf16d-e8.runtime.json
python -m bench.qwen4.recipes.prepare_strata E6b-0174-mixq6-reserve512 --root "$LAB_ROOT" --output E6b-0174-mixq6-reserve512.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [mix-q6e-bf16d-e8](../../bench/qwen4/results/release/quality.json) | 0.023606 | 94.332 | 5.938201 |


## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L30) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· Q8_0 read-only SSD | 25 | 2,257 / â€” | 49.11 / 89.0 | â€” | â€” |
| [E6b-0174-mixq6-reserve512](../../bench/qwen4/results/release/strata-desktop.jsonl#L38) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· Q8_0 read-only SSD | â€” | 2,509 / â€” | 54.06 / 92.9 | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L30) | 4,260 | 3,524.5 | 142.44 | 1.209 | 14,475 | 115.6 | Pass |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L31) | 29,362 | 5,041.8 | 142.64 | 5.824 | 14,475 | 768.8 | Pass |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L32) | 105,834 | 4,962.1 | 134.82 | 21.328 | 14,475 | 1433.4 | Pass |
| [E6b-0174-mixq6-reserve512](../../bench/qwen4/results/release/strata-desktop.jsonl#L38) | 4,259 | 3,615.6 | 148.77 | 1.178 | 15,300 | 114.2 | Pass |
| [E6b-0174-mixq6-reserve512](../../bench/qwen4/results/release/strata-desktop.jsonl#L39) | 29,361 | 5,034.6 | 151.54 | 5.832 | 15,300 | 445.5 | Pass |
| [E6b-0174-mixq6-reserve512](../../bench/qwen4/results/release/strata-desktop.jsonl#L40) | 105,833 | 4,964.6 | 143.37 | 21.318 | 15,306 | 1425.4 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L33) | tools | 5/8 exact, 6 acceptable |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/strata-desktop.jsonl#L34) | agent | 175.8 tok/s median, 8/10 valid turns (excluded from headline ranking) |
| [E6b-0174-mixq6-reserve512](../../bench/qwen4/results/release/strata-desktop.jsonl#L41) | agent | 175.4 tok/s median, 6/10 valid turns (excluded from headline ranking) |
| [E6a-0174-mixq6bf16d-e8](../../bench/qwen4/results/release/quick-eval.jsonl#L5) | short-eval | Instruction 23/24; code 20/20; tools 30/32 |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| qwen4-mixq6bf16d-desktop | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 6/6 | 54.0 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
