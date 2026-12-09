# Desktop Q4_K_XL + Q8_0 Engram

**Higher-fidelity general-purpose desktop alternative (q4kxl-0177).** The SSD-backed Q8_0 Engram uses a local read-only file and improves KLD modestly over IQ4_NL on the same trunk. Profile `q4kxl-0177` runs it on Strata 0.1.77 with the 2026-12-07 MTP at depth 2 and prompt lookup disabled: the Q4_K_XL side of the controlled coding comparison (6/6 strict, 42.6 minutes).

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** UD-Q4_K_XL trunk
- **Routed experts** Q4_K / Q5_K with Q6_K exceptions
- **Dense weights** Stock Q8_0 and canonical float tensors

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E3a-0174-q4kxl-e8direct --root "$LAB_ROOT" --output E3a-0174-q4kxl-e8direct.runtime.json
python -m bench.qwen4.recipes.prepare_strata E3d-0174-q4kxl-e8mmap --root "$LAB_ROOT" --output E3d-0174-q4kxl-e8mmap.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [q4kxl-e8](../../bench/qwen4/results/release/quality.json) | 0.040994 | 92.469 | 5.933733 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L11) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · Q8_0 read-only SSD | 54 | 4,246 / — | 45.10 / 85.8 | — | — |
| [E3d-0174-q4kxl-e8mmap](../../bench/qwen4/results/release/strata-desktop.jsonl#L23) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · Q8_0 OS file cache | — | — / — | 44.03 / — | — | — |
| [SWE-q4kxl-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L4) | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) · `84b1e8307f54` · 262,144 ctx · int8 KV · 2 MTP · Q8_0 read-only SSD | — | — / — | 58.78 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L11) | 4,257 | 3,792.1 | 185.19 | 1.123 | 14,507 | 119.8 | Pass |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L12) | 29,359 | 5,100.7 | 189.70 | 5.756 | 14,511 | 454.3 | Pass |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L13) | 105,831 | 5,005.3 | 165.67 | 21.144 | 14,507 | 2332.7 | Pass |
| [E3d-0174-q4kxl-e8mmap](../../bench/qwen4/results/release/strata-desktop.jsonl#L23) | 4,258 | 3,466.4 | 174.00 | 1.228 | 14,539 | 121.3 | Pass |
| [SWE-q4kxl-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L4) | 4,251 | 4,469.6 | 206.89 | 0.951 | 14,072 | 112.4 | Pass |
| [SWE-q4kxl-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L5) | 29,353 | 7,059.1 | 202.81 | 4.158 | 14,072 | 447.9 | Pass |
| [SWE-q4kxl-sd0](../../bench/qwen4/results/release/strata-desktop-0177.jsonl#L6) | 29,353 | 6,872.6 | 204.16 | 4.271 | 14,063 | 113.8 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L14) | tools | 4/8 exact, 5 acceptable |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L15) | agent | 225.3 tok/s median, 6/10 valid turns (excluded from headline ranking) |
| [E3d-0174-q4kxl-e8mmap](../../bench/qwen4/results/release/strata-desktop.jsonl#L24) | tools | 5/8 exact, 7 acceptable |
| [E3a-0174-q4kxl-e8direct](../../bench/qwen4/results/release/quick-eval.jsonl#L1) | short-eval | Instruction 22/24; code 20/20; tools —/— |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| qwen4-q4kxl-0177-desktop | Strata 0.1.77 native Windows CUDA 13 (v0.2.29) | 6/6 | 42.6 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
