# Desktop Qwen4 UD-Q6_K_XL

**Experimental.** Timed profile uses a read-only Q8_0 Engram. The earlier IQ4_NL/locked resident attempt fell back to SSD experts and failed some depths. The superseded local Strata conversion was removed.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Unsloth UD-Q6_K_XL
- **Routed experts** Q6_K
- **Dense weights** Stock Q8_0 and canonical float tensors

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf) | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E3b-0174-q6kxl-e8direct --root "$LAB_ROOT" --output E3b-0174-q6kxl-e8direct.runtime.json
python -m bench.qwen4.recipes.prepare_strata E5a-0174-q6kxl-e8-q4kv-1m --root "$LAB_ROOT" --output E5a-0174-q6kxl-e8-q4kv-1m.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [q6kxl-e8](../../bench/qwen4/results/release/quality.json) | 0.030800 | 93.431 | 5.935813 |


## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [Q6r-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L6) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 60.56 / â€” | â€” | â€” |
| [Q6r2-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L9) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 60.22 / â€” | â€” | â€” |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L16) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· Q8_0 read-only SSD | 35 | 3,367 / â€” | 50.00 / 90.6 | â€” | â€” |
| [E5a-0174-q6kxl-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L27) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) Â· `4b13772d7b0a` Â· 1,048,576 ctx Â· q4_0 KV Â· 2 MTP Â· Q8_0 read-only SSD | â€” | â€” / â€” | 62.51 / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Q6r-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L6) | â€” | â€” | â€” | 2.691 | 15,145 | 1498.0 | Incomplete request or unverified prompt depth. |
| [Q6r-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L7) | 29,354 | 711.3 | 37.19 | 41.266 | 14,980 | 33608.7 | Pass |
| [Q6r-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L8) | â€” | â€” | â€” | 3.317 | 14,976 | 1925.1 | Incomplete request or unverified prompt depth. |
| [Q6r2-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L9) | â€” | â€” | â€” | 1.817 | 14,945 | 1255.9 | Incomplete request or unverified prompt depth. |
| [Q6r2-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L10) | â€” | â€” | â€” | 41.166 | 14,936 | 32750.0 | Incomplete request or unverified prompt depth. |
| [Q6r2-native-q6kxl-resident](../../bench/qwen4/results/strata-desk-native.jsonl#L11) | 105,827 | 928.9 | 44.42 | 113.926 | 14,914 | 33489.2 | Pass |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L16) | 4,257 | 3,467.4 | 162.31 | 1.228 | 14,509 | 116.0 | Pass |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L17) | 29,359 | 5,058.0 | 153.07 | 5.804 | 14,509 | 459.7 | Pass |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L18) | 105,831 | 4,946.5 | 155.90 | 21.395 | 14,513 | 1694.1 | Pass |
| [E5a-0174-q6kxl-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L27) | 105,836 | 4,503.8 | 127.38 | 23.499 | 14,440 | 2093.4 | Pass |
| [E5a-0174-q6kxl-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L28) | 415,175 | 3,774.4 | 113.37 | 109.997 | 14,438 | 5045.1 | Pass |
| [E5a-0174-q6kxl-e8-q4kv-1m](../../bench/qwen4/results/release/strata-desktop.jsonl#L29) | â€” | â€” | â€” | 205.210 | 14,436 | 21469.6 | Incomplete request or unverified prompt depth. |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L19) | tools | 5/8 exact, 6 acceptable |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L20) | agent | 183.6 tok/s median, 4/10 valid turns (excluded from headline ranking) |
| [E3b-0174-q6kxl-e8direct](../../bench/qwen4/results/release/quick-eval.jsonl#L2) | short-eval | Instruction 23/24; code 20/20; tools â€”/â€” |
| [E4b-0174-q6kxl-e8-qeval](../../bench/qwen4/results/release/quick-eval.jsonl#L4) | short-eval | Instruction 23/24; code 20/20; tools 29/32 |
