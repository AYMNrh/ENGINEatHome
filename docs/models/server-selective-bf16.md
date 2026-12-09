# Server IQ4_XS + selective BF16

**Experimental.** B3 uses pinned RAM for the 2.19 GiB expert complement. This is the mixed option that reached approximately 100 tok/s at 105.8K. It remains a benchmark profile.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** Custom IQ4_XS plus selective BF16
- **Routed experts** IQ4_XS, original trunk
- **Dense weights** BF16 QSA, shared expert and hyper-connection up projections; quantized GDN retained

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |


## Reproduction

[Commands and benchmark conditions](../mixed-precision.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata B3-iq4xs-selective-bf16 --root "$LAB_ROOT" --output B3-iq4xs-selective-bf16.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [iq4xs-selective-bf16-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.052969 | 91.452 | 5.984291 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [B3-iq4xs-selective-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L5) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) · `119f81f2e` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 102 | 9,858 / 99.8 | 22.31 / — | 0.26 / 15.97 MiB requests | 0 / 0 MiB swap in/out |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L7) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.26 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [B3-iq4xs-selective-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L5) | 4,258 | 1,807.1 | 115.50 | 2.356 | 21,502 | 0.5 | Pass |
| [B3-iq4xs-selective-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L6) | 29,365 | 2,005.1 | 107.87 | 14.645 | 21,502 | 0.0 | Pass |
| [B3-iq4xs-selective-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L7) | 105,848 | 1,925.3 | 101.74 | 54.977 | 21,502 | 0.1 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L7) | 4,251 | 1,775.8 | 130.98 | 2.394 | 21,404 | 0.0 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L8) | 4,251 | 1,799.2 | 129.78 | 2.363 | 21,404 | 0.0 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L9) | 29,358 | 1,989.2 | 118.91 | 14.758 | 21,404 | 0.0 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L10) | 29,358 | 1,985.3 | 113.71 | 14.788 | 21,404 | 0.0 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L11) | 105,841 | 1,918.3 | 105.80 | 55.174 | 21,404 | 0.1 | Pass |
| [P2-sel-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L12) | 211,905 | 1,793.3 | 95.32 | 118.165 | 21,404 | 0.1 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [B3-iq4xs-selective-bf16](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L8) | tools | 6/8 exact, 7 acceptable |
