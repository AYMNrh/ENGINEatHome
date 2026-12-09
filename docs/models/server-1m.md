# Server Qwen4 1M Q4 KV

**Experimental validated long-context profile.** Since 2026-12-09 the gateway profile runs Strata 0.1.77 with its arguments unchanged (MTP depth 2, Q4_0 KV, 1,048,576 tokens; 0.1.77 adds prompt lookup). Against a same-config ac85058 control it decoded 113.6 / 105.4 / 94.2 / 88.6 tok/s vs 100.5 / 100.2 / 89.6 / 84.2 at 4.3K-213K, passed the correctness and tool gate, and reached 979,629 tokens (prefill 934 tok/s, TTFT 17.5 min, decode 76.4 tok/s, needles found, engine RSS 26.8 GiB). One long-context capture: the profile stays experimental; ac85058 is kept for rollback. The 983,021-token captures below are the 2026-12-04 ac85058 runs at MTP depth 1. Ledger: bench/qwen4/server/gsq2/LEDGER.md.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** Unsloth UD-IQ4_XS
- **Routed experts** IQ4_XS
- **Dense weights** Stock mixed quantization

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata S7-iq4xs-ple4nl-1M-kvq4 --root "$LAB_ROOT" --output S7-iq4xs-ple4nl-1M-kvq4.runtime.json
```

## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [S5b-iq4xs-ple4nl-1M-kvres](../../bench/qwen4/results/strata.jsonl#L17) | Strata historical PR #7774 · `ac85058` · 1,048,576 ctx · int8 KV · 1 MTP · IQ4_NL locked RAM | — | — / — | 18.94 / — | — | — |
| [S7-iq4xs-ple4nl-1M-kvq4](../../bench/qwen4/results/strata.jsonl#L31) | Strata historical PR #7774 · `ac85058` · 1,048,576 ctx · q4_0 KV · 1 MTP · IQ4_NL locked RAM | — | — / — | 24.27 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S5b-iq4xs-ple4nl-1M-kvres](../../bench/qwen4/results/strata.jsonl#L17) | 479,610 | 1,325.5 | 80.32 | 361.838 | 21,424 | 4167.6 | Pass |
| [S5b-iq4xs-ple4nl-1M-kvres](../../bench/qwen4/results/strata.jsonl#L18) | 983,021 | 1,104.1 | 76.53 | 890.356 | 21,424 | 199.3 | Pass |
| [S7-iq4xs-ple4nl-1M-kvq4](../../bench/qwen4/results/strata.jsonl#L31) | 479,610 | 1,054.8 | 95.28 | 454.688 | 21,426 | 84.0 | Pass |
| [S7-iq4xs-ple4nl-1M-kvq4](../../bench/qwen4/results/strata.jsonl#L32) | 983,021 | 940.7 | 79.39 | 1,045.001 | 21,426 | 19.9 | Pass |
