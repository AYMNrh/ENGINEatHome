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
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L117) | Strata historical PR #7774 · `ac85058` · 1,048,576 ctx · q4_0 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 25.95 / — | — | — |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L123) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 1,048,576 ctx · q4_0 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 26.24 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S5b-iq4xs-ple4nl-1M-kvres](../../bench/qwen4/results/strata.jsonl#L17) | 479,610 | 1,325.5 | 80.32 | 361.838 | 21,424 | 4167.6 | Pass |
| [S5b-iq4xs-ple4nl-1M-kvres](../../bench/qwen4/results/strata.jsonl#L18) | 983,021 | 1,104.1 | 76.53 | 890.356 | 21,424 | 199.3 | Pass |
| [S7-iq4xs-ple4nl-1M-kvq4](../../bench/qwen4/results/strata.jsonl#L31) | 479,610 | 1,054.8 | 95.28 | 454.688 | 21,426 | 84.0 | Pass |
| [S7-iq4xs-ple4nl-1M-kvq4](../../bench/qwen4/results/strata.jsonl#L32) | 983,021 | 940.7 | 79.39 | 1,045.001 | 21,426 | 19.9 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L117) | 4,254 | 1,127.6 | 96.10 | 3.773 | 21,448 | 0.1 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L118) | 4,254 | 1,122.8 | 104.91 | 3.789 | 21,448 | 0.0 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L119) | 29,361 | 1,230.2 | 100.47 | 23.866 | 21,448 | 0.1 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L120) | 29,361 | 1,222.7 | 99.84 | 24.013 | 21,448 | 0.0 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L121) | 105,844 | 1,223.1 | 89.63 | 86.536 | 21,448 | 3.8 | Pass |
| [M1-ac85058](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L122) | 211,908 | 1,180.2 | 84.19 | 179.547 | 21,448 | 0.4 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L123) | 4,253 | 1,163.2 | 115.18 | 3.656 | 21,452 | 0.1 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L124) | 4,253 | 1,155.4 | 112.05 | 3.681 | 21,452 | 0.3 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L125) | 29,360 | 1,224.0 | 107.57 | 23.987 | 21,452 | 0.4 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L126) | 29,360 | 1,215.5 | 103.22 | 24.154 | 21,452 | 2.2 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L127) | 105,843 | 1,204.2 | 94.23 | 87.898 | 21,452 | 2.7 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L128) | 211,907 | 1,165.3 | 88.62 | 181.853 | 21,452 | 5.3 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L129) | 477,788 | 1,073.4 | 87.62 | 445.097 | 21,452 | 7.8 | Pass |
| [M1-0177](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L130) | 979,629 | 934.2 | 76.38 | 1,048.658 | 21,452 | 7.9 | Pass |
