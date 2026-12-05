# Desktop Strata on WSL2

**Superseded by native Windows.** Data cover multiple WSL runs. Pinning, expert placement and thinking settings vary by run. Native Windows materially improved startup and reduced process overhead.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Unsloth UD-Q4_K_XL and UD-Q4_K_M
- **Routed experts** Mixed Q4_K/Q5_K
- **Dense weights** Stock quantized projections

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [D0-q4km-ple4nl-arena-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L1) | Strata WSL2 PR #7774 Â· `ac85058` Â· â€” ctx Â· â€” KV Â· â€” MTP Â· IQ4_NL | â€” | â€” / â€” | 25.73 / â€” | â€” | â€” |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L5) | Strata WSL2 PR #7774 Â· `ac85058` Â· â€” ctx Â· â€” KV Â· â€” MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 39.75 / â€” | â€” | â€” |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L9) | Strata WSL2 PR #7774 Â· `ac85058` Â· â€” ctx Â· â€” KV Â· â€” MTP Â· Q8_0 locked RAM | â€” | â€” / â€” | 49.80 / â€” | â€” | â€” |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L13) | Strata WSL2 PR #7774 Â· `ac85058` Â· â€” ctx Â· â€” KV Â· â€” MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 41.26 / â€” | â€” | â€” |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L18) | Strata WSL2 PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 41.66 / â€” | â€” | â€” |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L24) | Strata WSL2 PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | 330 | â€” / â€” | 41.28 / â€” | â€” | â€” |
| [D4c-control-uniform](../../bench/qwen4/results/strata-desk.jsonl#L29) | Strata WSL2 PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 41.28 / â€” | â€” | â€” |
| [D6-q4kxl-learned-thinkhigh](../../bench/qwen4/results/strata-desk.jsonl#L33) | Strata WSL2 PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 40.98 / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [D0-q4km-ple4nl-arena-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L1) | 4,277 | 129.3 | 62.73 | 33.084 | 15,110 | 1042.3 | Pass |
| [D0-q4km-ple4nl-arena-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L2) | 29,530 | 173.4 | 85.78 | 170.302 | 15,113 | 1876.8 | Pass |
| [D0-q4km-ple4nl-arena-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L3) | 59,148 | 733.5 | 92.63 | 80.639 | 15,114 | 14.8 | Pass |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L5) | 4,281 | 3,291.2 | 165.98 | 1.301 | 15,076 | 1.1 | Pass |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L6) | 29,534 | 4,033.4 | 175.91 | 7.322 | 15,076 | 10.3 | Pass |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L7) | 59,152 | 3,911.7 | 168.87 | 15.122 | 15,076 | 2.9 | Pass |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L9) | 106,259 | 1,703.2 | 107.97 | 62.387 | 15,094 | 18.6 | Pass |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L10) | 213,096 | 2,595.7 | 122.76 | 82.096 | 15,088 | 2.4 | Pass |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L13) | 4,282 | 2,893.2 | 164.90 | 1.480 | 15,058 | 0.1 | Pass |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L14) | 29,535 | 4,111.6 | 169.08 | 7.183 | 15,059 | 0.2 | Pass |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L15) | 106,261 | 4,003.4 | 158.95 | 26.543 | 15,059 | 0.0 | Pass |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L18) | 4,283 | 2,806.3 | 170.77 | 1.526 | 15,093 | 0.0 | Pass |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L19) | 29,536 | 4,174.3 | 173.93 | 7.076 | 15,094 | 0.0 | Pass |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L20) | 106,262 | 4,098.1 | 159.45 | 25.930 | 15,094 | 0.0 | Pass |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L21) | 213,099 | 3,825.8 | 151.61 | 55.701 | 15,094 | 0.1 | Pass |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L24) | 4,277 | 3,159.9 | 137.39 | 1.354 | 14,938 | 0.0 | Pass |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L25) | 29,530 | 3,634.8 | 136.64 | 8.124 | 15,073 | 0.0 | Pass |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L26) | 106,256 | 3,616.2 | 137.77 | 29.384 | 15,051 | 0.0 | Pass |
| [D4c-control-uniform](../../bench/qwen4/results/strata-desk.jsonl#L29) | 4,269 | 2,602.2 | 146.86 | 1.641 | 14,796 | 0.0 | Pass |
| [D4c-control-uniform](../../bench/qwen4/results/strata-desk.jsonl#L30) | 29,522 | 3,649.5 | 141.90 | 8.089 | 14,892 | 0.0 | Pass |
| [D4c-control-uniform](../../bench/qwen4/results/strata-desk.jsonl#L31) | 106,248 | 3,548.3 | 137.01 | 29.943 | 15,152 | 0.0 | Pass |
| [D6-q4kxl-learned-thinkhigh](../../bench/qwen4/results/strata-desk.jsonl#L33) | 4,276 | 2,376.9 | 162.66 | 1.799 | 14,987 | 0.0 | Pass |
| [D6-q4kxl-learned-thinkhigh](../../bench/qwen4/results/strata-desk.jsonl#L34) | 29,529 | 3,679.4 | 162.89 | 8.026 | 14,987 | 0.0 | Miss |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [D0-q4km-ple4nl-arena-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L4) | tools | 6/8 exact, 8 acceptable |
| [D1-q4km-ple4nl-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L8) | tools | 6/8 exact, 8 acceptable |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L11) | tools | 5/8 exact, 6 acceptable |
| [D2-q4km-ple8-arena-lock-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L12) | agent | 171.2 tok/s median, 3/8 valid turns (excluded from headline ranking) |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L16) | tools | 5/8 exact, 7 acceptable |
| [D3b-q4kxl-ple4nl-arena-kvres-mtp2](../../bench/qwen4/results/strata-desk.jsonl#L17) | agent | 184.8 tok/s median, 5/8 valid turns (excluded from headline ranking) |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L22) | tools | 4/8 exact, 5 acceptable |
| [D4-q4kxl-ple4nl-arena-kvres-256k](../../bench/qwen4/results/strata-desk.jsonl#L23) | agent | 196.0 tok/s median, 10/10 valid turns |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L27) | tools | 5/8 exact, 7 acceptable |
| [D5-q4kxl-ple4nl-learnedprof](../../bench/qwen4/results/strata-desk.jsonl#L28) | agent | 215.3 tok/s median, 10/10 valid turns |
| [D4c-control-uniform](../../bench/qwen4/results/strata-desk.jsonl#L32) | agent | 168.3 tok/s median, 10/10 valid turns |
| [D6-q4kxl-learned-thinkhigh](../../bench/qwen4/results/strata-desk.jsonl#L35) | agent | 161.7 tok/s median, 10/10 valid turns |
