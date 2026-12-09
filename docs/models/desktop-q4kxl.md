# Desktop Qwen4 UD-Q4_K_XL

**Previous desktop default (until 2026-12-09); rollback launcher.** Kept as the rollback launcher win_serve-legacy-pr7774.sh (Strata ac85058, IQ4_NL Engram in RAM, 2026-12-07 MTP depth 2). The same trunk on Strata 0.1.77 is the q4kxl-0177 profile (Desktop Q4_K_XL + Q8_0 Engram). The native 0.1.74 E1b figures used a dedicated desktop. The 811K capture is a historical Q4 KV mmap run using ac85058.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Unsloth UD-Q4_K_XL
- **Routed experts** Q4_K / Q5_K with Q6_K exceptions
- **Dense weights** Stock Q8_0 and canonical float tensors

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.

```sh
python -m bench.qwen4.recipes.prepare_strata E1a-ac85058-prod --root "$LAB_ROOT" --output E1a-ac85058-prod.runtime.json
python -m bench.qwen4.recipes.prepare_strata E1b-0174-prod --root "$LAB_ROOT" --output E1b-0174-prod.runtime.json
python -m bench.qwen4.recipes.prepare_strata E3c-0174-q4kxl-eiq4nl-direct --root "$LAB_ROOT" --output E3c-0174-q4kxl-eiq4nl-direct.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [q4kxl-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.042244 | 92.249 | 5.929899 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L51) | Strata historical PR #7774 · `ac85058` · 270,336 ctx · int8 KV · 1 MTP · IQ4_NL locked RAM | — | — / — | 24.62 / — | — | — |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L1) | Strata historical PR #7774 · `ac85058` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 91 | 3,878 / — | 61.61 / — | — | — |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../../bench/qwen4/results/strata-desk-native.jsonl#L12) | Strata historical PR #7774 · `ac85058` · 1,048,576 ctx · q4_0 KV · 2 MTP · IQ4_NL OS file cache | — | — / — | 59.19 / — | — | — |
| [L1c-native-q4kxl-1m-actual](../../bench/qwen4/results/strata-desk-native.jsonl#L15) | Strata historical PR #7774 · `ac85058` · 1,048,576 ctx · q4_0 KV · 2 MTP · IQ4_NL OS file cache | — | — / — | 60.21 / — | — | — |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L1) | Strata historical PR #7774 · `ac85058` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 74 | — / — | 52.76 / 94.7 | — | — |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L6) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 54 | 4,224 / — | 53.06 / 94.8 | — | — |
| [E3c-0174-q4kxl-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L21) | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) · `4b13772d7b0a` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL read-only SSD | — | — / — | 44.49 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L51) | 4,264 | 1,270.3 | 89.56 | 3.357 | 21,440 | 6.2 | Pass |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L52) | 29,371 | 1,475.8 | 90.93 | 19.901 | 21,440 | 19.1 | Pass |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L53) | 105,854 | 1,487.2 | 87.65 | 71.176 | 21,440 | 14.1 | Pass |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L54) | 211,918 | 1,416.3 | 82.04 | 149.623 | 21,440 | 77.4 | Pass |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L1) | 4,251 | 3,986.1 | 158.98 | 1.066 | 15,040 | 7.4 | Pass |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L2) | 29,353 | 4,930.7 | 154.54 | 5.953 | 15,043 | 96.7 | Pass |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L3) | 105,825 | 4,864.4 | 144.00 | 21.755 | 15,043 | 72.1 | Pass |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../../bench/qwen4/results/strata-desk-native.jsonl#L12) | 105,834 | 3,642.3 | 129.99 | 29.057 | 15,131 | 3151.0 | Pass |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../../bench/qwen4/results/strata-desk-native.jsonl#L13) | 415,173 | 2,690.7 | 113.76 | 154.300 | 15,209 | 9824.4 | Pass |
| [L1b-native-q4kxl-1m-q4kv-plemmap](../../bench/qwen4/results/strata-desk-native.jsonl#L14) | 811,392 | 2,097.8 | 96.68 | 386.785 | 15,281 | 24535.5 | Pass |
| [L1c-native-q4kxl-1m-actual](../../bench/qwen4/results/strata-desk-native.jsonl#L15) | — | — | — | 319.609 | 14,964 | 8524.8 | Incomplete request or unverified prompt depth. |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L1) | 4,253 | 3,552.8 | 169.03 | 1.197 | 14,995 | 1631.0 | Pass |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L2) | 29,355 | 5,081.8 | 183.86 | 5.777 | 14,989 | 4115.1 | Pass |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L3) | 105,827 | 4,979.1 | 165.41 | 21.254 | 14,989 | 4097.3 | Pass |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L6) | 4,252 | 4,212.6 | 197.13 | 1.009 | 14,944 | 6.9 | Pass |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L7) | 29,354 | 5,168.7 | 202.15 | 5.679 | 14,947 | 6.5 | Pass |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L8) | 105,826 | 5,041.2 | 174.05 | 20.992 | 14,957 | 23.5 | Pass |
| [E3c-0174-q4kxl-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L21) | 4,259 | 3,708.9 | 200.29 | 1.148 | 14,539 | 115.4 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L55) | tools | 5/8 exact, 6 acceptable |
| [S9-q4kxl-ple4nl-kvres-256k](../../bench/qwen4/results/strata.jsonl#L56) | agent | 139.5 tok/s median, 9/10 valid turns (excluded from headline ranking) |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L4) | tools | 6/8 exact, 8 acceptable |
| [N1-native-q4kxl-prod](../../bench/qwen4/results/strata-desk-native.jsonl#L5) | agent | 185.1 tok/s median, 10/10 valid turns |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L4) | tools | 6/8 exact, 8 acceptable |
| [E1a-ac85058-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L5) | agent | 297.3 tok/s median, 0/10 valid turns (excluded from headline ranking) |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L9) | tools | 6/8 exact, 8 acceptable |
| [E1b-0174-prod](../../bench/qwen4/results/release/strata-desktop.jsonl#L10) | agent | 235.8 tok/s median, 6/10 valid turns (excluded from headline ranking) |
| [E3c-0174-q4kxl-eiq4nl-direct](../../bench/qwen4/results/release/strata-desktop.jsonl#L22) | tools | 5/8 exact, 7 acceptable |
| [E4a-0174-q4kxl-prod-qeval](../../bench/qwen4/results/release/quick-eval.jsonl#L3) | short-eval | Instruction 23/24; code 20/20; tools 32/32 |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| qwen4-q4kxl-0174-desktop | Strata 0.1.74 native Windows CUDA 13 (v0.2.26) | 5/6 | 37.4 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
| qwen4-q4kxl-desktop | Strata historical PR #7774 | 5/6 | 38.2 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
