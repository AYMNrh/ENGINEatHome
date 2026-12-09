# Historical baselines: Swift 1.5 (Qwen3.8 27B) and Inkling 2 Mini

**Historical.** Swift was retired 2026-12-04; Inkling profiles were kept as optional server profiles; Inkling GSQ was retired 2026-12-09.

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF) @ `d74895bbe5db` | [`Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/blob/d74895bbe5db4bec1e0024e7cc87d59c02d7631a/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf) | 12,120,016,896 | `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5` |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) @ `8078d149286e` | [`Inkling-2-Mini-UD-IQ3_XXS.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf) |  | `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` |

## Measured

Server, 2080 Ti at 175 W:

| Model | Engine | Decode at ~4K / 30K / 106-118K | Six-task coding |
|---|---|---|---|
| Swift 1.5 Qwen3.8 27B GSQ-RCO IQ3_S + MTP3 | llama.cpp b12519 | 36.7 / 27.8 / 21.6 | 6/6, 99.2 min |
| Inkling 2 Mini Maximum | llama.cpp fork (7d3e5b1) | 36.3 at 127K; 26.8 at 242K | 5/6, 96.4 min |
| Inkling 2 Mini OBLITERATED 256K | llama.cpp b12843 | 52.5 / 47.0 / 34.1 | |
| Qwen4 UD-IQ4_XS (Strata, for comparison) | Strata 0.1.77 | 137 / 128 / 102 | 5/6 in 35.7 min; 6/6 in 58.1 min (historical) |

Qwen4 on Strata was 3-4x faster at decode and finished the same coding tasks in about a third to two thirds of the time.

## Known issues and limits

- Swift and Inkling numbers come from different engines and dates; they are context, not a controlled comparison.
- Swift's weights are retired.
- Inkling OBLITERATED's needle and tool scores at 4K / 31K were harness artifacts: its reasoning used up the 256-token
  answer cap.
