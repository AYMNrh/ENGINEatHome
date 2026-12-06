# Server Qwen4 UD-IQ4_XS

**Qualified production weights.** Same trunk in the 256K and 1M profiles. The 10,240-slot budget includes experts with a pinned RAM complement for the resident path.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4
- **Quantization** Unsloth UD-IQ4_XS
- **Routed experts** IQ4_XS
- **Dense weights** Mixed Q8_0, Q5_K and Q6_K with canonical float tensors

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Â· `85a51187d937d87d799be9a10fa30732ee31432c` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [iq4xs-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.055053 | 91.011 | 5.964065 |


The [current 256K profile](server-256k.md) and [1M profile](server-1m.md) have separate configuration and evidence cards.

## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [S0-iq4xs-ple4nl-ram-mtp2](../../bench/qwen4/results/strata.jsonl#L1) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· â€” KV Â· 1 MTP Â· IQ4_NL RAM | â€” | â€” / â€” | 20.75 / â€” | â€” | â€” |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L4) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· â€” KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 20.57 / â€” | â€” | â€” |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../../bench/qwen4/results/strata.jsonl#L8) | Strata historical PR #7774 Â· `ac85058` Â· 270,336 ctx Â· int8 KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.71 / â€” | â€” | â€” |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L12) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· â€” KV Â· 1 MTP Â· Q5_1 locked RAM | â€” | â€” / â€” | 24.85 / â€” | â€” | â€” |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L19) | Strata historical PR #7774 Â· `ac85058` Â· 270,336 ctx Â· int8 KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 11.93 / â€” | â€” | â€” |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L25) | Strata historical PR #7774 Â· `ac85058` Â· 270,336 ctx Â· int8 KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 22.67 / â€” | â€” | â€” |
| [S8-mtp2](../../bench/qwen4/results/strata.jsonl#L33) | Strata historical PR #7774 Â· `ac85058` Â· 270,336 ctx Â· int8 KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.21 / â€” | â€” | â€” |
| [S8-mtp4](../../bench/qwen4/results/strata.jsonl#L36) | Strata historical PR #7774 Â· `ac85058` Â· 270,336 ctx Â· int8 KV Â· 3 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.21 / â€” | â€” | â€” |
| [S8b-depth0](../../bench/qwen4/results/strata.jsonl#L39) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 0 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 20.85 / â€” | â€” | â€” |
| [S8b-depth1](../../bench/qwen4/results/strata.jsonl#L42) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 1 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.08 / â€” | â€” | â€” |
| [S8b-depth2](../../bench/qwen4/results/strata.jsonl#L45) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.10 / â€” | â€” | â€” |
| [S8b-depth4](../../bench/qwen4/results/strata.jsonl#L48) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 4 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 21.19 / â€” | â€” | â€” |
| [S10-adaptive-spec5-minp04-lc2](../../bench/qwen4/results/strata.jsonl#L57) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· adaptive MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 20.94 / â€” | â€” | â€” |
| [S10-fixed-spec3](../../bench/qwen4/results/strata.jsonl#L60) | Strata historical PR #7774 Â· `ac85058` Â· 262,144 ctx Â· int8 KV Â· 2 MTP Â· IQ4_NL locked RAM | â€” | â€” / â€” | 20.90 / â€” | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [S0-iq4xs-ple4nl-ram-mtp2](../../bench/qwen4/results/strata.jsonl#L1) | 4,278 | 812.1 | 97.00 | 5.268 | 21,406 | 311.9 | Pass |
| [S0-iq4xs-ple4nl-ram-mtp2](../../bench/qwen4/results/strata.jsonl#L2) | 29,531 | 1,368.0 | 73.72 | 21.588 | 21,406 | 1213.2 | Pass |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L4) | 4,280 | 1,382.8 | 106.47 | 3.095 | 21,416 | 0.4 | Pass |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L5) | 29,533 | 1,639.9 | 103.32 | 18.009 | 21,418 | 1.4 | Pass |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L6) | 59,151 | 1,644.9 | 102.36 | 35.961 | 21,418 | 55.0 | Pass |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../../bench/qwen4/results/strata.jsonl#L8) | 106,261 | 1,636.1 | 93.89 | 64.949 | 21,416 | 8.2 | Pass |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../../bench/qwen4/results/strata.jsonl#L9) | 213,098 | 1,547.5 | 98.98 | 137.705 | 21,416 | 12.8 | Pass |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L12) | 4,280 | 1,381.8 | 106.23 | 3.097 | 21,416 | 2.8 | Pass |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L13) | 106,259 | 1,632.3 | 99.62 | 65.097 | 21,416 | 22.2 | Pass |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L14) | 213,096 | 1,541.1 | 97.61 | 138.271 | 21,418 | 14.6 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L19) | 4,281 | 359.2 | 65.27 | 11.920 | 21,286 | 1728.2 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L20) | 29,534 | 1,083.6 | 106.40 | 27.256 | 21,286 | 3719.3 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L21) | 106,260 | 1,609.7 | 101.68 | 66.012 | 21,286 | 2187.4 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L22) | 213,097 | 1,510.3 | 103.43 | 141.096 | 21,286 | 239.9 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L25) | 4,281 | 1,365.4 | 117.24 | 3.135 | 21,288 | 0.0 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L26) | 29,534 | 1,636.4 | 116.91 | 18.049 | 21,288 | 0.4 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L27) | 106,260 | 1,607.3 | 104.91 | 66.111 | 21,288 | 6.5 | Pass |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L28) | 213,097 | 1,507.3 | 104.12 | 141.381 | 21,288 | 1.8 | Pass |
| [S8-mtp2](../../bench/qwen4/results/strata.jsonl#L33) | 4,251 | 1,372.1 | 120.84 | 3.098 | 21,286 | 0.1 | Pass |
| [S8-mtp2](../../bench/qwen4/results/strata.jsonl#L34) | 29,358 | 1,628.6 | 114.20 | 18.027 | 21,286 | 0.0 | Pass |
| [S8-mtp4](../../bench/qwen4/results/strata.jsonl#L36) | 4,251 | 1,365.7 | 94.78 | 3.113 | 21,314 | 0.0 | Pass |
| [S8-mtp4](../../bench/qwen4/results/strata.jsonl#L37) | 29,358 | 1,628.5 | 91.36 | 18.027 | 21,314 | 0.0 | Pass |
| [S8b-depth0](../../bench/qwen4/results/strata.jsonl#L39) | 4,251 | 1,377.3 | 89.59 | 3.086 | 20,372 | 0.0 | Pass |
| [S8b-depth0](../../bench/qwen4/results/strata.jsonl#L40) | 29,358 | 1,635.7 | 87.79 | 17.948 | 20,372 | 0.1 | Pass |
| [S8b-depth1](../../bench/qwen4/results/strata.jsonl#L42) | 4,251 | 1,370.9 | 120.76 | 3.101 | 21,274 | 0.0 | Pass |
| [S8b-depth1](../../bench/qwen4/results/strata.jsonl#L43) | 29,358 | 1,625.3 | 114.73 | 18.063 | 21,274 | 0.0 | Pass |
| [S8b-depth2](../../bench/qwen4/results/strata.jsonl#L45) | 4,251 | 1,366.4 | 112.86 | 3.111 | 21,288 | 0.0 | Pass |
| [S8b-depth2](../../bench/qwen4/results/strata.jsonl#L46) | 29,358 | 1,628.5 | 100.81 | 18.028 | 21,288 | 0.0 | Pass |
| [S8b-depth4](../../bench/qwen4/results/strata.jsonl#L48) | 4,251 | 1,362.5 | 79.53 | 3.120 | 21,320 | 0.0 | Pass |
| [S8b-depth4](../../bench/qwen4/results/strata.jsonl#L49) | 29,358 | 1,625.9 | 76.44 | 18.056 | 21,320 | 0.1 | Pass |
| [S10-adaptive-spec5-minp04-lc2](../../bench/qwen4/results/strata.jsonl#L57) | 4,260 | 1,372.4 | 114.79 | 3.104 | 21,290 | 3.8 | Pass |
| [S10-adaptive-spec5-minp04-lc2](../../bench/qwen4/results/strata.jsonl#L58) | 29,367 | 1,627.5 | 103.62 | 18.044 | 21,290 | 0.4 | Pass |
| [S10-fixed-spec3](../../bench/qwen4/results/strata.jsonl#L60) | 4,252 | 1,366.0 | 117.11 | 3.113 | 21,288 | 0.1 | Pass |
| [S10-fixed-spec3](../../bench/qwen4/results/strata.jsonl#L61) | 29,359 | 1,625.5 | 106.56 | 18.061 | 21,288 | 0.9 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [S0-iq4xs-ple4nl-ram-mtp2](../../bench/qwen4/results/strata.jsonl#L3) | tools | None/8 exact, None acceptable |
| [S1-iq4xs-ple4nl-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L7) | tools | None/8 exact, None acceptable |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../../bench/qwen4/results/strata.jsonl#L10) | tools | 5/8 exact, 7 acceptable |
| [S2-iq4xs-ple4nl-lock-resexp-mtp2-deep](../../bench/qwen4/results/strata.jsonl#L11) | agent | 135.6 tok/s median, 8/8 valid turns |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L15) | tools | 6/8 exact, 7 acceptable |
| [S3-iq4xs-ple51-lock-resexp-mtp2](../../bench/qwen4/results/strata.jsonl#L16) | agent | 112.9 tok/s median, 3/8 valid turns (excluded from headline ranking) |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L23) | tools | 5/8 exact, 6 acceptable |
| [S6-iq4xs-ple4nl-kvres-256k-cold](../../bench/qwen4/results/strata.jsonl#L24) | agent | 154.0 tok/s median, 10/10 valid turns |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L29) | tools | 5/8 exact, 6 acceptable |
| [S6-iq4xs-ple4nl-kvres-256k-repeat](../../bench/qwen4/results/strata.jsonl#L30) | agent | 153.6 tok/s median, 10/10 valid turns |
| [S8-mtp2](../../bench/qwen4/results/strata.jsonl#L35) | agent | 130.6 tok/s median, 6/6 valid turns |
| [S8-mtp4](../../bench/qwen4/results/strata.jsonl#L38) | agent | 144.9 tok/s median, 6/6 valid turns |
| [S8b-depth0](../../bench/qwen4/results/strata.jsonl#L41) | agent | 88.7 tok/s median, 6/6 valid turns |
| [S8b-depth1](../../bench/qwen4/results/strata.jsonl#L44) | agent | 130.8 tok/s median, 6/6 valid turns |
| [S8b-depth2](../../bench/qwen4/results/strata.jsonl#L47) | agent | 148.5 tok/s median, 6/6 valid turns |
| [S8b-depth4](../../bench/qwen4/results/strata.jsonl#L50) | agent | 134.1 tok/s median, 6/6 valid turns |
| [S10-adaptive-spec5-minp04-lc2](../../bench/qwen4/results/strata.jsonl#L59) | agent | 145.0 tok/s median, 6/6 valid turns |
| [S10-fixed-spec3](../../bench/qwen4/results/strata.jsonl#L62) | agent | 141.1 tok/s median, 6/6 valid turns |
