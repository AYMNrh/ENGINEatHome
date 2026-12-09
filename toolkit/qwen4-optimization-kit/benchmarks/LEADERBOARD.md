# Qwen4-35B-A3B leaderboard (curated)

All numbers are measured on the two machines described in [HARDWARE-RECOMMENDATIONS.md](../HARDWARE-RECOMMENDATIONS.md).
They are not comparable with other people's hardware. Decode and prefill are in tokens/s on fresh prompts at the
*actual* lengths shown, with thinking off. Raw rows: [raw/](raw/README.md). Machine-readable: [results.json](results.json).
Method: [METHODOLOGY.md](METHODOLOGY.md).

**Controlled** = same session, same engine and settings, only the named variable changed. **Historical** rows mix engine
versions, drafters and settings: use them for context, not ranking.

---

## 1. Current recommendations

| Machine | Profile | Decode 4.3K / 29K / 106K / 213K | Agent | KLD / top-1 | Memory |
|---|---|---|---|---|---|
| RTX 5070 Ti 16 GB | **desktop-gsq-fast** (GSQ IQ3_XXS) | 288 / 271 / - / - | 266 (real agent), 6/6 in 28.1 min | 0.118 / 87.0 % | 14.1 GB VRAM, 21.6 GiB RAM |
| RTX 5070 Ti 16 GB | desktop-q4kxl (UD-Q4_K_XL) | 207 / 204 / - / - | 216 (real agent), 6/6 in 42.6 min | 0.041 / 92.5 % | 14.1 GB, 26.5 GiB |
| RTX 5070 Ti 16 GB | desktop-max-intelligence (Q6 + BF16)¹ | 149 / 152 / 143 / - | 175 replay; 6/6 in 54.0 min | 0.024 / 94.3 % | 15.3 GB, 47 GiB private |
| RTX 2080 Ti 22 GB | **server-iq4xs** (UD-IQ4_XS, depth 3) | 137 / 128 / 102 / 101 | 172 replay | 0.055 / 91.0 % | 21.3 GB, ≤ 23.1 GiB |
| RTX 2080 Ti 22 GB | server-long-context (q4_0 KV, 1M) | 114 / 105 / 94 / 89 | | | 26.8 GiB RSS at 980K |

¹ Strata 0.1.74 with the 2026-12-04 MTP weights; every other row uses 0.1.77 with the 2026-12-07 MTP.

## 2. Controlled coding comparison: desktop (2026-12-08)

Six frozen SWE-bench Verified tasks, one attempt each, DSH agent, 40-min limit, strict = held-out tests pass and the agent
finished. Strata 0.1.77, 2026-12-07 MTP depth 2, lookup off, Q8_0 Engram direct, int8 KV 256K. **Only the weights
differ.**

| | UD-Q4_K_XL | GSQ-RCO IQ3_XXS |
|---|---|---|
| Strict | 6/6 | 6/6 |
| Total time | 42.6 min | **28.1 min** |
| Strict passes / hour | 8.5 | **12.8** |
| Agent-side decode / prefill | 216 / 2,198 | **266 / 2,497** |
| Tool calls / invalid / refusals | 319 / 0 / 0 | 311 / 2 (recovered) / 0 |
| KLD / top-1 | **0.041 / 92.5 %** | 0.118 / 87.0 % |
| Per task, s (requests-1142, -5414, pytest-10081, -6202, sphinx-10323, -10449) | 166, 420, 179, 595, 694, 500 | 190, 173, 179, 290, 404, 449 |

*This is not a SWE-bench score.* Six tasks with one attempt each.

## 3. Controlled server comparison (2026-12-09, RTX 2080 Ti, 175 W)

Strata 0.1.77, 2026-12-07 MTP depth 2, lookup off, int8 KV, 20,480 GPU KV cells, IQ4_NL Engram locked, `STRATA_BF16_TC=1`.

| | Stock IQ4_XS | Selective BF16 | GSQ IQ3_XXS | GSQ IQ3_S |
|---|---|---|---|---|
| Decode 4.3K / 29K / 106K / 213K | **142 / 126 / 113 / 109** | 130 / 116 / 106 / 95 | 130 / 121 / 100 / 102 | 125 / 115 / 104 / 101 |
| VRAM | 21.3 GB | 21.4 GB | **15.9 GB** | 16.9 GB |
| Runtime KLD (16 chunks) | 0.057 | **0.053** | 0.119 | 0.093 |
| Tool cases (32) | 31 | 30 | 29 | **32** |
| SWE strict / time | 5/6 / **35.7 min** | not run | **6/6** / 52.5 min | not run |
| Strict passes / hour; Wh per pass | **8.4; 17.3** | | 6.9; 19.6 | |

## 4. Drafting A/B, server production configuration (2026-12-09)

Two passes in opposite order; medians. Only `--spec` and `--suffix-draft` vary.

| Config | Decode 4.3K / 29K / 106K / 213K | Acceptance | Agent replay p1 / p2 |
|---|---|---|---|
| **Depth 3, lookup on (production)** | 137.2 / 128.4 / 101.8 / 101.2 | 0.59 / 0.61 / 0.44 / 0.45 | **171.8 / 172.2** |
| Depth 3, lookup off | 136.5 / 130.6 / 97.7 / 91.8 | 0.58 / 0.61 / 0.40 / 0.38 | 171.6 / 171.7 |
| Depth 2, lookup on | 139.9 / 129.4 / 110.6 / 109.5 | 0.70 / 0.66 / 0.53 / 0.54 | 160.0 / 160.0 |
| Depth 2, lookup off | **147.9 / 133.2 / 112.3 / 108.7** | 0.74 / 0.70 / 0.55 / 0.54 | 160.5 / 160.8 |

## 5. Drafters (GSQ IQ3_XXS, 0.1.77, lookup off, 2026-12-08)

| Drafter | Desktop 4.3K / 29K | Server 4.3K / 29K | Tokens per step | Output = no-spec |
|---|---|---|---|---|
| none | 164-170 / 163-169 | 90.2 / 88.7 | 1.00 | reference |
| MTP 2026-12-04 | 255-269 / 245-265 | 96-102 / 92-94 | 2.15-2.25 | 16/16 |
| **MTP 2026-12-07** | **272-296 / 272-301** | **112-133 / 117-123** | 2.35-2.8 | 16/16 |
| DFlash2 | 243-260 / 205-216 | 112-119 / 101-108 | 1.73-2.15 | 16/16 |

## 6. Engines

| Comparison | Result |
|---|---|
| Strata PR build `ac85058` → 0.1.74, server | decode +11-13 % (113.9 / 103.9 / 90.0 / 89.2 → 127.4 / 112.5 / 100.8 / 106.8) |
| Strata 0.1.74 → 0.1.77, desktop | prefill +27-40 %, decode unchanged |
| Strata 0.1.74 → 0.1.77, server | unchanged speed; fixes the empty-answer serving bug |
| qwen4-1m on ac85058 → 0.1.77, server | decode +5-13 % at 4.3K-213K |
| Native Windows vs WSL2, desktop | ready 91 s vs 330 s; prefill +24-46 %; decode equal or better |
| Strata vs llama.cpp b12977 (dense-masked QSA) | Strata 1.5-2.8x faster (desktop decode ~2.8x, prefill ~1.5x) |
| Basalt NVFP4 (MTP), desktop | **fastest:** 260 / 274 / 230 decode, 6,687 / 8,782 / 9,443 prefill; but KLD 0.066 and 1/10 valid replay tool calls |

## 7. Fidelity (llama.cpp KLD vs UD-Q8_K_XL + Q8_0 Engram, 64 × 512 tokens)

| Weights + Engram | KLD | Top-1 |
|---|---|---|
| Custom Q6_K experts + BF16 dense + Q8_0 | **0.0236** | **94.33 %** |
| Q8_0 | 0.0285 | 93.44 % |
| UD-Q6_K_XL + Q8_0 | 0.0308 | 93.43 % |
| UD-Q4_K_XL + BF16 dense (desktop mix) + IQ4_NL | 0.0408 | 92.18 % |
| UD-Q4_K_XL + Q8_0 | 0.0410 | 92.47 % |
| UD-Q4_K_XL + IQ4_NL | 0.0422 | 92.25 % |
| UD-IQ4_XS + full BF16 dense | 0.0489 | |
| UD-IQ4_XS + selective BF16 | 0.0530 | 91.45 % |
| UD-IQ4_XS + IQ4_NL | 0.0551 | 91.01 % |
| Basalt NVFP4 pack | 0.0662 | 90.06 % |
| GSQ-RCO IQ3_S + IQ4_NL (runtime, 16 chunks) | 0.0929 | 88.1 % |
| GSQ-RCO IQ3_XXS + Q8_0 | 0.1180 | 87.05 % |
| GSQ-RCO IQ3_XXS + IQ4_NL | 0.1202 | 87.07 % |

## 8. Historical (context only, mixed settings)

| Run | Machine / engine | Result |
|---|---|---|
| Six-task coding, UD-IQ4_XS server | ac85058, old MTP d2, lookup on | 6/6, 58.1 min |
| Six-task coding, UD-Q4_K_XL desktop | ac85058 / 0.1.74, old MTP | 5/6 in 38.2 / 37.4 min (one run edited a test) |
| Six-task coding, Swift 1.5 27B (retired) | llama.cpp b12519 | 6/6, 99.2 min; decode 37 / 28 / 22 at 4K / 30K / 106K |
| Six-task coding, Inkling 2 Mini Maximum | llama.cpp fork | 5/6, 96.4 min |
| Desktop UD-Q4_K_XL, native 0.1.74 dedicated | E1b | decode 197 / 202 / 174, agent 236 |
| Server 1M, ac85058, MTP depth 1, q4_0 KV | S7 | 983,021 tokens: decode 79.4, prefill 941, TTFT 17.4 min |
| Desktop UD-Q4_K_XL 1M, mmap Engram, normal load | 0.1.74 | 811,392 tokens at 96.7 decode; ~1.0M failed on commit |
| llama.cpp b12977, server, UD-IQ3_XXS | engram mmap | 76.5 tok/s warm vs 26.5 cold page cache; 42.5 at 64K |
