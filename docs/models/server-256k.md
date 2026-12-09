# Server Qwen4 256K INT8 KV

**Server production (gateway default).** The live 256K profile uses Strata 0.1.77 (engine and serving layer, since 2026-12-09; qualified with the production arguments: correctness gate passed, decode 125.6 / 137.2 tok/s at 4.3K / 29.4K), the official 2026-12-07 MTP at depth 3, the IQ4_NL Engram locked in RAM and 175 W. 0.1.77 fixes the 0.1.74 empty-answer parser bug. A two-pass drafting A/B on this exact configuration (2026-12-09) kept MTP depth 3 with prompt lookup: it was 7 % faster than depth 2 on the agent replay (172 vs 160 tok/s), while depth 2 without lookup was 8-10 % faster on fresh 106K-213K prompts (112 / 109 vs 102 / 101 tok/s); prompt lookup only helps depth 3 at long context. The 6/6 coding result is from the earlier ac85058 engine. Installation of the runtime and power-cap service are host operations.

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
python -m bench.qwen4.recipes.prepare_strata B0-prod-control --root "$LAB_ROOT" --output B0-prod-control.runtime.json
```

## Distribution fidelity

| Reference comparison | Mean KLD ↓ | Top-1 ↑ | Perplexity |
| --- | --- | --- | --- |
| [iq4xs-eiq4nl](../../bench/qwen4/results/release/quality.json) | 0.055053 | 91.011 | 5.964065 |


## Inference

| Capture | Engine · allocated context · KV · MTP · Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [B0-prod-control](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L1) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) · `119f81f2e` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | 96 | 10,240 / — | 21.72 / — | — | — |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L1) | Strata historical PR #7774 · `ac85058` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 22.74 / — | — | — |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L7) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) · `119f81f2e` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 22.83 / — | — | — |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L13) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) · `119f81f2e` · 262,144 ctx · fp8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 22.87 / — | — | — |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L19) | Strata 0.1.74 Linux CUDA 12.9 (v0.2.26) · `119f81f2e` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 22.85 / — | — | — |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L1) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.10 / — | — | — |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L53) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.59 / — | — | — |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L61) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.24 / — | — | — |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L69) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 3 MTP · IQ4_NL locked RAM | — | — / — | 23.21 / — | — | — |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L77) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 3 MTP · IQ4_NL locked RAM | — | — / — | 23.27 / — | — | — |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L85) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 3 MTP · IQ4_NL locked RAM | — | — / — | 23.25 / — | — | — |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L93) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 3 MTP · IQ4_NL locked RAM | — | — / — | 23.24 / — | — | — |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L101) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.10 / — | — | — |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L109) | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) · `3f72fa282604` · 262,144 ctx · int8 KV · 2 MTP · IQ4_NL locked RAM | — | — / — | 23.05 / — | — | — |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [B0-prod-control](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L1) | 4,251 | 1,502.7 | 127.82 | 2.829 | 21,292 | 0.2 | Pass |
| [B0-prod-control](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L2) | 29,358 | 1,631.8 | 121.90 | 17.992 | 21,294 | 1.4 | Pass |
| [B0-prod-control](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L3) | 105,841 | 1,587.9 | 105.02 | 66.654 | 21,294 | 0.6 | Pass |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L1) | 4,257 | 1,391.4 | 113.91 | 3.060 | 21,288 | 0.1 | Pass |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L2) | 29,364 | 1,636.2 | 103.91 | 17.947 | 21,288 | 0.0 | Pass |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L3) | 105,847 | 1,616.1 | 89.98 | 65.495 | 21,288 | 0.2 | Pass |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L4) | 211,911 | 1,523.6 | 89.25 | 139.090 | 21,288 | 1.0 | Pass |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L7) | 4,256 | 1,494.4 | 127.43 | 2.848 | 21,290 | 0.0 | Pass |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L8) | 29,363 | 1,625.5 | 112.53 | 18.064 | 21,294 | 0.1 | Pass |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L9) | 105,846 | 1,581.4 | 100.78 | 66.931 | 21,294 | 1.0 | Pass |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L10) | 211,910 | 1,491.0 | 106.79 | 142.131 | 21,294 | 0.2 | Pass |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L13) | 4,258 | 1,336.5 | 123.51 | 3.186 | 21,290 | 0.0 | Pass |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L14) | 29,365 | 1,405.5 | 122.66 | 20.893 | 21,294 | 0.0 | Pass |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L15) | 105,848 | 1,367.7 | 97.30 | 77.389 | 21,294 | 0.2 | Pass |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L16) | 211,912 | 1,296.1 | 96.31 | 163.501 | 21,294 | 0.2 | Pass |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L19) | 4,259 | 1,490.4 | 125.12 | 2.858 | 21,290 | 0.0 | Pass |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L20) | 29,366 | 1,620.9 | 118.12 | 18.117 | 21,294 | 0.0 | Pass |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L21) | 105,849 | 1,580.9 | 101.31 | 66.957 | 21,294 | 0.0 | Pass |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L22) | 211,913 | 1,489.1 | 94.72 | 142.307 | 21,294 | 65.5 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L1) | 4,252 | 1,806.7 | 140.22 | 2.353 | 21,274 | 0.2 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L2) | 4,252 | 1,816.7 | 144.00 | 2.340 | 21,274 | 0.0 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L3) | 29,359 | 1,988.4 | 129.16 | 14.765 | 21,276 | 0.0 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L4) | 29,359 | 1,987.5 | 123.55 | 14.772 | 21,276 | 0.0 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L5) | 105,842 | 1,921.9 | 112.66 | 55.070 | 21,276 | 0.0 | Pass |
| [P2-iq4-id](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L6) | 211,906 | 1,789.7 | 108.74 | 118.404 | 21,276 | 17.2 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L53) | 4,252 | 1,499.6 | 147.41 | 2.835 | 21,210 | 0.1 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L54) | 4,252 | 1,501.0 | 148.50 | 2.833 | 21,210 | 1.5 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L55) | 29,359 | 1,628.9 | 132.13 | 18.024 | 21,212 | 3.3 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L56) | 29,359 | 1,617.8 | 139.54 | 18.147 | 21,212 | 0.4 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L57) | 105,842 | 1,585.3 | 110.58 | 66.765 | 21,212 | 2.1 | Pass |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L58) | 211,906 | 1,497.7 | 112.75 | 141.485 | 21,212 | 3.8 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L61) | 4,252 | 1,503.4 | 133.07 | 2.828 | 21,300 | 0.0 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L62) | 4,252 | 1,488.3 | 139.21 | 2.857 | 21,300 | 0.0 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L63) | 29,359 | 1,629.2 | 127.67 | 18.021 | 21,302 | 9.7 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L64) | 29,359 | 1,618.9 | 131.13 | 18.135 | 21,302 | 0.2 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L65) | 105,842 | 1,585.5 | 112.96 | 66.754 | 21,304 | 1.0 | Pass |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L66) | 211,906 | 1,494.7 | 101.59 | 141.771 | 21,304 | 1.7 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L69) | 4,252 | 1,496.1 | 139.61 | 2.842 | 21,228 | 0.0 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L70) | 4,252 | 1,496.3 | 133.46 | 2.842 | 21,228 | 0.3 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L71) | 29,359 | 1,629.5 | 133.60 | 18.017 | 21,230 | 0.0 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L72) | 29,359 | 1,617.5 | 122.33 | 18.151 | 21,230 | 0.2 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L73) | 105,842 | 1,583.6 | 96.40 | 66.837 | 21,230 | 0.4 | Pass |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L74) | 211,906 | 1,494.7 | 91.52 | 141.775 | 21,230 | 0.9 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L77) | 4,252 | 1,497.0 | 140.49 | 2.840 | 21,312 | 5.5 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L78) | 4,252 | 1,492.7 | 139.45 | 2.849 | 21,312 | 0.0 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L79) | 29,359 | 1,627.2 | 133.66 | 18.043 | 21,314 | 0.5 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L80) | 29,359 | 1,622.1 | 124.70 | 18.099 | 21,314 | 2.7 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L81) | 105,842 | 1,584.6 | 104.77 | 66.794 | 21,314 | 6.1 | Pass |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L82) | 211,906 | 1,493.3 | 102.45 | 141.909 | 21,314 | 0.6 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L85) | 4,252 | 1,487.7 | 123.75 | 2.858 | 21,312 | 10.1 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L86) | 4,252 | 1,496.1 | 135.04 | 2.842 | 21,312 | 0.0 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L87) | 29,359 | 1,628.0 | 124.74 | 18.034 | 21,314 | 0.3 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L88) | 29,359 | 1,619.4 | 132.00 | 18.129 | 21,314 | 0.7 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L89) | 105,842 | 1,586.5 | 98.84 | 66.716 | 21,314 | 1.5 | Pass |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L90) | 211,906 | 1,495.9 | 99.85 | 141.656 | 21,314 | 4.2 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L93) | 4,252 | 1,497.1 | 120.78 | 2.840 | 21,228 | 0.4 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L94) | 4,252 | 1,494.8 | 139.49 | 2.845 | 21,228 | 0.1 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L95) | 29,359 | 1,627.8 | 132.19 | 18.036 | 21,230 | 0.4 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L96) | 29,359 | 1,618.8 | 129.01 | 18.136 | 21,230 | 0.3 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L97) | 105,842 | 1,585.6 | 98.95 | 66.752 | 21,230 | 12.8 | Pass |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L98) | 211,906 | 1,495.9 | 92.15 | 141.661 | 21,230 | 3.2 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L101) | 4,252 | 1,488.0 | 140.59 | 2.858 | 21,300 | 0.0 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L102) | 4,252 | 1,495.0 | 150.48 | 2.844 | 21,300 | 0.0 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L103) | 29,359 | 1,630.0 | 138.14 | 18.012 | 21,302 | 0.0 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L104) | 29,359 | 1,616.9 | 117.81 | 18.158 | 21,304 | 0.1 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L105) | 105,842 | 1,583.9 | 108.25 | 66.822 | 21,304 | 0.2 | Pass |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L106) | 211,906 | 1,493.6 | 117.50 | 141.877 | 21,304 | 2.6 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L109) | 4,252 | 1,493.8 | 137.46 | 2.846 | 21,210 | 0.0 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L110) | 4,252 | 1,486.8 | 148.33 | 2.860 | 21,210 | 6.1 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L111) | 29,359 | 1,624.9 | 124.97 | 18.068 | 21,212 | 4.7 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L112) | 29,359 | 1,618.0 | 134.30 | 18.145 | 21,212 | 0.3 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L113) | 105,842 | 1,585.0 | 114.00 | 66.776 | 21,212 | 0.1 | Pass |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L114) | 211,906 | 1,493.6 | 104.71 | 141.878 | 21,212 | 0.8 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [B0-prod-control](../../bench/qwen4/results/release/strata-server-mixed.jsonl#L4) | tools | 6/8 exact, 8 acceptable |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L5) | tools | 6/8 exact, 7 acceptable |
| [V0-A-ac85058-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L6) | agent | 123.6 tok/s median, 6/6 valid turns |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L11) | tools | 6/8 exact, 8 acceptable |
| [V1-B-0174-prod](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L12) | agent | 136.7 tok/s median, 6/6 valid turns |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L17) | tools | 6/8 exact, 6 acceptable |
| [V2-C-0174-kvfp8](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L18) | agent | 161.9 tok/s median, 6/6 valid turns |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L23) | tools | 6/8 exact, 8 acceptable |
| [V3-B2-0174-prod-rep](../../bench/qwen4/results/release/strata-server-engine-ab.jsonl#L24) | agent | 140.1 tok/s median, 6/6 valid turns |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L59) | tools | 6/8 exact, 8 acceptable |
| [A-d2off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L60) | agent | 160.8 tok/s median, 6/6 valid turns |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L67) | tools | 6/8 exact, 8 acceptable |
| [A-d2on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L68) | agent | 159.9 tok/s median, 6/6 valid turns |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L75) | tools | 6/8 exact, 8 acceptable |
| [A-d3off-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L76) | agent | 171.7 tok/s median, 6/6 valid turns |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L83) | tools | 6/8 exact, 8 acceptable |
| [A-d3on-p2](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L84) | agent | 172.2 tok/s median, 6/6 valid turns |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L91) | tools | 6/8 exact, 8 acceptable |
| [A-d3on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L92) | agent | 171.8 tok/s median, 6/6 valid turns |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L99) | tools | 6/8 exact, 8 acceptable |
| [A-d3off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L100) | agent | 171.6 tok/s median, 6/6 valid turns |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L107) | tools | 6/8 exact, 8 acceptable |
| [A-d2on-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L108) | agent | 160.0 tok/s median, 6/6 valid turns |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L115) | tools | 6/8 exact, 8 acceptable |
| [A-d2off-p1](../../bench/qwen4/server/gsq2/results/q4bench.jsonl#L116) | agent | 160.5 tok/s median, 6/6 valid turns |


## Frozen coding subset

| Run | Engine | Strict passes | Minutes | Per-task evidence |
| --- | --- | --- | --- | --- |
| qwen4-iq4xs-server | Strata historical PR #7774 | 6/6 | 58.1 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
| srv-iq4xs-id | Strata 0.1.77 Linux CUDA 12.9 (v0.2.29) | 5/6 | 35.7 | [Leaderboard](../leaderboard.md#frozen-coding-subset) |
