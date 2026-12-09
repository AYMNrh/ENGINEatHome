# single-long: GSQ split over both GPUs for long documents (Mode C)

**Status: PROPOSED; 1M context is an UNTESTED TARGET.** Mode file: `dual-gpu-max-context.json`, port 8099,
model id `qwen4-gsq-long`, three stages.

| Stage (`--stage N`) | Context | KV | KV per card (GPU0 / GPU1, est.) | Experts on GPU (est.) | Host (est.) |
|---|---|---|---|---|---|
| 0 | 262,144 | int8, all on the GPUs (`--kv-resident 0`) | 1.3 / 1.4 GiB | 100 % | ~5 GiB |
| 1 | 524,288 | int8, all on the GPUs | 2.5 / 2.8 GiB | 100 % | ~5 GiB |
| 2 | 1,048,576 | q4_0, all on the GPUs | 2.7 / 2.9 GiB | 100 % | ~5 GiB |
| 2 (fallback) | 1,048,576 | q4_0 with a 20,480 window (`kv-resident=20480`) | ~0.1 / 0.1 GiB | 100 % | ~10.5 GiB |

Other settings as `single-fast`, plus `--vram-reserve-mib 1024`. MTP depth 2 with lookup off won on fresh long prompts
in our server A/B (IQ4_XS, 2080 Ti).

Evidence: KV sizes per token [DOC/MEASURED]; a 1,035,830-token needle found by Strata on V100s with int8 KV and a
20,480 window [DOC]; our own single-GPU runs reached ~1M with Q4_0 KV: 1,020,043 tokens on one RTX 5070 Ti with **64 GB** RAM (Q6+BF16 mix, Strata 0.1.74, 48 GiB host private memory, needles found, 83 tok/s decode) and 979,629 tokens on the RTX 2080 Ti 22 GB with 32 GB RAM (IQ4_XS, 0.1.77, needles found, 76 tok/s) [MEASURED, 1 GPU]. **No two-GPU split has been run by us, at any context.** Follow the ladder in `guides/dual-gpu-long-context.md`; do not skip a stage.

q4_0 KV is lower fidelity than int8: check a needle and a real document question at each stage, not only that it loads.
