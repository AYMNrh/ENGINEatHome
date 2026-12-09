# Unsloth UD-IQ4_XS

**Recommended on the 22 GB server** (`server-iq4xs`, `server-long-context`).

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | (IQ4_NL Engram)
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `400b9113d44d` | [`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` | (2026-12-07 MTP)

## Measured

- **Format:** experts 16.25 GiB (all 10,240 slots resident on a 22 GB card); dense 2.30 GiB.
- **Production (0.1.77, MTP depth 3, lookup on, IQ4_NL Engram locked, int8 KV):**
  - decode 137.2 / 128.4 / 101.8 / 101.2 tok/s at 4.3K / 29K / 106K / 213K;
  - agent replay 172 tok/s;
  - VRAM 21.3 GB; engine RSS ≤ 23.1 GiB.
- **Depth 2 without lookup:** 147.9 / 133.2 / 112.3 / 108.7, agent 160.5 (long-document alternative).
- **1M (q4_0 KV):** 979,629 tokens at 76.4 tok/s decode, TTFT 17.5 min, needles found; RSS 26.8 GiB.
- **Coding:**
  - 5/6 in 35.7 min (0.1.77, identical-settings run); the miss was a tool call written as text;
  - 6/6 in 58.1 min historically (ac85058 engine).
- **Quality:** KLD 0.055, top-1 91.0 %; correctness gate 36/36 fence answers, 6/6 parallel calls, 0 parser failures.

## Known issues and limits

- Fidelity is below Q4_K_XL (KLD 0.055 vs 0.041). It is the best fit for a 22 GB card, not the most accurate weights.
- `--ple-io ram` needs memlock unlimited; otherwise the Engram is silently unlocked.
