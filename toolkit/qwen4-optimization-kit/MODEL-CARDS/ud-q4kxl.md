# Unsloth UD-Q4_K_XL

**Alternative on the 16 GB desktop** (`desktop-q4kxl`); the previous desktop default until 2026-12-09.

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | (Q8_0 Engram)
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `400b9113d44d` | [`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` | (2026-12-07 MTP)

## Measured

- **Format:** experts 19.92 GiB (Q4_K/Q5_K with Q6_K exceptions); dense 2.54 GiB.
- **0.1.77, MTP 1207 depth 2, lookup off, Q8_0 Engram direct:** decode 207 / 203-204 tok/s at 4.3K / 29K; 4,335 expert
  slots (42 %); VRAM 14.1 GB; engine RAM 26.5 GiB.
- **Coding (identical settings to GSQ):** 6/6 in 42.6 min, 0 invalid tool calls.
- **Historical:**
  - 0.1.74 dedicated desktop: decode 197 / 202 / 174 at 4.3K / 29K / 106K;
  - WSL2 vs native: 147 / 150 / 129 vs 159 / 155 / 144;
  - 811,392-token prompt at 96.7 tok/s (mmap Engram, desktop under normal load).
- **Quality:** KLD 0.041 (Q8_0 Engram) / 0.042 (IQ4_NL); top-1 92.5 %.

## Known issues and limits

- **Server:** a converted trunk was tested and rejected (VRAM).
- **Desktop:** its higher RAM need (+5 GiB vs GSQ) put peak commit at 92.7 GiB, and an idle app had to be stopped.
- **Historical runs:** failed `sphinx-10449` twice (one run edited a test to match a wrong fix); passed it under controlled
  settings.
