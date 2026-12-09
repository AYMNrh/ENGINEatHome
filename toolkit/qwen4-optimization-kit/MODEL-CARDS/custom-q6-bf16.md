# Custom Q6_K experts + BF16 dense (MIX-Q6E-BF16D)

**Alternative: maximum fidelity** (`desktop-max-intelligence`, `desktop-max-context`). Built locally; no upstream file.

## Checkpoint

Built from:

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf) | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | (base)
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | 40,530,169,952 | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` | (donor; 300 tensors read by range)
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | (Q8_0 Engram)

Recipe: [guides/mixed-precision.md](../guides/mixed-precision.md); `convert_qwen4.py --model mixq6`.

## Measured

- **Quality:** **KLD 0.0236, top-1 94.33 %**, the best measured. For comparison: Q8_0 0.0285; Q6_K_XL 0.0308.
- **Desktop (0.1.74, old MTP, lookup on):**
  - decode 148.8 / 151.5 / 143.4 tok/s at 4.3K / 29K / 106K with a 512 MiB reserve; 142.4 / 142.6 / 134.8 with 1024 MiB;
  - 2,257-2,509 expert slots.
- **0.1.77, no speculation:** 102-109 tok/s.
- **Coding:** 6/6 in 54.0 min (0.1.74, older MTP), with no existing test lines changed.
- **1M context (q4_0 KV, Q8_0 Engram direct):** 1,020,043 tokens, prefill 2,790 tok/s, TTFT 366 s, decode 83.1, needles
  found.
- **Memory:** VRAM 15.3 GB; engine private 47 GiB; peak commit 89-91 GiB; 92.2 GiB at 1M.

## Known issues and limits

- The slowest profile.
- Needs a dedicated machine: a busy desktop pushed commit to 98 GiB, and the watchdog stopped its runtime-KLD pass.
- About 123 GB of disk during preparation.
- Not re-validated with the 2026-12-07 MTP on 0.1.77.
