# UD-Q8_K_XL + Q8_0 Engram (quality reference)

**Reference only.** Not served: too large for either machine with Strata.

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) | 40,530,169,952 | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | (Q8_0 Engram)

## Measured

- **Format:** Q8_0 experts; BF16 attention, GDN, shared-expert and MTP projections.
- **Reference perplexity** 5.9329-5.9442 on the 64 × 512 mixed corpus, depending on the engine.
- **Why not BF16:** a BF16 GGUF is 105 GiB; it did not fit on disk. Q8_0 is typically 0.001-0.003 KLD from BF16, an order
  of magnitude below the differences measured here.

## Known issues and limits

- Serving it with Strata needs about 79 GB of disk during conversion, and its 31.9 GiB expert arena exceeds the
  desktop's commit budget.
- With llama.cpp: 31.9 tok/s decode.
