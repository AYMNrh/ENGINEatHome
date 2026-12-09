# GSQ-RCO IQ3_XXS (ISTA-DASLab)

**Recommended on the 16 GB desktop** (`desktop-gsq-fast`). **Rejected on the 22 GB Turing server.**

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) @ `57c1c9fe6aeb` | [`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `85a51187d937` | [`UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | (Q8_0 Engram)
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `400b9113d44d` | [`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` | (2026-12-07 MTP)

## Measured

- **Format.** Experts IQ1_M-IQ3_S per layer, chosen by RCO search; 11.3 GiB of experts. The published allocation is
  preserved exactly by Strata's conversion (911/911 tensor types).
- **Desktop (5070 Ti, 0.1.77, MTP 1207 depth 2, lookup off, Q8_0 Engram direct):**
  - decode 288 / 270-271 tok/s at 4.3K / 29K;
  - 79 % of experts on the GPU, 99.3 % hit rate;
  - VRAM 14.1 GB; engine RAM 21.6 GiB.
- **Desktop coding (six frozen SWE-bench Verified tasks, one attempt each):** 6/6 strict in 28.1 min. Q4_K_XL at identical
  settings: 6/6 in 42.6 min.
- **Server (2080 Ti, identical settings):** decode 130 / 121 / 100 / 102 tok/s at 4.3K-213K (IQ4_XS: 142 / 126 / 113 /
  109); coding 6/6 in 52.5 min against IQ4_XS's 5/6 in 35.7 min; 19.6 vs 17.3 Wh per solved task.
- **Quality:** KLD 0.118 (Q8_0 Engram) / 0.120 (IQ4_NL Engram); top-1 87.0 %; perplexity ratio 1.009.

## Known issues and limits

- **Wins** where it raises expert residency (16 GB cards).
- **Loses** where everything already fits, or where IQ1-IQ3 kernels are slow (Turing).
- About 2.9x the KLD of Q4_K_XL.
- Declined the `bash` tool on 2-3 of 32 short test prompts (0 refusals in the coding runs).
- 2 invalid tool calls in 311 during the coding run, both recovered.
- The repository's own engram is BF16 (41 GB). We used Unsloth's Q8_0/IQ4_NL tables, which carry identical PLE metadata.
  The Engram precision is about 2 % of GSQ's error.
