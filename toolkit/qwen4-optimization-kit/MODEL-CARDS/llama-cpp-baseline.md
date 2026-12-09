# llama.cpp baselines (b12977)

**Historical baseline.** Superseded by Strata for this model.

## Checkpoint

Engine: llama.cpp b12977 (`1579b0254`), Flash Attention, experts of layers 16-39 on the CPU (desktop Q4_K_XL); server UD-IQ3_XXS with the Engram on the CPU.

## Measured

- **Server, UD-IQ3_XXS, 2080 Ti 175 W:** 75-76 tok/s at empty context. With q8_0 KV it fell to 70.4 / 56.2 / 42.5 at
  8K / 32K / 64K (dense masked attention dequantizes every KV cell per token). An mmap Engram on a cold page cache gave
  26.5 tok/s with 1,725 major faults.
- **Desktop, UD-Q4_K_XL:** prefill 2,711 / 2,700 / 2,624 tok/s and decode 62.1 / 59.7 / 58.1 at 0 / 32K / 64K
  (`llama-bench`).
- **Q8_K_XL reference on the desktop:** tg 31.9, pp 333 tok/s (experts of layers 8-39 on the CPU).

## Known issues and limits

- At the time, its Qwen4 QSA implementation was dense-masked, not sparse.
- Strata was 1.5-2.8x faster.
- Still the tool used for stored-weight KLD measurement (`llama-perplexity`).
