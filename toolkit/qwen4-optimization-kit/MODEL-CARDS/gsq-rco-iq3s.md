# GSQ-RCO IQ3_S (ISTA-DASLab)

**Measured, not adopted** (server, 2026-12-09). The checkpoint was removed after testing.

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) @ `57c1c9fe6aeb` | [`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 16,613,949,728 | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |

## Measured

- **Fit:** the whole model fits in VRAM on the 2080 Ti (16.9 GB; 19.6 GB with the whole 256K int8 KV).
- **Speed (identical settings):** decode 125 / 115 / 104 / 101 tok/s at 4.3K-213K, 7-12 % below IQ4_XS.
- **Quality:** runtime KLD 0.0929, top-1 88.1 %, perplexity ratio 1.003.
- **Tools:** 32/32 on the tool suite.

## Known issues and limits

- Slower than IQ4_XS on Turing.
- No coding evaluation was run: judged too slow after the speed results.
- On a 16 GB card it would sit between IQ3_XXS and IQ4_XS in residency. That combination was not measured.
