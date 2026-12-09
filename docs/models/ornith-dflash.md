# Ornith 1.5 9B DFlash drafter

**Historical benchmark; checkpoint removed 2026-12-09.** DFlash drafter for Ornith 1.5 9B Uncensored Q5_K_M on llama.cpp b12110 (2026-11-13): at 64K fresh input, depth 8 averaged 136.5 decode tok/s across two synthetic coding prompts versus 89.9 with drafting off (one run per cell). The target GGUF publisher was unverified; speed only, coding quality not scored.

- **Architecture** DFlash block drafter for Ornith 1.5 9B
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Q4_K_M community GGUF
- **Routed experts** Drafter (no routed experts)
- **Dense weights** Q4_K_M

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [abenzerps/Ornith-1.5-9B-DFlash-GGUF](https://huggingface.co/abenzerps/Ornith-1.5-9B-DFlash-GGUF) · `4ba29c7a17fb17ba07deb79e25ebdeb00fd01e01` | [`Ornith-1.5-9B-DFlash-Q4_K_M.gguf`](https://huggingface.co/abenzerps/Ornith-1.5-9B-DFlash-GGUF/blob/4ba29c7a17fb17ba07deb79e25ebdeb00fd01e01/Ornith-1.5-9B-DFlash-Q4_K_M.gguf) | `a6730c2bc06cd855946decd88ac392c413f74cdfe25903ec5dd6b922c2c173e1` |


## Reproduction

[Commands and benchmark conditions](../ornith-9b-testing-20261113.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.
