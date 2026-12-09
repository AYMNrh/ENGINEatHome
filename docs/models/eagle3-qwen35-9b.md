# EAGLE-3 Qwen3.5 9B head

**Historical benchmark; checkpoint removed 2026-12-09.** Cross-model drafter tried with the Ornith 1.5 9B target (2026-11-13): 51.8 decode tok/s at 64K with 4.95 % of proposals accepted on the code prompt, slower than drafting off (89.8); the edit run was skipped. The result applies to this target pairing only.

- **Architecture** EAGLE-3 draft head trained for Qwen3.5 9B
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Q8_0 community GGUF
- **Routed experts** Drafter (no routed experts)
- **Dense weights** Q8_0

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [dobriak/Eagle3-Qwen3.5-9B](https://huggingface.co/dobriak/Eagle3-Qwen3.5-9B) · `ceaaaed6a006ba661a133b05225ab9439009cc8b` | [`Eagle3-Qwen3.5-9B-Q8_0.gguf`](https://huggingface.co/dobriak/Eagle3-Qwen3.5-9B/blob/ceaaaed6a006ba661a133b05225ab9439009cc8b/Eagle3-Qwen3.5-9B-Q8_0.gguf) | `303f3ed518207abe8679fda382828141083800b02dc6e06688631d4a3d508a76` |


## Reproduction

[Commands and benchmark conditions](../ornith-9b-testing-20261113.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.
