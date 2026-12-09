# Ternary Bonsai 2 27B PQ2_0

**Historical benchmark; checkpoint removed.** Run 2026-11-16/17 with Prism llama.cpp b12128 and the DeepSeek Harness at 256K on the six frozen SWE-bench tasks, three attempts each: 8/18 strict, 12/18 graded patches, 244.9 task minutes (Strata Coder: 18/18 in 74.0). The local file is gone; the revision used at benchmark time was not recorded, so the listed revision is upstream main (last changed 2026-11-04, before the benchmark) with the same file name.

- **Architecture** Ternary Bonsai 2, 27B dense
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** PQ2_0 ternary GGUF
- **Routed experts** Dense model
- **Dense weights** PQ2_0 ternary mixture

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) · `839bd57023c1558945afea70a74fa83c054f35f9` | [`Ternary-Bonsai-2-27B-PQ2_0.gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-PQ2_0.gguf) | `3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1` |


## Reproduction

[Commands and benchmark conditions](../bonsai-dsh-256k-20261117.md) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.
