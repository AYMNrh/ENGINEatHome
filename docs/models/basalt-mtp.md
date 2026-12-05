# Desktop Basalt NVFP4 + MTP

**Historical benchmark; checkpoint removed.** Fastest fixed-prompt decode in this benchmark; replay attempted valid tools on only 1/10 turns. Basalt KLD was measured on the shared pack, independent of the headline MTP replay.

- **Architecture** Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table
- **Hardware** RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5
- **Quantization** Official Basalt NVFP4 pack
- **Routed experts** NVFP4 routed experts
- **Dense weights** Q6_K dense and INT8 tensor-core copies

## Checkpoints

| Upstream / revision | File | SHA256 |
| --- | --- | --- |
| [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) Â· `03fa7457eda12655d96f8aa13cfe3b5852ff6f0c` | [`Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/03fa7457eda12655d96f8aa13cfe3b5852ff6f0c/Qwen4-35B-A3B-NVFP4.basalt) | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` |


## Reproduction

[Commands and benchmark conditions](../qwen4-reproduction.md) Â· [Methodology](../qwen4-reproduction.md) Â· [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.

## Distribution fidelity

| Reference comparison | Mean KLD â†“ | Top-1 â†‘ | Perplexity |
| --- | --- | --- | --- |
| [basalt-nvfp4](../../bench/qwen4/results/release/quality.json) | 0.066160 | 90.060 | 6.010300 |


## Inference

| Capture | Engine Â· allocated context Â· KV Â· MTP Â· Engram | Startup s | GPU slots / 29K hit % | Peak RAM / Windows commit GiB | SSD R/W | Swap or page-outs |
| --- | --- | --- | --- | --- | --- | --- |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L6) | Basalt native Windows Â· `fe03cb21` Â· 262,144 ctx Â· int8 KV Â· MTP (engine default depth) MTP Â· Q8_0 read-only SSD | 27 | â€” / â€” | 46.57 / 92.0 | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L6) | 4,254 | 6,686.6 | 260.17 | 0.636 | 15,183 | 14.7 | Pass |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L7) | 29,356 | 8,782.1 | 274.15 | 3.343 | 15,185 | 16.2 | Pass |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L8) | 105,828 | 9,442.7 | 229.65 | 11.207 | 15,183 | 17.8 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L9) | tools | 7/8 exact, 8 acceptable |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/basalt-desktop.jsonl#L10) | agent | 315.4 tok/s median, 1/10 valid turns (excluded from headline ranking) |
| [E7b-basalt-nvfp4-mtp](../../bench/qwen4/results/release/quick-eval.jsonl#L7) | short-eval | Instruction 23/24; code 20/20; tools 29/32 |
