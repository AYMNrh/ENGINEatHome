# Desktop Basalt NVFP4 + DFlash2

**Historical benchmark; checkpoint removed.** The default DFlash2 drafter used the same weight pack and only 1/10 replay turns made a valid tool call.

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
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L1) | Basalt native Windows Â· `fe03cb21` Â· 262,144 ctx Â· int8 KV Â· DFlash2 (default) MTP Â· Q8_0 read-only SSD | 59 | â€” / â€” | 46.67 / 91.8 | â€” | â€” |


| Capture | Actual prompt | Prefill tok/s | Decode tok/s | TTFT s | Peak VRAM MiB | SSD read MiB | Retrieval / validity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L1) | 4,255 | 6,091.0 | 228.69 | 0.699 | 15,183 | 110.8 | Pass |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L2) | 29,357 | 8,525.3 | 220.34 | 3.444 | 15,189 | 436.8 | Pass |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L3) | 105,829 | 9,694.7 | 208.86 | 10.916 | 15,183 | 1333.8 | Pass |


## Tool calls and replay

| Capture | Check | Outcome |
| --- | --- | --- |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L4) | tools | 7/8 exact, 8 acceptable |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/basalt-desktop.jsonl#L5) | agent | 353.9 tok/s median, 1/10 valid turns (excluded from headline ranking) |
| [E7a-basalt-nvfp4-df2](../../bench/qwen4/results/release/quick-eval.jsonl#L6) | short-eval | Instruction 23/24; code 20/20; tools 29/32 |
