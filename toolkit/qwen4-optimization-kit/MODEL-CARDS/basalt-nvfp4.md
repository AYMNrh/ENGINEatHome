# Basalt NVFP4 pack (Blackwell)

**Historical benchmark; checkpoint removed.** The fastest engine measured, but rejected for agents.

## Checkpoint

| Repository @ revision | File | Bytes | SHA256 |
|---|---|---|---|
| [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) @ `03fa7457eda1` | [`Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/03fa7457eda12655d96f8aa13cfe3b5852ff6f0c/Qwen4-35B-A3B-NVFP4.basalt) |  | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` |

Engine: Basalt native Windows (`jesdga95/basalt` @ `fe03cb21`), sm_120.

## Measured

- **Format:** NVFP4 routed experts (Model Optimizer rounding from BF16, no calibration); Q6_K dense with int8
  tensor-core copies; Q8_0 n-gram table on the SSD; 46.2 GB pack.
- **With MTP (`--drafter mtp`):** decode 260.2 / 274.2 / 229.7, prefill 6,687 / 8,782 / 9,443 tok/s at 4.3K / 29K / 106K.
- **With DFlash2 (the default drafter):** 228.7 / 220.3 / 208.9.
- **Quality:** KLD 0.0662, top-1 90.06 %, perplexity ratio 1.013. This is the furthest from the reference; its dense
  projections are Q6_K.

## Known issues and limits

- Agent replay: a valid tool call on only 1 of 10 turns.
- The tool suite scored 29/32 (refusals).
- Re-packing other quantizations needs about 80 GB free.
- Speed is real, but unusable for tool-driven agents as measured.
