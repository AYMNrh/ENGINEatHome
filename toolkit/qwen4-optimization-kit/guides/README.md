# Technical guide

How the optimizations work, why they helped (or did not), and how to adapt them. Read [QUICKSTART.md](../QUICKSTART.md)
first if you only want a working endpoint.

| Topic | Guide |
|---|---|
| Quantization formats, GSQ-RCO, why lower bits can be faster or slower depending on the GPU | [model-selection.md](model-selection.md) |
| Expert placement, expert cache, Engram, memory accounting on Windows and Linux | [memory-optimization.md](memory-optimization.md) |
| KV cache, sparse attention, allocated vs populated context, prefix caching, 1M tokens | [long-context.md](long-context.md) |
| MTP, draft depth, DFlash2, prompt lookup, acceptance | [speculative-decoding.md](speculative-decoding.md) |
| Custom Q6 experts + BF16 dense, selective BF16, the fidelity decomposition | [mixed-precision.md](mixed-precision.md) |
| Native Windows on Blackwell, WSL2 pitfalls, WDDM | [windows-blackwell.md](windows-blackwell.md) |
| Native Linux on Turing, sm_75, BF16 through FP16, memlock, power | [linux-turing.md](linux-turing.md) |
| Evaluating agentic coding honestly | [agentic-coding.md](agentic-coding.md) |
| Symptoms, diagnostics, fixes | [troubleshooting.md](troubleshooting.md) |
| Qualifying a new engine release or model before promoting it | [engine-upgrades.md](engine-upgrades.md) |

### Two GPUs, hosting and clients

Dual-GPU material is **PROPOSED** (derived from single-GPU measurements, engine documentation and a third-party report;
not run on a two-GPU machine by us). Each guide labels its evidence.

| Topic | Guide |
|---|---|
| From two RTX 5070 Ti + 32 GB RAM to a working endpoint, step by step, with the validation stages | [dual-5070ti-quickstart.md](dual-5070ti-quickstart.md) |
| Running the model as an OpenAI-compatible service: Task Scheduler, systemd, keys, gateway, health, restarts, mode switching, rollback, client examples | [hosting-openai-api.md](hosting-openai-api.md) |
| OpenCode configuration: per-GPU model entries, context vs output vs compaction, current and legacy schema | [opencode-integration.md](opencode-integration.md) |
| Using the GPU machine from a laptop: SSH tunnel, Tailscale, LAN, reverse proxy, firewall | [remote-access.md](remote-access.md) |
| Long context split over two cards: per-GPU KV at 32K-1M, the validation ladder | [dual-gpu-long-context.md](dual-gpu-long-context.md) |
| Several coding agents: worktrees, reviewer, planner, test writer, tasks per hour | [multi-agent-coding.md](multi-agent-coding.md) |
| Method for any multi-GPU machine (skill) | [../skills/multi-gpu-optimization/SKILL.md](../skills/multi-gpu-optimization/SKILL.md) |

## The model in one page

Qwen4-35B-A3B is a hybrid mixture-of-experts model. The figures below come from the GGUF headers.

- **40 layers**, in ten repeats of three **Gated DeltaNet** (linear-attention / recurrent) layers followed by one
  **QSA sparse-attention** layer. Only 10 layers keep a KV cache.
- **256 routed experts per layer, top-8 active, plus 1 shared expert.** Hidden size 2048. About 3B parameters are active
  per token out of a nominal 35B. GGUF tools report about 56B "parameters" because they also count the Engram table; that
  is a storage count, not the active size.
- **QSA attention:** 16 query heads and 2 KV heads of dimension 256, plus a 4-head x 128 indexer. Each token attends to a
  top-k budget of 2,048 selected positions, so attention cost is roughly flat with context. Native context is 1,048,576
  tokens.
- **Engram** (`per_layer_token_embd`): a 128 x 160,003,584 n-gram embedding table, looked up per token on the CPU side.
  It is separate from the main quantization. Sizes: IQ4_NL 10.7 GiB, Q5_1 14.3, Q8_0 20.3, BF16 38.1.
- **MTP:** one extra transformer block (`blk.40`) trained to predict the next tokens. It drives speculative decoding.
- **Hyper-connections** (`hc_*`) and merged projections (`attn_qkv_gate`, `ssm_beta_alpha`), which Strata splits in its
  trunk view.

| Quant (Unsloth, shard 1) | Routed experts | Dense (attention, GDN, HC, shared, head, embed) | MTP block | Shard 1 |
|---|---|---|---|---|
| UD-IQ3_XXS | 13.20 GiB | 2.37 | 0.45 | 16.02 |
| UD-IQ4_XS | 16.25 | 2.30 | 0.55 | 19.10 |
| UD-Q4_K_M | 18.77 | 2.71 | 0.55 | 22.03 |
| UD-Q4_K_XL | 19.92 | 2.54 | 0.55 | 23.01 |
| UD-Q5_K_M | 21.95 | 2.54 | 0.66 | 25.15 |
| UD-Q6_K | 23.55 | 2.79 | 0.85 | 27.17 |
| GSQ-RCO IQ3_XXS (ISTA-DASLab) | 11.3 | ~2.4 | in file | 14.47 |

`scripts/conversion/gguf_breakdown.py <url-or-file>` prints this breakdown for any GGUF from its header alone, over HTTP
range requests, without downloading the file.

## Why decode speed is mostly a memory problem

Each token reads the 8 active experts of every layer, plus the dense weights. With about 3B active parameters, the GPU
needs roughly 1.5-2 GB of weight reads per token at 4-bit. Bandwidth (896 GB/s on the 5070 Ti, 616 GB/s on the 2080 Ti)
therefore caps decode at a few hundred tokens/s before speculation. Any expert that is *not* in VRAM has to come over PCIe
(up to about 50 GB/s on PCIe 5 x16, about 13 GB/s on PCIe 3) or be computed on the CPU, which is far slower. So:

1. **Expert residency** decides whether you are bandwidth-bound or PCIe-bound. It is the first thing to optimize.
2. **Speculative decoding** (MTP) multiplies the useful tokens per weight read: 2.3-2.8 tokens per verify step here.
3. **Kernel efficiency per format** decides the rest. The same bytes in IQ1/IQ2/IQ3 formats can be slower per byte than
   IQ4_XS or Q4_K on an older GPU.
