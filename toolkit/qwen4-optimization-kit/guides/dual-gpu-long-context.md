# Long context on two GPUs (32K to 1M)

How far Qwen4-35B-A3B's context can go on 2x RTX 5070 Ti 16 GB + 32 GB RAM, what each step costs per card, and how to
get there without fooling yourself.

> **Status.** The numbers on this page are **estimates** from `dual_gpu_plan.py` (±15 %), built on measured KV sizes
> and our single-GPU runs. **No two-GPU split has been run by us at any context, and 1M on 2x 16 GB + 32 GB RAM is an
> UNTESTED TARGET.** What exists: our single-GPU 1M runs (1,020,043 tokens on one RTX 5070 Ti with 64 GB RAM, Q4_0 KV,
> needles found, 83 tok/s; 979,629 tokens on the 22 GB RTX 2080 Ti with 32 GB RAM, 76 tok/s) [MEASURED, 1 GPU], and the
> engine documentation's 1,035,830-token needle on V100s (INT8 KV, 20,480-token window) [DOC]. The single 5070 Ti run
> needed ~48 GiB of host memory, which is exactly what a 32 GB machine lacks and what the split is meant to avoid.
> Single-GPU long-context background: [long-context.md](long-context.md).

## Why a split is the long-context mode

Qwen4 keeps a growing KV only in its 10 full-attention layers; the other 30 linear-attention layers keep a fixed-size
state. Per token, over the 10 layers: **INT8 10,560 B, q4_0 5,760 B, k8v4 8,160 B, fp16 20,480 B** [DOC/MEASURED].

- **One card** must hold the whole model (minus experts in RAM) plus the KV, or stream the KV from pinned RAM (a window):
  on 16 GB that pushes experts out of VRAM as context grows.
- **Two instances (Mode A)** each need their own KV and their own host memory: on 32 GB RAM that stops at ~256K per
  instance (estimate).
- **A split (Mode C)** divides the layers, so each card holds only its layers' share of the KV and of the experts, and
  the host stays at ~5 GiB.

## Per-card KV and residency (Mode C, display on GPU 0, Windows, estimates)

`auto` gives GPU 0 (display) ≈ 19 layers and GPU 1 ≈ 21 layers + head + MTP drafter.

| Context | KV type | KV total | KV GPU 0 / GPU 1 | Experts on the GPUs | Host RAM (process) | Planner |
|---|---|---|---|---|---|---|
| 32,768 | int8 | 0.3 GiB | 0.2 / 0.2 | 100 % / 100 % | ~5 GiB | OK |
| 131,072 | int8 | 1.3 GiB | 0.6 / 0.7 | 100 % / 100 % | ~5 GiB | OK |
| 262,144 | int8 | 2.6 GiB | 1.3 / 1.4 | 100 % / 100 % | ~5 GiB | OK |
| 524,288 | int8 | 5.2 GiB | 2.5 / 2.8 | 100 % / 100 % | ~5 GiB | OK |
| 1,048,576 | int8 | 10.3 GiB | 5.0 / 5.6 | 90 % / 97 % | ~5.7 GiB | OK (tight) |
| 1,048,576 | q4_0 | 5.6 GiB | 2.7 / 2.9 | 100 % / 100 % | ~5 GiB | OK |
| 1,048,576 | int8, window 20,480 | 10.3 GiB (10.2 in RAM) | 0.1 / 0.1 | 100 % / 100 % | ~15.4 GiB | OK |

Compare Mode A (each instance on its own card, window 20,480): host ~17.3 GiB at 256K, ~22.6 GiB at 512K (over budget),
~33 GiB at 1M (impossible on 32 GB).

Reproduce or adapt: `python skills/multi-gpu-optimization/scripts/memory-estimation/dual_gpu_plan.py --contexts 32768
131072 262144 524288 1048576 [--kv q4_0] [--display-gpu -1] [--os linux] [--ram-avail-gib X]`.

Beyond memory, also budget **time**: prefill of a 1M-token prompt at a few thousand tokens per second takes minutes
(our single-card 29K prefill: ~6,500 tok/s; long-prompt speed falls with depth). Decode falls with depth too (server
IQ4_XS, one card, all experts resident: 137 tok/s at 4.3K, 101 at 213K).

## The ladder (progressive validation)

Mode file `dual-gpu-max-context.json`, mode `single-long`, port 8099, id `qwen4-gsq-long`. Each rung must pass before the
next. Arm the watchdog on the engine PID for every rung.

| Rung | Command | Pass criteria |
|---|---|---|
| 0. 256K load | `multi_serve.py up MODES/dual-gpu-max-context.json --stage 0` | log shows the layer split and KV on both cards (the KV placement line says the whole KV is on the GPUs with `kv-resident 0`); per-GPU memory within 15 % of the table; host ~5 GiB |
| 1. 256K use | `q4bench.py --url http://127.0.0.1:8099 --depths 32768,131072,250000` | needles exact; decode, prefill and TTFT recorded; no swap; ≥ 2 GiB RAM available |
| 2. 512K | `multi_serve.py switch MODES/dual-gpu-max-context.json --stage 1`, then `--depths 500000` | as above at depth ~500K; GPU memory stable after the request |
| 3. 1M q4_0 | `switch ... --stage 2`, then `--depths 1000000` | needle exact at ~1M; a real question about a long document answered correctly; memory stable |
| 3b. fallback | override `kv-resident=20480` (window) | if a card runs short: host rises to ~10-15 GiB, decode slower; same checks |
| 4. Soak | an hour of real long-document work | no growth in memory, no crash |

Stop at the first rung that fails and use the previous one as the daily setting. Record each rung with the report template
in [benchmarking.md](../skills/multi-gpu-optimization/references/benchmarking.md). Only a passed rung may be described as
working "on this machine".

Notes:

- A load test proves only that memory was allocated. Long context is validated by **filled** prompts at that depth with
  correct answers.
- q4_0 KV halves KV memory but is lower fidelity than INT8. Check quality (needle and a real question) at the depth you
  will use; prefer INT8 at 512K if it fits.
- Clients must know the limit: set OpenCode's `limit.context` to the active rung's capacity
  ([opencode-integration.md](opencode-integration.md)); the server refuses longer prompts with HTTP 400.
- The `yarn-orig-ctx 1048576` setting in the kit profiles is the model's native RoPE range, not an allocation.
