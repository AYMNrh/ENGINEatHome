# Memory planning for several GPUs

Plan every card and the host **separately**, per process, before loading anything. The tool is
`scripts/memory-estimation/dual_gpu_plan.py`; this page explains what it adds up and why. Single-GPU basics (expert
cache vs arena vs resident mode, Engram, KV types, Windows commit) are in the local-llm-optimization skill and
[guides/memory-optimization.md](../../../guides/memory-optimization.md).

## Per-GPU budget

```
usable VRAM (e.g. 16,303 MiB = 15.92 GiB on an RTX 5070 Ti)
  - display share           (only the card driving a monitor; Windows ~1.9 GiB measured, Linux ~0.5)
  - reserve                 (--vram-reserve-mib; 1 GiB on the display card, 0.5 on the other)
  - CUDA context + workspace (single process: ~0.7 GiB MEASURED; split: ~2 GiB per card DOC)
  - dense weights           (independent: ALL of them on every card; split: this card's share of layers)
  - MTP drafter + head      (independent: on every card; split: last card only, ~0.8 GiB)
  - KV on this card         (independent: the whole KV or its window; split: this card's layers' share)
  = room for routed experts  -> residency = room / experts on this card (capped at 100 %)
```

Two consequences people miss:

- **Mode A duplicates the fixed cost.** Each instance pays the dense weights (2.4 GiB for GSQ), the drafter, the CUDA
  context and its own KV. Each card in Mode A holds exactly what a single-card setup holds (less on the display
  card); the pair never holds "32 GB of model".
- **A split divides it.** Each card holds about half the dense weights and half the KV, so most of the second card
  becomes expert room. That is why Mode B keeps every GSQ expert on a GPU where Mode A keeps ~79 % on the display card.

## Host budget (per process, then summed)

```
host RAM per engine process =
    experts kept in RAM     (arena mode: ALL experts, pinned; resident mode: only those no card caches)
  + KV in pinned RAM        (only with a KV window: --kv-resident N < context)
  + conversation cache      (--conversation-cache-mib; the default sizes itself from free RAM, up to 8 GiB!)
  + Engram copy             (--ple-io ram: a private locked copy per process; --ple-io direct: read from the SSD, ~0)
  + process overhead        (~4.5 GiB MEASURED on our desktop run besides experts and KV)
total = sum over processes  + the OS and the user's apps (measure "available" at rest)
```

- **Nothing is shared between processes** unless the engine says so. Two instances = two overheads, two conversation
  caches, two complements of experts, and two Engram copies if `--ple-io ram`.
- Keep **≥ 2 GiB available** at all times (the single-GPU skill's rule); the planner budgets `available - 2 GiB`.
- **Windows commit:** WDDM charges each card's allocation to commit, on top of private host memory. Check
  `commit limit - committed at rest` (the audit prints both) against the planner's `commit~` column plus 1.5 GiB.
  A 32 GB machine with a small page file can be commit-limited long before RAM runs out.
- **Linux:** pinned memory needs `memlock` (`LimitMEMLOCK=infinity` in the service); any swap activity during
  inference invalidates the run.

## Choosing host-side options on a 32 GB machine

| Option | 32 GB guidance | Why |
|---|---|---|
| Expert mode | `--resident-experts` for Mode A and splits | an arena pins ALL experts per process (GSQ 11.3 GiB; our desktop arena run used 18.6 GiB working set MEASURED). Two arenas do not fit. |
| Engram | `--ple-io direct` (Q8_0 read from the SSD) | `ram` locks 10.7-20.3 GiB per process |
| Conversation cache | set it explicitly: 512 MiB per instance (A), 1 GiB (split) | the automatic size can take up to 8 GiB per engine |
| KV | all on GPU when the cards have room; a window (`--kv-resident 20480`) otherwise | a window moves the rest of the KV into pinned RAM, per process |
| `replica_shared_arena` | only if you need an arena with `--replicas` | one shared arena; arena mode only, incompatible with `--resident-experts` [DOC] |

Caveat [MEASURED]: on our Windows desktop (64 GB, busy interactive session) resident mode was a poor fit because its
complement competed for scarce commit; the arena worked better **there**. On 32 GB with two processes the arena is not
an option, so resident mode is PROPOSED here and must be checked in stage 2.

## Planner output for 2x RTX 5070 Ti, 32 GB, Windows, display on GPU 0, 24 GiB available (PROPOSED estimates)

`python dual_gpu_plan.py --contexts 32768 131072 262144 524288 1048576` (GSQ IQ3_XXS, INT8 KV, Q8_0 Engram direct,
resident experts). Estimates are ±15 %. "OK" means "candidate for a load test", nothing more.

**Mode A (one instance per GPU):**

| Context | KV placement | GPU 0 experts on GPU | GPU 1 experts on GPU | Host total | Verdict |
|---|---|---|---|---|---|
| 32K | window 20480 | 79 % | 100 % | 12.7 GiB | OK |
| 128K | window | 79 % | 100 % | 14.7 GiB | OK |
| 128K | all on GPU | 69 % | 90 % | 14.7 GiB | OK |
| 256K | window | 79 % | 100 % | 17.3 GiB | OK |
| 512K | window | 79 % | 100 % | 22.6 GiB | NO (host) |
| 1M | any | | | > 31 GiB | NO |

**Mode B/C (one model split, GPU 0 ≈ 19 layers, GPU 1 ≈ 21 layers + head + MTP):**

| Context | KV | KV per card (GPU0 / GPU1) | Experts on GPU | Host total | Verdict |
|---|---|---|---|---|---|
| 32K | all on GPU | 0.2 / 0.2 GiB | 100 % / 100 % | 5.0 GiB | OK |
| 128K | all on GPU | 0.6 / 0.7 GiB | 100 % / 100 % | 5.0 GiB | OK |
| 256K | all on GPU | 1.3 / 1.4 GiB | 100 % / 100 % | 5.0 GiB | OK |
| 512K | all on GPU | 2.5 / 2.8 GiB | 100 % / 100 % | 5.0 GiB | OK |
| 1M | int8, all on GPU | 5.0 / 5.6 GiB | 90 % / 97 % | 5.7 GiB | OK (UNTESTED TARGET) |
| 1M | q4_0, all on GPU | 2.7 / 2.9 GiB | 100 % / 100 % | 5.0 GiB | OK (UNTESTED TARGET) |
| 1M | int8, window 20480 | 0.1 / 0.1 GiB | 100 % / 100 % | 15.4 GiB | OK (UNTESTED TARGET) |

**UD-Q4_K_XL split** (`--model ud-q4kxl`): 90-100 % experts on the GPUs up to 256K. [THIRD-PARTY, #8011: all 10,240
experts resident on 2x 5070 Ti at 262,144 context.]

What the numbers say:

- Mode A is limited by **host RAM** (two processes), not VRAM. Keep it at ≤ 128K per instance to start; 256K is a
  stretch on 32 GB.
- A split is limited by **VRAM per card**, and leaves the host almost idle. It is the mode for long context.
- 1M context is **not** validated on 2x 16 GB + 32 GB RAM. Evidence that the model and engine handle it: our own single-GPU runs reached ~1M with Q4_0 KV: 1,020,043 tokens on one RTX 5070 Ti with **64 GB** RAM (Q6+BF16 mix, Strata 0.1.74, 48 GiB host private memory, needles found, 83 tok/s decode) and 979,629 tokens on the RTX 2080 Ti 22 GB with 32 GB RAM (IQ4_XS, 0.1.77, needles found, 76 tok/s) [MEASURED, 1 GPU];
  the engine documentation's 1,035,830-token needle on V100s [DOC]; and the arithmetic above. The single-card 1M run on
  the 5070 Ti used ~48 GiB of host memory: on 32 GB only the split (KV and experts on the GPUs) leaves room.

## The KV arithmetic

Qwen4-35B-A3B keeps full-attention KV in 10 of its 40 layers (the rest are linear-attention layers with fixed state).
Per token, over those 10 layers [DOC/MEASURED]: fp16 20,480 B, int8 10,560 B, k8v4 8,160 B, q4_0 5,760 B.

| Context | int8 total | q4_0 total | int8 per card in a split (≈ layer share) |
|---|---|---|---|
| 32K | 0.3 GiB | 0.2 GiB | 0.16 / 0.17 |
| 128K | 1.3 GiB | 0.7 GiB | 0.6 / 0.7 |
| 256K | 2.6 GiB | 1.4 GiB | 1.3 / 1.4 |
| 512K | 5.2 GiB | 2.8 GiB | 2.5 / 2.8 |
| 1M | 10.3 GiB | 5.6 GiB | 5.0 / 5.6 |

(The split share follows the layer split, which "auto" sets from free memory: the card with the display gets fewer
layers and therefore a smaller KV share.)

## Validate the plan

Stage 2 of the workflow compares the plan with reality: per-GPU `memory.used` after load and after the first long
request, the engine's "expert cache N slots" and "layer split" lines, host available RAM and commit. A deviation over
15 % means a constant in the planner is wrong for this machine: fix the constant (pass `--display-share-gib`, adjust
`--ram-avail-gib`) and re-plan before going further.
