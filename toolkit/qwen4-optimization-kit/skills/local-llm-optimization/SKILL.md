---
name: local-llm-optimization
description: Plan, install, tune and qualify local LLM inference (any model, any NVIDIA GPU; strongest on mixture-of-experts models such as Qwen4-35B-A3B) without repeating known mistakes. Use when asked to set up, speed up, benchmark, compare quantizations or engines, fit a model into limited VRAM/RAM, tune speculative decoding, enable long context, or produce a reproducible production configuration for a local inference server. Covers hardware inspection, memory and disk feasibility before downloading, engine choice, controlled baselines, correctness gates, realistic benchmarks, quality evaluation (KLD vs task success), selective optimization, production hand-off and operational safety.
---

# Local LLM inference optimization

You are optimizing local inference on hardware you have not seen before. The goal is the best configuration that is
**correct, stable and measurably faster for the user's real workload**, not the highest number in a synthetic test.
This skill condenses a campaign that ran Qwen4-35B-A3B on an RTX 5070 Ti 16 GB (Windows) and an RTX 2080 Ti 22 GB (Linux).
The lessons are general; Qwen4 specifics live in `references/`.
With two or more GPUs, apply this skill to one GPU first, then the companion skill `multi-gpu-optimization`
(per-card memory plans, replicas vs layer split, placement verification, solo-vs-together benchmarks).

Work in stages. Do not skip ahead: every incident in the campaign came from acting before measuring, or from optimizing
something the measurements did not implicate.

## Hard rules (operational safety)

These apply throughout. Violating one invalidates the work.

1. **Disk before download.** Compute peak disk (downloads + conversion outputs + intermediate files + 10 GB) before
   fetching anything. Never fill a disk to 100 %.
2. **No duplicate checkpoints.** Check whether the file already exists anywhere (same name, size, hash; hard links count
   once). Engram/auxiliary shards are often byte-identical across repositories: store one.
3. **Memory headroom.** Keep ≥ 2 GiB of physical RAM available, and on Windows ≥ 1.5 GiB of commit headroom, during every
   run. Run a memory watchdog that stops only your job (by PID) when a threshold is crossed. Sustained swap or pagefile
   writes during inference = stop, the run is invalid.
4. **One model copy at a time.** Before starting a second engine (quality/KLD job, conversion, another profile), stop the
   first and **verify release**: no engine process left, GPU memory back to idle, available RAM back to its baseline.
   See `references/case-study-kld-swap.md`.
5. **Targeted cleanup only.** Stop processes by the PID you started (and its children). Never `pkill -f <pattern>` or
   kill "all python/strata": a pattern can match your own shell or someone else's service. Use EXIT/TERM traps so a
   failed run still cleans up.
6. **Production is sacred.** If a production endpoint exists, never stop it forcefully. Wait for it to be idle, pause it
   through its own mechanism, and **always restore and verify it** (real request, expected model, cache reuse) even when
   your run fails. Use separate ports and unique run IDs for tests.
7. **Verify the target.** Before measuring, confirm the request reaches the engine you just started (`/v1/models` id,
   engine version and PID in its log). A stale server on the same port has produced fake "baselines" before.
8. **Verify downloads by checksum.** Pin the revision, check size and SHA256. Do not trust a "done" marker or a
   correct-looking size. Downloads need retry limits and per-chunk deadlines so a stalled connection cannot hang the
   session.
9. **No test tampering.** In coding evaluations, run held-out tests that the agent cannot modify, and report any edits to
   existing tests.
10. **No permanent system changes without explicit approval.** This covers power limits, page files, services, drivers,
    package holds, stopping the user's apps, Docker/WSL cleanup and deleting data. Propose them with the measured reason
    and let the user decide. Never prune Docker images/volumes or compact/delete WSL disks indiscriminately.
11. **Preserve what works.** Keep the current production model, engine and config until the replacement is qualified.
    Back up every file you change and write down a one-line rollback.
12. **Privacy.** Never put credentials, tokens, IPs, hostnames or personal paths into published files, commands shared
    with others, or URLs. Read keys from files at runtime and pass them by file. When sanitizing scripts for publication,
    re-run or compile them afterwards: a careless regex once broke a published script.

## Workflow

### Step 1: Inspect the hardware

Collect, and record in a file you keep with the results:

- GPU model, compute capability, architecture (BF16/FP8/FP4 tensor cores?), total and **free** VRAM, and how much the OS
  and display already use.
- Memory bandwidth (spec sheet), PCIe generation and **negotiated width under load** (idle may show gen1).
- CPU, cores, physical RAM, **available** RAM; Windows commit limit and current commit; Linux swap and `ulimit -l`.
- Storage: free space per drive, SSD vs HDD, and whether model files would sit behind a slow bridge (WSL 9p, network).
- OS, driver version and the CUDA version it supports; toolchains; inference engines already installed.

`scripts/detect_hardware.py --paths <model folder> --json hardware.json` does all of this (standard library + nvidia-smi).

### Step 2: Inspect the model architecture

From the model card and the GGUF/safetensors headers (read headers by HTTP range request; do not download to inspect):

- dense vs MoE; total vs active parameters; experts per layer, active experts, shared experts;
- attention type (full, sliding, sparse/indexed, linear/recurrent) and which layers keep a KV cache; recurrent state size;
- auxiliary tables (Qwen4's Engram, per-layer embeddings) and whether they can be quantized and placed separately;
- built-in MTP or available external drafters;
- available quantizations and their per-tensor type allocation.

Split sizes into **routed experts**, **dense/shared weights**, **auxiliary tables** and **drafter**. Each one has its own
placement options.

### Step 3: Calculate memory and disk before downloading

For each candidate, estimate separately:

| Component | Where it lives | Estimate |
|---|---|---|
| dense + shared weights | GPU | from headers |
| drafter | GPU | from headers (+ runtime pack overhead) |
| KV cache | GPU window + host | bytes/token × populated context (KV layers × KV heads × head dim × 2 × bytes) |
| recurrent states | GPU | per sequence, small but fixed |
| workspace / prefill buffers | GPU | 0.5-1.5 GiB, grows with prefill chunk |
| routed experts | GPU cache, rest in host RAM or read in place | from headers; residency fraction = (VRAM left) ÷ (experts size) |
| auxiliary table | RAM (locked), OS cache (mmap) or SSD (direct) | from headers |
| host-side duplicates | RAM | pinned arenas, staging copies, runtime "native copies" of converted tensors |
| conversion workspace | disk | original + converted + intermediates at the same time |
| Windows commit | commit | host RAM + VRAM used (WDDM charges it) + ~1 GiB |

Reject candidates that leave < 2 GiB RAM / < 1.5 GiB commit headroom, < 20 % expert residency, or not enough disk for
the conversion peak. `scripts/feasibility.py` implements this for Qwen4 with calibrated constants. For other models,
use the formulas in `references/memory-estimation.md`. Always confirm an estimate with a load-only test before
downloading further variants.

### Step 4: Select the engine

- Prefer engines with **validated kernels for this architecture on this GPU generation**. Example: a sparse-attention
  engine (Strata) was 1.5-2.8x faster than a dense-masked implementation of the same attention (llama.cpp at the time).
- Check: does it support the model's special parts (sparse attention, recurrent layers, auxiliary tables, MTP)? Expert
  offload modes? Native OS builds? Your compute capability in its prebuilt packages?
- Do not choose by marketing claims or by benchmarks from different GPUs. An engine's own "estimated tok/s" for this
  machine was 2x too pessimistic; another engine's headline speed came with 1/10 valid tool calls.
- Prefer native execution over virtualization (native Windows vs WSL2: 3.6x faster start, 24-46 % faster prefill).
- Pin the exact release and checksum.

### Step 5: Establish a controlled baseline

Fix and record: engine version and commit, model revision and file hashes, sampling (greedy for comparisons), thinking
mode, prompt set, **actual** prompt lengths, KV precision, auxiliary-table precision and placement, drafter and depth,
prompt lookup, expert profile, power limit, background load. Change **one meaningful variable at a time**. On noisy
machines, run comparisons in the same session, alternate order (A B B A), repeat, and do not trust differences under
~10 %. On a quiet server, ±1 % is real.

### Step 6: Validate correctness before measuring speed

A fast endpoint that returns empty or malformed answers is worthless. Gate every new configuration:

- plain generation; reasoning on and off;
- **code fences after reasoning** (a serving-layer bug returned empty answers here);
- streaming == non-streaming (compare twice; allow benign nondeterminism and preambles);
- tool calls parsed into structured `tool_calls`; parallel calls; **tool-result continuation**;
- structured output (JSON); cancellation (stop mid-stream, server stays healthy);
- deterministic output equivalence when enabling speculative decoding (greedy outputs must match no-speculation);
- classify empty answers: parser failure (text existed after the end-of-thinking tag) vs model failure.

`scripts/smoke_test.py` is a 1-minute gate. The kit's `scripts/benchmarking/correctness.py` + `qeval.py` are the full gate.

### Step 7: Measure realistic performance

Measure at the context lengths the user will actually populate (e.g. 4K, 30K, 100K, 200K): prefill, decode and TTFT
separately; a multi-turn **agent replay** with tool calls and a growing context (prefix-cache reuse); drafter
acceptance and tokens per verify step; expert-cache hit rate; peak VRAM, RSS, Windows commit, swap/pagefile writes,
SSD reads; power and energy per useful task. Needle checks in long prompts guard against silently broken attention.
Never equate empty-context token generation with agent productivity.

### Step 8: Evaluate quality

Use several lenses: KLD and top-1 agreement against a high-precision reference on a fixed corpus (numerical fidelity),
perplexity (too coarse to separate good quants: all ours were within 0.998-1.013), instruction following, tool-call
correctness, real coding tasks with held-out tests, long-context retrieval.

**KLD is numerical fidelity, not intelligence.** Key example: GSQ-RCO IQ3_XXS had ~2.9x the KLD of UD-Q4_K_XL
(0.118 vs 0.041) but matched its 6/6 strict passes on a six-task SWE-bench Verified subset under identical settings and
finished 34 % faster (28.1 vs 42.6 min). Small samples (six tasks, one attempt) cannot rank models in general: report
them as such.

### Step 9: Optimize selectively

Investigate only bottlenecks the measurements show, in this order of typical payoff:

1. **Residency**: fit more experts on the GPU (smaller expert formats, move KV and auxiliary tables off the GPU, reduce
   reserve only on dedicated GPUs). Residency often beats nominal precision.
2. **Drafting**: newest official drafter weights; depth chosen for the workload (short agent turns vs long fresh prompts);
   prompt lookup tested *per depth*.
3. **Memory placement**: lock or directly read auxiliary tables; avoid any paging.
4. **Precision where it is cheap**: upgrade small dense projections before experts; avoid BF16 on GPUs without BF16 cores.
5. **Engine version**: re-qualify each release; take correctness fixes even without speed gains.

Stage the work: feasibility → correctness → short performance tests → targeted optimization → practical task
evaluation → final qualification. Avoid Cartesian sweeps: each extra dimension multiplies runtime and noise.

### Step 10: Finalize for production

Deliver:

- recommended default + maximum-quality alternative + maximum-context alternative (each with measured numbers);
- exact launch commands/configs (no personal paths), checksums of every artifact;
- rollback instructions (previous engine/config kept side by side);
- known limitations (sample sizes, noise, untested combinations);
- model cards and machine-readable results (JSON/JSONL) with the raw rows;
- the promotion rule you applied.

Never promote an experimental configuration automatically. Present the evidence, recommend, and let the user approve.

## Decision rules that worked

- Promote a speed change only if it is ≥ +3 % on the target workload in **both** of two opposite-order passes, with no
  loss on the other workloads you serve and no worse correctness/tool results.
- Prefer the configuration with the best **time per solved task** for agents, not the best synthetic decode.
- When two configurations tie on success, prefer lower memory risk and cleaner tool behaviour.
- A model "loads" ≠ qualified. Qualification = correctness gate + realistic benchmark + stability (no swap, clean stop,
  memory released) + rollback path.

## References (read as needed)

- `references/qwen4-reference.md`: Qwen4-35B-A3B architecture, sizes, Strata flags, validated configurations and numbers.
- `references/memory-estimation.md`: generic and calibrated memory/disk formulas.
- `references/measurement-protocol.md`: benchmark protocol, metrics, noise handling, result schema.
- `references/case-study-kld-swap.md`: the two-models-in-RAM incident and the runner fix.
- `references/incident-log.md`: every other mistake made, its symptom and the prevention.
- `scripts/`: `detect_hardware.py`, `feasibility.py`, `watchdog.py` (standalone copies; the full toolkit has launchers,
  downloaders, converters and benchmarks).
