---
name: multi-gpu-optimization
description: Plan, place, launch, verify and benchmark local LLM inference on a machine with two or more GPUs (strongest on mixture-of-experts models such as Qwen4-35B-A3B on consumer NVIDIA cards with no NVLink). Use when asked to use a second GPU, choose between one model split over the cards and one model per card, host several coding agents at once, serve long context over two cards, set up a router/gateway with session affinity, switch operating modes safely, or benchmark multi-GPU throughput honestly. Complements local-llm-optimization (single-GPU method, quality gates, safety rules), which must be applied first and is not repeated here.
---

# Multi-GPU inference optimization

Two GPUs are not one bigger GPU. Each card has its own memory, its own PCIe link and, on Windows, its own share of the
system commit charge. A model either runs **once per card** (independent replicas: more agents at once) or **once
across the cards** (a layer split: more memory for weights, experts or context, at the price of a hand-off between
cards). This skill decides which, proves the placement is what you think it is, and measures the result without
fooling yourself.

**Prerequisite.** Apply [local-llm-optimization](../local-llm-optimization/SKILL.md) first: its hard rules (disk before
download, memory headroom, one model copy at a time, targeted cleanup, production is sacred, verify the target,
checksums), its correctness gate and its quality method all still hold. Get **one** GPU working and measured with
that skill before adding the second. This skill only adds what changes with several GPUs.

## Evidence labels (use them in every report)

| Label | Meaning |
|---|---|
| **MEASURED (1 GPU)** | Run by us on one RTX 5070 Ti 16 GB (Windows) or one RTX 2080 Ti 22 GB (Linux). Reproducible with the kit. |
| **DOC** | Stated in the engine's own documentation at a named version (Strata v0.2.29 / engine 0.1.77, read 2026-12-09). |
| **THIRD-PARTY** | Reported by someone else (e.g. a GitHub issue). Plausible, not reproduced by us. |
| **PROPOSED** | A configuration or plan derived from the above and from the memory planner. Never run on the target machine. |
| **UNTESTED TARGET** | A goal (e.g. 1M context on 2x16 GB) that the plan says might fit. Not a result. |

Never promote a PROPOSED row to a result in a summary. "Should fit" is not "fits"; "fits" is not "fast"; "fast" is not
"correct". A dual-GPU configuration is validated only when stages 1-5 below have passed **on that machine**.

## Hard rules (multi-GPU additions)

1. **Per-card budgets.** Never treat 2x16 GB as one 32 GB pool. Each card must hold its own CUDA context, its share of
   the layers (or a full copy of the dense weights in independent mode), its KV, its buffers and a reserve. A layer
   split adds roughly 2 GB of buffers per card [DOC]; the last card also holds the output head and the MTP drafter.
2. **Per-process host memory.** Two inference processes never share host-memory allocations unless the engine
   documents a shared arena for exactly that case (Strata `replica_shared_arena`, arena mode only). Count pinned
   arenas, locked Engram copies, conversation caches and process overhead **once per process**.
3. **Windows commit counts the GPUs.** Under WDDM each card's allocation is charged to system commit. Two busy 16 GB
   cards can add ~30 GB of commit before a single byte of host RAM is used. Check commit limit minus commit at rest.
4. **Verify placement, don't trust config.** An installer may write a single GPU even when two were requested (Strata
   issue #8011). Confirm with the engine's own log lines, per-GPU memory and utilization during a request
   (`scripts/validation/dual_gpu_verify.py`).
5. **Modes never overlap.** Never start a mode on a GPU another mode is still using. Switch transactionally: stop,
   **verify per-GPU memory is back to the idle baseline**, then start; on failure restore the previous mode
   (`scripts/launch/multi_serve.py switch`). "The process exited" is not "the memory is free".
6. **Session affinity.** Successive requests of one agent session go to the same backend (its prompt cache lives
   there). Never spread one session's turns randomly or round-robin over GPUs. New sessions may go to the least loaded.
7. **No false concurrency.** A single-slot engine decodes one request at a time. A gateway in front of it queues; it
   does not make decoding concurrent. Claim concurrent decoding only for batch slots the engine actually runs
   (`--parallel N`) or for separate engines on separate GPUs.
8. **No public endpoints without auth.** Bind to 127.0.0.1 by default. Anything reachable from another machine needs an
   API key, and nothing is port-forwarded to the internet; use a VPN such as Tailscale for remote access.
9. **No unrequested system changes.** Do not change BIOS settings, drivers, power limits, PCIe/ASPM settings or page-file
   size without the owner's explicit authorization. Do not delete files or checkpoints automatically.
10. **One change at a time, solo before together.** Measure each card alone before measuring both at once; change one
    variable per comparison. The second GPU shares CPU, RAM bandwidth, PCIe root complex, SSD and PSU with the first.

## The concepts in one table

Read [references/multi-gpu-architecture.md](references/multi-gpu-architecture.md) for the full explanation.

| Technique | What is split | Inter-GPU traffic | Helps | Strata v0.2.29 (Qwen4) |
|---|---|---|---|---|
| Independent replicas (data parallel) | requests | none | throughput for several agents; isolation | yes: one process per GPU, or `--replicas` [DOC] |
| Layer split (pipeline parallel) | contiguous layer ranges | small activations per token, via pinned host RAM | capacity: bigger quant, more experts resident, longer context | yes: `"gpu": [0,1]`, `"layer_split": "auto"` [DOC] |
| Tensor parallel | every matrix | all-reduce every layer; wants NVLink/P2P | single-stream speed on fast interconnects | no (other engines: vLLM, SGLang, llama.cpp `-sm row`) |
| Expert parallel | the experts of each MoE layer | all-to-all every MoE layer | very large MoE on many GPUs | no |
| Continuous batching (batch slots) | nothing; many sequences share one model | none | aggregate throughput on one model copy | yes: `"parallel": N` / `--batch N` [DOC] |

## Operating modes

| Mode | Kit name | Layout | Use it for | Status |
|---|---|---|---|---|
| **A** independent instances | `dual-fast` | one GSQ server per GPU (8097, 8098) | two agents / two people at once, each near single-GPU speed | PROPOSED |
| **B** capacity split, fast model | `single-fast` | one GSQ server over both GPUs (8099) | one agent, every expert on a GPU, more context headroom | PROPOSED |
| **B'** capacity split, larger quant | `single-quality` | one UD-Q4_K_XL server over both GPUs (8099) | best quality per request | PROPOSED (THIRD-PARTY speed evidence, #8011) |
| **C** long context | `single-long` | one GSQ server over both GPUs, KV on the GPUs (8099) | 256K → 512K → 1M documents | PROPOSED; 1M is an UNTESTED TARGET |
| **D** specialised roles | `fast-agent-plus-reviewer` | different models per GPU (coder 8097, reviewer 8098) | builder + reviewer pipelines | PROPOSED (conceptual) |

A gateway on 8080 (`scripts/gateway/gateway.py`) can sit in front of any mode: one endpoint, explicit model ids per
backend, a pool alias with session affinity, auth, queueing, cancellation and mode switching.

## Workflow

### Before stage 1: discover and plan (read-only)

1. **Hardware audit**: `python scripts/hardware-audit/gpu_topology_audit.py --json audit.json` (add `--bandwidth` if
   PyTorch is present). Record per GPU: VRAM, display attached, PCIe generation/width current vs max (under load), bus
   id, P2P; host: CPU, board, RAM, commit or swap, memlock, disks. Note anything asymmetric. See
   [references/hardware-topology.md](references/hardware-topology.md).
2. **GPU numbering**: the kit pins `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA numbers match `nvidia-smi`. Always name cards
   by that index **and** UUID in notes.
3. **Memory plan**: `python scripts/memory-estimation/dual_gpu_plan.py --display-gpu N --ram-avail-gib X --os windows|linux`
   per candidate model and context. Reject every row that says NO. See [references/memory-planning.md](references/memory-planning.md).
4. **Disk plan**: one copy of each model serves every mode and both instances. Use the single-GPU skill's
   download planner; never download a second copy "for the second GPU".
5. **Engine check**: confirm what the installed engine version supports
   ([references/engine-compatibility.md](references/engine-compatibility.md)); re-read release notes if the version
   is newer than v0.2.29.

### Stage 1: each GPU alone

Run the validated single-GPU profile on GPU 0, then on GPU 1 (never both at once), with the local-llm-optimization
correctness gate and a short q4bench (4K and 32K). The two cards should agree within noise once the display share is
accounted for. A card that is much slower usually has a narrow or chipset PCIe link, a display attached, or thermal or
power limits: fix the cause (with the owner's permission) or give that card the lighter role.

### Stage 2: load-only test of the target mode

`multi_serve.py up MODE.json` (start at the mode's smallest stage). Confirm: engine log placement lines (layer ranges
per card, expert-cache slots per CUDA device, KV placement); per-GPU memory vs the plan (±15 %); host RAM / commit vs
the plan; `dual_gpu_verify.py` (both GPUs busy during one request for a split; each GPU busy alone for independent
instances). Then the correctness gate (`smoke_test.py`, `api_conformance.py`) on every endpoint.

### Stage 3: each endpoint solo

q4bench on each endpoint with nothing else running (`concurrent_bench.py` phase 1). For a split, compare with stage 1:
a split is usually **not** faster per token than one card that already holds the whole model; it buys capacity.

### Stage 4: together

Both endpoints under load at the same moment (`concurrent_bench.py` phase 2), sampling RAM, commit/swap and GPU memory.
Report per-endpoint decode/prefill/TTFT solo vs together and the aggregate. Interference of 5-20 % is normal; more
points at shared PCIe lanes, CPU or RAM bandwidth. Any swap or < 2 GiB available RAM = the configuration is not safe.

### Stage 5: real workload and soak

Real agent sessions through the gateway (or OpenCode directly) for at least an hour, with the watchdog armed; for
long context, the progressive ladder in [guides/dual-gpu-long-context.md](../../guides/dual-gpu-long-context.md).
Then service hand-off: `multi_serve.py supervise` under Task Scheduler or systemd (`scripts/hosting/`).
Only now may a mode be called validated **on that machine**, with the date, engine version and evidence attached.

Details, controls and report template: [references/benchmarking.md](references/benchmarking.md).

## Decision framework

Ask what the bottleneck is for **this** user's workload, then pick the cheapest mode that removes it.

| Situation | Choose | Why |
|---|---|---|
| Two agents or two people at once, contexts ≤ 128K | **A** `dual-fast` | no inter-GPU traffic; each card near single-GPU speed; isolation |
| One agent; on one card the experts did not all fit | **B** `single-fast` | every expert on a GPU; per-token speed similar or better, prefill often better |
| One agent; quality matters more than speed | **B'** `single-quality` | Q4_K_XL needs ~22.5 GiB of weights: only fits across two cards |
| Long documents (> 256K) | **C** `single-long` | KV and experts split over two cards; host RAM stays small |
| Builder + reviewer, or planner + coder | **D** | different models on different cards |
| One agent, everything already fits on one card | **one GPU** (`single-gpu-fast`), second card idle or for another job | a split adds hand-off cost and gains nothing |
| More concurrent sessions than GPUs | batch slots (`--parallel N`) on top of A or B, measured | genuine concurrent decoding on one model copy, at a per-stream cost |

Re-evaluate when the workload changes; switching modes takes a minute or two (stop, verify release, load).

## Orchestration

- Several agents: one git worktree per agent, one backend per agent session (session affinity), a reviewer that sees
  the diff, not the whole history. See [references/independent-agents.md](references/independent-agents.md) and
  [guides/multi-agent-coding.md](../../guides/multi-agent-coding.md).
- Router: `scripts/gateway/gateway.py` (stdlib). Explicit ids (`qwen4-gsq-gpu0`, `qwen4-gsq-gpu1`, `qwen4-gsq-long`,
  `qwen4-gsq-distributed`) pin a backend; the alias `qwen4-gsq` uses session affinity across the A-mode pool.
- Hosting and clients: [guides/hosting-openai-api.md](../../guides/hosting-openai-api.md),
  [guides/opencode-integration.md](../../guides/opencode-integration.md), [guides/remote-access.md](../../guides/remote-access.md).

## Scripts in this skill

| Path | What |
|---|---|
| `scripts/hardware-audit/gpu_topology_audit.py` | per-GPU PCIe / display / UUID / power, topology, P2P, host, optional bandwidth test (read-only) |
| `scripts/memory-estimation/dual_gpu_plan.py` | per-GPU and host memory plan for modes A and B/C, per context and KV type |
| `scripts/benchmarking/concurrent_bench.py` | solo vs simultaneous q4bench on several endpoints, with RAM/GPU sampling |
| `scripts/launch/README.md` | where the kit's `serve.py` (`--gpu 0,1`) and `multi_serve.py` (modes, transactional switch, supervisor) are |
| `scripts/monitoring/README.md` | `watchdog.py` (several PIDs), `status_page.py` (on-demand dashboard), validation scripts |
| `profiles/example-configurations/*.json` | mode files for `multi_serve.py` |

## References

- [multi-gpu-architecture.md](references/multi-gpu-architecture.md): parallelism types, costs on consumer PCIe
- [hardware-topology.md](references/hardware-topology.md): discovery, lanes, display card, P2P, PSU, bandwidth tests
- [memory-planning.md](references/memory-planning.md): per-GPU and host budgets, Windows commit, planner output
- [qwen4-dual-5070ti.md](references/qwen4-dual-5070ti.md): the concrete plan for 2x RTX 5070 Ti + 32 GB RAM
- [engine-compatibility.md](references/engine-compatibility.md): what Strata, llama.cpp, vLLM and SGLang support (dated)
- [independent-agents.md](references/independent-agents.md): replicas, affinity, batch slots, worktrees
- [benchmarking.md](references/benchmarking.md): stages, controls, metrics, report template
- [troubleshooting.md](references/troubleshooting.md): multi-GPU failure modes and fixes
