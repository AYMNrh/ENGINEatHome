# Multi-GPU inference architectures

How a model can use more than one GPU, what each method moves between the cards, and what that costs on consumer
hardware (PCIe, no NVLink). Engine support is in [engine-compatibility.md](engine-compatibility.md).

## The two questions

1. **Does one copy of the model fit on one card?** If yes, the second card is best used for **more work** (replicas,
   another role). If no, it is used for **more room** (a split).
2. **What is the workload?** One long interactive session (latency per token, context length) or many sessions
   (aggregate throughput, isolation)?

A token of decode on a mixture-of-experts model such as Qwen4-35B-A3B reads the dense weights plus ~8 of 256 experts per
layer. The speed limit is memory bandwidth: every byte that must come from host RAM over PCIe (expert misses, KV that
does not fit) costs far more than a byte read from VRAM. Most multi-GPU gains on MoE models come from **keeping more
of the model in VRAM**, not from computing in parallel.

## 1. Independent replicas (data parallelism)

Each GPU runs its own complete copy of the model in its own process (or engine instance). Requests are distributed
between them.

- **Inter-GPU traffic:** none.
- **Memory:** every card holds the dense weights, the drafter, its own KV and its own expert cache. On the host,
  every process has its own overhead and its own share of host-side experts. Nothing is shared unless the engine says
  so explicitly (Strata `replica_shared_arena`: one shared expert arena, arena mode only).
- **Speed:** each replica runs near single-GPU speed; aggregate throughput approaches 2x **only if** shared resources
  (CPU threads, RAM bandwidth for host experts, PCIe root complex, SSD for direct-read Engram, PSU and cooling) are not
  saturated. Measure it; do not assume it.
- **Isolation:** one agent's long prompt does not stall the other's decode.
- **Routing:** a session must stick to one replica, because that replica holds its prompt (prefix) cache. Moving a
  session means re-reading its whole context (seconds to minutes at long depth).
- **Strata:** one `serve.py` per GPU (the kit's Mode A) or the serving layer's `--replicas N` (one engine per GPU group,
  routed by prefix-cache cost) [DOC, v0.2.29].

## 2. Layer split (pipeline parallelism)

The layers are cut into contiguous ranges; card 0 runs layers 0..k-1, card 1 runs k..N-1. The activations of each token
(a few KB) are handed from one card to the next.

- **Inter-GPU traffic:** small per token; on Strata it goes through pinned host memory, so neither P2P nor NVLink is
  required [DOC].
- **Memory:** each card holds only its layers' dense weights (Strata `STRATA_STAGE_TRIM`, on by default), its layers'
  experts and its layers' KV. The last card also holds the output head and the MTP drafter (~0.8 GB). Each card needs
  its own CUDA context and split buffers (~2 GB per card in Strata's estimate).
- **Speed:** for one sequence the cards work **in turn**, not at the same time. Per-token decode is roughly the same as
  one card that could hold the same data, minus a hand-off cost, plus whatever is gained by not missing experts. When
  the single card had to stream experts from RAM, the split is usually faster [DOC: Qwen4 on V100, 2x 101.7 vs 1x 77.8
  chat decode tok/s; THIRD-PARTY: 2x RTX 5070 Ti, UD-Q4_K_XL, 244.7 tok/s]. When one card already held everything, the
  split is usually a little slower.
- **Prefill** can overlap across cards (pipeline windows, chunking); Strata keeps `--pipeline-windows 2` opt-in on
  NVIDIA [DOC].
- **Asymmetric cards or links:** `"layer_split": "auto"` balances by free memory; explicit first-layer numbers
  (`"20"`) let you give the slower or display card fewer layers.

## 3. Tensor parallelism

Every weight matrix is cut across the cards; each card computes part of every layer and the partial results are
combined (all-reduce) once or twice **per layer per token**.

- **Inter-GPU traffic:** high and latency-sensitive: 2 x layers synchronisations per token. Wants NVLink or at least
  fast PCIe P2P; consumer GeForce cards have no NVLink, and P2P over PCIe is often disabled or slow.
- **Speed:** can cut per-token latency on fast interconnects; on consumer PCIe it often gives little or negative gain
  for small batches.
- **Memory:** weights and KV are divided evenly; good for dense models that do not fit one card.
- **Engines:** vLLM and SGLang (`--tensor-parallel-size`), llama.cpp (`--split-mode row`). Strata v0.2.29: not available.

## 4. Expert parallelism

For MoE layers, different cards own different experts; each token's routed experts are computed where they live, which
needs an all-to-all exchange at every MoE layer.

- Designed for very large MoE models on many GPUs with fast interconnects. On two consumer cards over PCIe the
  exchange usually costs more than it saves for single-stream decode.
- Strata v0.2.29 does not implement it for Qwen4 (an opt-in "GPU-to-GPU signalling for expert exchange" PR appears in
  the 0.2.24 notes per a model-extracted summary: treat as unverified). vLLM / SGLang offer expert parallelism for some
  MoE architectures: not re-verified for Qwen4 (see engine-compatibility.md).

## 5. Continuous batching (batch slots)

One model copy serves several sequences at once: each decode step processes one token of every active sequence.

- **Inter-GPU traffic:** none (it is orthogonal to the above; it combines with replicas or a split).
- **Memory:** one KV per slot. Weights and experts are shared, so it is the cheapest way to serve more sessions.
- **Speed:** the aggregate rises with the number of slots while each stream slows down (the step reads more KV and more
  distinct experts). On MoE models the union of experts grows with the batch, which hurts more when experts live in RAM.
- **Strata:** `"parallel": N` in the run config / `--batch N`, with `--batch-mtp`, `--batch-groups` [DOC]. A plain
  `serve.py` instance without `--parallel` has one slot and **queues** further requests.

## 6. Prefill / decode disaggregation

One card does prompt processing, the other does generation, and the KV is moved between them. Strata has
`--split-serve PREFILL,DECODE` but does not recommend it on alike cards [DOC]. Useful when one card is much stronger at
compute than the other; not for two 5070 Ti.

## Choosing, in one paragraph

On two identical 16 GB consumer cards with an MoE model: use **replicas** when one card already holds the model well
and you want two sessions at once; use a **layer split** when you want one session with all experts on GPU, a larger
quantization or much longer context; use **batch slots** on top when you need more concurrent sessions than GPUs and
can accept slower streams; leave tensor and expert parallelism to engines and interconnects built for them.
