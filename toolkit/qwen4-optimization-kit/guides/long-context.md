# KV cache and long context

## Allocated vs populated context

`--max-context 262144` allocates capacity, including headroom for generation. It says nothing about speed. Speed and
memory depend on the **populated** context: the tokens actually in the conversation. Always report results at the actual
prompt length. The benchmark harness calibrates characters per token and records `prompt_tokens`; at large targets it
undershoots by about 19 % (target 1,255,000 gave 1,020,043 tokens).

## KV precision and placement (Strata)

Only the 10 QSA layers keep KV: 2 KV heads x 256 dimensions per token.

| `--kv` | Bytes per token (measured) | 256K | 1M | Notes |
|---|---|---|---|---|
| int8 | ~10.6 KiB | 2.6 GiB | 10.3 GiB | default; int8 codes + fp16 scale per 64 values |
| q4_0 | ~5.6 KiB | 1.4 GiB | 5.6 GiB | Hadamard-rotated 4-bit; about -20 % prefill (dequant in the prompt path); used for 1M |
| fp16 | ~21 KiB | 5.3 GiB | 21 GiB | no measurable decode gain over int8 on the 2080 Ti |
| fp8 | int8's size | | | no FP8 hardware on Turing: -6 to -14 % prefill and worse tool accuracy; not used |

`--kv-resident N` keeps N cells per QSA layer on the GPU and streams the rest from pinned RAM. 20,480 was used
everywhere. Moving the full 256K KV off the GPU freed VRAM for experts. On the server that took the expert cache from
8,660 to all 10,240 slots and gave +10 % decode.

### Why a GPU-resident KV did not speed up decode on the 2080 Ti

GSQ left enough VRAM to keep the entire 256K int8 KV on the GPU next to all experts (18.6 GB). PCIe receive traffic at
213K fell from 1,132 to 681 MB/s, but decode did not improve (128 / 119 / 96 / 103 vs 130 / 121 / 100 / 102 tok/s).
QSA reads only the about 2,048 selected cells per token, and the streamed tier serves them fast enough; in the 1M run,
98.5 % of KV block reads hit the 20,480-cell GPU window. KV streaming was simply not the bottleneck. Larger prefill chunks (`--prefill auto:16384`) did
raise prefill 20-31 %, but displaced 4.5 GiB of experts to RAM and lowered decode. Measure before assuming a bottleneck.

## Sparse attention and context scaling

Strata implements QSA sparsely: split-K decode attention over the selected cells, with the grid sized by the selection
(about 2,051 cells), not the context. Decode therefore falls only gently with depth:

| Configuration | 4.3K | 29K | 106K | 213K | 478K | ~1M |
|---|---|---|---|---|---|---|
| Server IQ4_XS, production | 137 | 128 | 102 | 101 | | |
| Server IQ4_XS, 1M profile (q4_0 KV) | 114 | 105 | 94 | 89 | 88 | 76 (979,629) |
| Desktop custom Q6 + BF16, 1M profile | | | 127 (Q6_K_XL) | | 113 (Q6_K_XL, 415K) | 83 (1,020,043) |

llama.cpp at the time implemented QSA as a dense masked attention over all cells, dequantizing every KV cell per token.
Its decode fell from 75 tok/s at empty context to 42.5 at 64K (q8_0 KV).

## Prefix caching (prompt cache)

Strata keeps the KV of **the latest conversation**. A request that extends it reuses the prefix: 13,836 of 13,860 tokens,
first token in 0.09-0.15 s. A request that diverges earlier, even with an identical system prompt, starts from scratch.
`--conversation-cache-mib N` parks additional conversations in RAM. Implications:

- Coding agents that append to one conversation (OpenCode, the DSH harness) get about 98 % cache hits. Our SWE-bench runs
  served 98.3-98.6 % of 12.7M prompt tokens from cache.
- Several users or parallel agents on one endpoint will thrash the cache unless conversation parking is enabled and sized.
- Test it with `scripts/benchmarking/verify_cache.py` (continued vs branched requests).

## Context compaction

Agents that summarize or drop old turns change the prefix, which invalidates the cache from the first changed token. If
your agent compacts, prefer compaction at the end of a task rather than mid-task. Expect one full re-prefill after each
compaction: at about 1,600 tok/s on the server, 100K tokens cost about 65 s.

## Long-document vs incremental agent workloads

| | Fresh long document (one 200K prompt) | Incremental agent (many short turns over a growing context) |
|---|---|---|
| Dominant cost | prefill (TTFT 142 s at 213K on the server) | decode of short replies, plus small prefills (cache hits) |
| Best drafting (server) | MTP depth 2, lookup off (+8-10 %) | MTP depth 3 + lookup (+7 %) |
| KV | int8; q4_0 beyond 256K | int8 |

## 1M tokens: what it takes

- **Server, 32 GB RAM.** Q4_0 KV (5.6 GiB pinned) + IQ4_NL Engram locked (10.7 GiB) + resident experts. Peak engine RSS
  26.8 GiB, 4.1 GB left. INT8 KV at 1M (10.3 GiB) over-committed RAM and swapped. An earlier attempt with the KV in VRAM
  pushed experts out (2,523 slots) and swapped.
- **Desktop, 64 GB + 100 GB commit.** Q4_0 KV + Q8_0 Engram direct + 1 GiB conversation cache. 1,020,043 tokens at
  92.2 GiB commit peak, with the machine otherwise idle.
- Prefill at 1M is slow: 934-2,790 tok/s, so TTFT is 6-17 minutes. Keep needle/retrieval checks in every long-context
  test; all of ours passed.
