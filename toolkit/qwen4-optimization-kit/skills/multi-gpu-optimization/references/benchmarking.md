# Benchmarking several GPUs honestly

The measurement protocol of the local-llm-optimization skill (fixed prompts, warm-up, unique prefixes, two runs,
opposite order for A/B, record everything) still applies. This page adds what changes with two cards.

## Stages

| Stage | What runs | Tool | Pass criterion |
|---|---|---|---|
| 1 per-GPU baseline | the validated single-GPU profile on GPU 0, then on GPU 1 | `serve.py --gpu N`, `smoke_test.py`, `q4bench.py --depths 4096,32768` | correctness passes; both cards within ~15 % of each other after the display share is accounted for |
| 2 load + placement | the target mode, smallest stage | `multi_serve.py up`, `dual_gpu_verify.py`, `api_conformance.py` | engine log shows the intended split / devices; memory within ±15 % of the plan; every conformance check passes |
| 3 solo | each endpoint alone | `concurrent_bench.py` (phase 1) | numbers recorded; split vs stage 1 explained |
| 4 together | all endpoints at the same moment | `concurrent_bench.py` (phase 2) | no swap, ≥ 2 GiB available RAM, no Windows commit alarm; interference quantified |
| 5 real workload + soak | agent sessions (and long-context ladder) for ≥ 1 h | OpenCode / `q4bench.py --agent`, `watchdog.py`, `status_page.py` | no crash, no OOM, no runaway memory; tasks per hour recorded |

Never skip a stage because a later one "would show it anyway": a failure in stage 4 is much harder to attribute
without stages 1-3.

## Controls specific to multi-GPU

- **Record placement with every result**: which GPU index/UUID ran which layers or which instance; the layer split
  ranges; expert slots per device; KV placement.
- **Solo before together**, and say which one a number comes from. A "together" number without its "solo" partner
  hides the interference.
- **Same request mix on both endpoints** in phase 2, started at the same moment. `concurrent_bench.py` does this.
- **Aggregate = total completion tokens / wall-clock seconds of the phase**, which includes prefill and queue time.
  Never add up two solo decode rates and call it the aggregate.
- **Thermal steady state**: two cards heat each other; run stage 4 long enough (≥ 10 min) to see clocks settle, and
  record temperatures and power.
- **Unique prompt prefixes** per request so neither engine serves the other's cached prefix (q4bench does this).
- **Host load**: no other heavy process during stages 3-4; during stage 5 the agents' own tools count as real load.
- **Mode switching** is not part of any timed run; verify memory release between modes before the next measurement.

## Metrics

| Metric | Unit | Notes |
|---|---|---|
| Decode | tok/s per stream | tokens after the first / time after the first |
| Prefill | tok/s | fresh prompt tokens / TTFT |
| TTFT | s | at 4K and 32K at least; at the long-context stages too |
| Aggregate | completion tok per wall-second | phase 2 only |
| Interference | % | (solo - together) / solo, per endpoint |
| Draft acceptance | % | MTP: accepted / offered (`/metrics` → last request) |
| Host peaks | GiB | min available RAM, Windows commit headroom or Linux swap used |
| GPU peaks | MiB, %, °C, W | memory, utilization, temperature, power per card |
| Tasks per hour | tasks | stage 5, with the pass criterion stated |

## Report template

```
Machine: 2x RTX 5070 Ti 16 GB (GPU0 <uuid> bus <id> PCIe gen5 x8 display; GPU1 ... x8), <CPU>, 32 GB RAM, <OS>, driver <v>
Engine: Strata v0.2.29 / engine 0.1.77; kit profile <name>; mode file <name> stage <n>; date
Placement: <layer split 0-18 | 19-39 (+head, MTP)>; expert slots GPU0 <n>/<total>, GPU1 <n>/<total>; KV <where>
Stage 1  GPU0 solo: decode 4K/32K <x>/<y>, prefill <..>; GPU1 solo: <..>       [MEASURED on this machine]
Stage 3  endpoint solo: <..>
Stage 4  together: per endpoint <..> (interference <..> %), aggregate <..> tok/s; min available RAM <..> GiB; swap/commit <..>
Stage 5  <duration>, <n> tasks, <pass>/<n>, tasks/hour <..>; incidents: <none|...>
Status:  VALIDATED ON THIS MACHINE for <mode> at <context> | NOT VALIDATED (<reason>)
```

Keep raw JSONL (q4bench rows, `concurrent.json`, conformance JSON, audit JSON) next to the report.

## What not to claim

- "2x faster" from two replicas unless phase 2 measured it.
- "Split is faster" from a comparison against a single card that was memory-starved, without saying so.
- "1M context works" from a load test: it needs a filled prompt at that depth, a correct needle answer, and stable
  memory.
- Any number from another machine (docs, issues, our desktop) as if it came from this one: label it.
