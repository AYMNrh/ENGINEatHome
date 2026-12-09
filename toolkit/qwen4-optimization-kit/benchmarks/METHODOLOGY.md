# Benchmark methodology

## Inference (q4bench, `scripts/benchmarking/q4bench.py`)

- **Endpoint:** an isolated loopback server per configuration (its own port and run ID). `/v1/models` is checked before
  measuring.
- **Prompts:** built from a real source tree (Strata's `engine/src`), calibrated to the tokenizer. Two strict "needles"
  (neutral build codenames) must appear in each answer. Thinking off, greedy, 256 generated tokens, no prefix reuse.
- **Depth targets** 4096 / 32768 / 131072 / 262144 give about 4.3K / 29K / 106K / 213K actual tokens. Targets of
  600000 / 1200000 gave about 478K / 980K (server); 1255000 gave 1,020,043 (desktop). The actual `prompt_tokens` is what
  is reported.
- **Per request:** prefill (uncached prompt ÷ TTFT), decode ((completion − 1) ÷ decode time), TTFT, drafter statistics
  from `engine_timings`, VRAM peak, engine RSS, system RAM, disk read, power (mean and peak), PCIe throughput (sampled).
- **Tool test:** 8 fixed prompts, exact / acceptable argument matches.
- **Agent replay:** 6 turns; each appends about 3K tokens of tool output (source files) and asks for one edit tool call;
  4,096-token reply cap; reports the per-turn median decode, valid tool calls and cache reuse. A replay median is
  comparable only when every requested tool call was valid.

## Correctness gate (`correctness.py` + `qeval.py`)

| Check | What |
|---|---|
| fence | 12 coding specs × (greedy + 2 seeds at T 1.0 / top-p 0.95 / top-k 20), thinking on (effort low). The answer must exist outside the reasoning and pass hidden tests. Empty answers are classified PARSER vs MODEL |
| multi | one request needing 2-3 parallel tool calls |
| result | continuation after a tool result |
| stream | the same greedy request streamed / not / streamed again |
| qeval | 24 IFEval-style prompts (31 checks), 20 Python functions with hidden tests, 32 tool cases (24 exact calls + 8 no-tool) |

## Quality

- **Stored KLD:** llama.cpp b12977 `llama-perplexity --kl-divergence`.
  - Reference: Unsloth UD-Q8_K_XL with the Q8_0 Engram (a BF16 reference did not fit on disk).
  - Corpus: 64 chunks × 512 tokens rotating WikiText-2 test text, Python, C++ and technical Markdown
    (`scripts/benchmarking/make_corpus.py`); rows 256-511 scored (16,320 tokens).
  - Placement controls on the same weights gave KLD 0.000000, so placement does not affect the result.
- **Runtime KLD** (`runtime_kld.py`): Strata's own logits, with the true continuation forced (`--spec-follow`) and dumped
  (`STRATA_LOGITS_DUMP`), scored the same way. Strata's runtime added about 0.001 to every model. Cut subsets with
  `cut_kld_base.py`. **Never run it while another engine holds the model:** see
  [the case study](../skills/local-llm-optimization/references/case-study-kld-swap.md).
- **Perplexity ratios** (0.998-1.013) could not separate the quantizations; KLD and top-1 could.

## Agentic coding

See [guides/agentic-coding.md](../guides/agentic-coding.md).

- Six frozen SWE-bench Verified tasks; the DSH agent in a network-isolated container; one attempt per task.
- 40-minute limit; max_tokens 32,768; 262,144 context.
- Held-out grader. Strict = tests pass + the agent finished.
- Identity check: the byte size of the first tool request must match earlier runs.
- Tamper report per patch.

## Noise control

- **Desktop** (interactive, about 36 GPU apps): ±3-5 % within a session, 15-20 % across sessions.
  - Comparisons were run in one session, in alternating order, and repeated.
  - Memory watchdog active: stop below 2.5 GiB available or 1.5 GiB commit headroom.
- **Server** (dedicated, 175 W): < ±1 %.
  - Benchmarks ran under a guard that paused the production gateway and always restored it.
  - Watchdog: available < 2 GiB, swap-out > 128 MiB per 60 s, or > 1 GiB total.
- **Promotion rule:** ≥ +3 % on the target workload in both of two opposite-order passes; no long-context loss; tool
  results no worse; correctness gate passed.

## What these benchmarks do not show

- Multi-user throughput: everything here is a single stream.
- Quality on your tasks.
- Behaviour on other GPUs and drivers.
- Variance across many runs: most configurations ran once or twice.
