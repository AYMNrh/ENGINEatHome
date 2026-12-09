# Measurement protocol

## Requests

- Fresh prompts built from real source code with two hidden "needles" (neutral build codenames: the model once refused to
  repeat needles phrased as secret passphrases). The answer must quote both. A needle miss invalidates speed numbers.
- Thinking off, greedy, 256 generated tokens for depth tests; record the **actual** prompt tokens (`usage.prompt_tokens`).
- Depth targets 4K / 32K / 128K / 256K produce ~4.3K / 29K / 106K / 213K actual tokens with the kit's q4bench (it
  calibrates chars/token and undershoots at large targets by up to ~19 %).
- No prefix reuse for depth tests (unique prompts); separate cache test (continued vs branched conversation).
- Agent replay: 6 turns, each appending a ~3K-token tool result and asking for an edit with one tool call; final prompt
  ~15K; median per-turn decode; count valid tool calls. Only medians with all calls valid are comparable.
- Tool test: 8 fixed prompts (exact / acceptable argument matches). The 8-case test moves by 1-3 between identical runs:
  use the 32-case suite (`qeval.py`) to compare models.

## Metrics per request

Prefill tok/s (uncached prompt ÷ TTFT), decode tok/s ((completion − 1) ÷ decode time), TTFT, drafter accepted/proposed,
tokens per verify step, VRAM peak, engine RSS / Windows private and working set, system available RAM, commit, swap
in/out or pagefile writes, disk read/write, PCIe rx/tx, power draw and limit. Per run: load time, expert-cache slots,
KV placement lines, energy (integrate power over time).

## Noise

- Interactive desktop: ±3-5 % within a session, 15-20 % across sessions. Same-session A/B, alternate order, repeat.
- Dedicated server: < ±1 %.
- Greedy outputs can differ between runs because of memory-state-dependent paths (e.g. CPU prefill share). Compare
  streamed vs non-streamed twice before calling a difference a bug.

## Decision rule (write it down before running)

Promote only if: correctness gate passes; target metric ≥ +3 % in both of two opposite-order passes; no loss > 3 % on
other served workloads; tool results no worse. Otherwise keep production and document the result.

## Result schema (JSONL, one row per request)

`label, kind (depth|tools|agent), time, target_depth, prompt_tokens, cached_tokens, completion_tokens, ttft_s,
prefill_tok_s, decode_tok_s, needles_ok, engine_timings{draft_n, draft_n_accepted}, vram_peak_mib, rss_peak_gib,
sys_ram_used_peak_gib, disk_read_mib, power_mean_w, power_limit_w, pcie_rx_mean_mbs` (+ agent rows: per-turn list,
decode_median, tool_calls_valid, cache_reuse, draft_accept). Keep raw rows; derive tables from them with a script.

## Quality

- KLD/top-1: llama.cpp `llama-perplexity --kl-divergence-base` on a fixed 64 × 512-token mixed corpus (prose + code),
  reference = the highest-precision model that fits (here UD-Q8_K_XL + Q8_0 Engram), scored rows 256-511.
- Runtime KLD (what the engine actually computes): force the true continuation (`--spec-follow`), dump logits, score
  identically; run **without any other engine resident**.
- Task tests: held-out tests, fixed prompts and limits, strict = pass + finished; report sample size.
