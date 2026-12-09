# Evaluating agentic coding honestly

Throughput tables do not tell you whether a model finishes real tasks. We used a small, frozen, held-out task set and
treated its results with the caution a sample of six deserves.

## Method

- **Tasks.** Six SWE-bench Verified tasks, frozen as Docker images:
  - `psf__requests-1142`
  - `psf__requests-5414`
  - `pytest-dev__pytest-10081`
  - `pytest-dev__pytest-6202`
  - `sphinx-doc__sphinx-10323`
  - `sphinx-doc__sphinx-10449`
- **Agent.** The DeepSeek Harness (DSH, `@deepseek-ai/dsh@0.2.2-rc.1`) inside a network-isolated container. It reaches the
  model only through a proxy, so no API key enters the container.
- **Budget.** One attempt per task; a 40-minute wall-clock limit; max_tokens 32,768 per request; 262,144 context.
- **Grading.** The task's held-out tests are copied over any test edits the agent made, then run.
  **Strict pass** = the tests pass **and** the agent finished on its own within the limit.
- **Identity check.** The byte size of the first tool-bearing request must equal earlier runs'. That proves the same
  system prompt and tool schema after rebuilding images.
- **Tamper check.** For every patch, list touched files and flag removed or changed lines in existing tests
  (`scripts/benchmarking/tamper_check.py`). One historical run "fixed" a task by editing its test. The grader neutralizes
  that, but you want to know.
- **Recorded per task:** time, tool calls, invalid calls, refusals, completion and reasoning tokens, prompt-cache hit rate,
  model vs tool time, energy (server), peak VRAM/RAM/commit.

The full harness (`agent_eval.py`, the task image recipe `build_dsh_images.sh`) lives in the author's research
repository (see [SOURCES.md](../SOURCES.md#research-record)). It needs Docker and about 10 GB of images. The method above works with any
harness.

## Results that matter (controlled comparisons only)

**Desktop, identical settings, only the weights changed** (0.1.77, 2026-12-07 MTP depth 2, lookup off, Q8_0 Engram direct):

| | UD-Q4_K_XL | GSQ-RCO IQ3_XXS |
|---|---|---|
| Strict | 6/6 | 6/6 |
| Total / mean / median | 42.6 min / 426 s / 460 s | **28.1 min / 281 s / 240 s** |
| Strict passes per hour | 8.5 | **12.8** |
| Agent-side decode / prefill | 216 / 2,198 tok/s | 266 / 2,497 tok/s |
| Generated tokens (reasoning) | 278,703 (230,793) | 245,197 (199,745) |
| Tool calls / invalid / refusals | 319 / 0 / 0 | 311 / 2 (both recovered) / 0 |
| Prompt cache hit | 98.6 % | 98.3 % |
| Model / tool minutes | 23.0 / 19.5 | 16.9 / 11.2 |

**Server, identical settings** (0.1.77, depth 2, lookup off, `STRATA_BF16_TC=1`, 175 W):

| | UD-IQ4_XS | GSQ-RCO IQ3_XXS |
|---|---|---|
| Strict | 5/6 | 6/6 |
| Total | **35.7 min** | 52.5 min |
| Strict passes per hour | **8.4** | 6.9 |
| GPU energy per strict pass | **17.3 Wh** | 19.6 Wh |
| On the five tasks both solved | 35.4 min | 37.5 min |

IQ4_XS's miss (sphinx-10323) ended after 19 s: the model wrote a `read_file` call as plain text (no such tool), and the
agent took it as the final answer. That is a tool-format slip, not a serving error.

## How to read these numbers

- **Six tasks, one attempt each, is a smoke test of agentic competence, not a SWE-bench score.** A one-task difference is
  within run-to-run variation: Q4_K_XL failed `sphinx-10449` in two historical runs and passed it under controlled
  settings.
- **Time per solved task** captures what users feel. Faster decode means more iterations, so a faster, lower-fidelity
  model can finish sooner with the same success.
- **Historical runs mixed engines, drafters and prompt-lookup settings.** Compare only rows that differ in one variable.
- **Tool-call reliability** (invalid calls, refusals) matters as much as speed for agents. GSQ declined the `bash` tool on
  2-3 of 32 short test prompts ("I can't run shell commands"), yet made zero refusals in the real runs.

## Serving settings that affect agents

- Prompt-cache reuse is critical: 98 % of prompt tokens came from the cache. Keep one conversation per endpoint, or size
  `--conversation-cache-mib` for parallel agents.
- Drafting: agents produce many short turns, so prefer the depth that wins the agent replay. On the server that was depth
  3 + lookup.
- Reasoning: agents ran with the model's default (thinking on); tests used `reasoning_effort` off/low/high explicitly.
- Strata 0.1.77's serving layer (or newer) avoids empty answers after a code fence in the reasoning.

## Run your own quick agentic check

1. `scripts/launch/smoke_test.py`: tool calls, streaming, continuation.
2. `scripts/benchmarking/correctness.py --quick --qeval-dir scripts/benchmarking`: code-fence answers, parallel calls,
   tool-result continuation, streamed vs non-streamed (about 5 minutes).
3. `scripts/benchmarking/qeval.py`: 24 instruction-following prompts, 20 coding functions with hidden tests, 32 tool cases.
4. A handful of real tasks from your own repositories, with fixed prompts and time limits. Grade them with tests you did
   not show the model.
