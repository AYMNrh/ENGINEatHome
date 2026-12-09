# Several coding agents on one machine

How to run two or more coding agents against local Qwen4 on two GPUs: isolation, roles, routing and how to know whether it
was worth it. Background: [agentic-coding.md](agentic-coding.md) (single agent, our SWE-bench subset) and
[independent-agents.md](../skills/multi-gpu-optimization/references/independent-agents.md).

> **Status.** Single-agent coding on one RTX 5070 Ti is MEASURED (6/6 frozen SWE-bench Verified tasks in 28.1 min, GSQ).
> Every multi-agent number on two GPUs is a **hypothesis** until measured with the method below.

## Layouts

| Layout | GPUs | Agents | Notes |
|---|---|---|---|
| Two builders | `dual-fast`: GPU 0 `qwen4-gsq-gpu0`, GPU 1 `qwen4-gsq-gpu1` | 2 independent tasks | each agent on its own card; no inter-GPU traffic |
| Builder + reviewer | `dual-fast` (same model) or `fast-agent-plus-reviewer` (GSQ builder, Q4_K_XL reviewer) | 1 task, 2 roles | reviewer sees the diff + task, not the builder's history |
| Planner → coders | planner on `qwen4-gsq-distributed` (long context), then `dual-fast` for coders | 1 plan, N subtasks | needs a mode switch between phases, or plan with less context on one card |
| Builder + test writer | `dual-fast` | 1 task, 2 roles | the test writer works from the spec, the builder from the tests |
| More agents than GPUs | `dual-fast` + gateway queue, or measured `--parallel 2` per instance | 3-4 | queueing is not concurrency; batch slots slow each stream |

## Isolation: one worktree per agent

```bash
git worktree add ../proj-a1 -b agent/a1-issue-101
git worktree add ../proj-a2 -b agent/a2-issue-102
```

- Each agent runs in its own worktree and branch: no shared working copy, no edit collisions, independent test runs.
- Pin each agent to one backend: explicit model ids (`qwen4/gsq-gpu0` in `../proj-a1`, `qwen4/gsq-gpu1` in
  `../proj-a2`), or the gateway's sticky alias `qwen4-gsq`. Never alternate a session between GPUs: its prompt cache
  lives on one card, and a move costs a full re-prefill.
- Agents' tools run on the CPU and in RAM: test suites and compilers of two agents compete with the engines' host
  memory. On 32 GB keep the engines' host side small (resident experts, direct Engram, small conversation caches) and
  watch available RAM.
- Clean up with `git worktree remove ../proj-a1` after merging; never delete directories by pattern.

## Roles that work with local models

- **Reviewer:** give it the task, the diff and the test output; ask for concrete defects with file:line, not a rewrite.
  A fresh context avoids anchoring on the builder's reasoning and keeps the prompt short (fast prefill).
- **Test writer:** writes failing tests from the issue text before the builder starts; the builder must make them pass
  without editing them (`scripts/benchmarking/tamper_check.py` flags test edits).
- **Planner:** one long-context pass over the repository to split work into independent subtasks with clear file
  ownership, so coders do not touch the same files.
- Keep one model per role stable during a comparison; change one thing at a time.

## Throughput: tasks per hour, not tokens per second

```
tasks/hour = (tasks passed) / (wall-clock hours from first start to last finish)
```

Measure on a fixed task set (e.g. the kit's six frozen SWE-bench tasks, or a dozen from your own repositories with tests),
one attempt each, same prompts, same time limit:

| Run | Layout | What to record |
|---|---|---|
| Baseline | 1 agent, 1 GPU (`single-gpu-fast`) | pass count, wall time, per-task time, decode/prefill, cache hit rate |
| Two builders | 2 agents, `dual-fast`, tasks split in two queues | same, per agent, plus host RAM peak and queue waits |
| Builder + reviewer | 2 roles | same, plus defects caught by the reviewer, extra wall time per task |

Report the pass rate next to tasks/hour: a layout that is faster but passes fewer tasks is not better. A plausible
outcome for two builders is 1.5-1.9x the baseline tasks/hour if both cards hold their model well and the host is not the
bottleneck; that is a hypothesis to test, not a result.

## Safety

- One agent's runaway (a test that allocates memory, an infinite loop) can starve the engines: keep the watchdog armed
  on the engine PIDs and set agent step and time limits.
- Do not give agents access to the model host's service controls or key files.
- Review merges from agent branches as you would any contribution.
