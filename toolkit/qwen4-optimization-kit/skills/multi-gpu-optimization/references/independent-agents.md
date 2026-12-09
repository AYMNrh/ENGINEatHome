# Independent agents on several GPUs

How to run more than one coding agent at once without losing the prompt cache, overloading the host, or pretending a
queue is concurrency.

## Three ways to serve N sessions

| Way | Concurrent decoding? | Memory cost per extra session | Per-session speed | When |
|---|---|---|---|---|
| One single-slot server, requests queue | **no**: one at a time | none | full, but sessions wait their turn | sessions mostly idle (human in the loop) |
| Batch slots on one model (`--parallel N`) | **yes** (engine-level) | one KV per slot | drops as N grows (shared bandwidth, union of experts) | many light sessions on one model copy |
| One instance per GPU (Mode A) | **yes** (separate engines on separate cards) | full instance (dense, drafter, KV, host overhead) | near single-GPU, minus shared-resource interference | 2 heavy agents on 2 cards |

They combine: Mode A with `--parallel 2` per instance gives four sessions on two cards, after measuring that the host
and VRAM budgets still hold (each slot adds KV; the planner's KV numbers scale by slot count).

## Session affinity

A coding agent resends its whole conversation every turn; the server reuses the part it has already processed (prefix
or conversation cache). That cache lives **in the engine that served the previous turn**. Sending turn 7 of a session to
the other GPU means a full re-prefill of, say, 60K tokens: tens of seconds lost and, under load, a queue for everyone.

Rules:

1. A session is pinned to one backend for its lifetime (or until that backend dies).
2. New sessions go to the least-loaded healthy backend.
3. Never round-robin or randomise per request.

The kit gateway (`scripts/gateway/gateway.py`) implements this for a pool alias (`qwen4-gsq` → `gpu0`, `gpu1`). The
session key is, in order: header `X-Session-Id` (or `x-opencode-session`), the body's `user`, else a hash of the model,
the first system message and the first user message (stable across one agent conversation). Pins expire after 2 hours
idle. Clients that can set a header should set `X-Session-Id`; it is the only key that survives a reworded first prompt.

Simpler alternative with no gateway: give each agent its own endpoint (`qwen4-gsq-gpu0` on 8097 for agent 1,
`qwen4-gsq-gpu1` on 8098 for agent 2). That is perfect affinity by construction.

## Queueing honestly

- The gateway's per-backend limit defaults to 1 (a single-slot Strata server). A second request to the same backend
  waits in the gateway queue; when the queue is full or the wait exceeds the timeout, the client gets **503 with
  Retry-After**, never a silent hang.
- If a backend runs batch slots, set its `max_concurrent` to the slot count; the gateway then forwards that many at
  once and the engine decodes them together.
- A client that disconnects cancels its turn: the gateway closes the upstream connection, and Strata stops generating.

## Host pressure with several agents

Agents run tests, compilers and language servers on the same machine. On 32 GB RAM with two engines (~13 GiB host for
two GSQ instances at 64K, PROPOSED) plus the OS, leave room for the agents' own processes: watch available RAM during
stage 5, and keep the watchdog armed on both engine PIDs (`watchdog.py --pidfile ... --pidfile ... --stop newest`).

## Worktrees, not shared checkouts

Two agents editing the same checkout corrupt each other's work. Give each agent its own git worktree and branch:

```bash
git worktree add ../proj-agent1 -b agent1/task-123
git worktree add ../proj-agent2 -b agent2/task-456
```

Point agent 1 at `qwen4-gsq-gpu0` in `../proj-agent1`, agent 2 at `qwen4-gsq-gpu1` in `../proj-agent2`. Merge through
normal review. Remove worktrees with `git worktree remove` when done (never delete directories by pattern).

## Roles (Mode D)

A builder and a reviewer, or a planner and a coder, can use different models on different cards: e.g. GSQ (fast) as the
builder on GPU 0 and a larger quant as the reviewer on GPU 1. On 16 GB per card a larger quant has fewer experts on the
GPU and more in host RAM, so check the plan (`dual_gpu_plan.py --model ud-q4kxl`, single-card rows) and measure.
The reviewer should get the diff and the task, not the builder's whole history: smaller prompts, faster reviews, less
anchoring. See [guides/multi-agent-coding.md](../../../guides/multi-agent-coding.md).

## Measuring multi-agent throughput

Report **tasks completed per hour** with a pass criterion (tests pass, no tampering), not tokens per second. Two agents
on two cards that each finish 80 % as fast as one agent alone deliver 1.6x the tasks per hour, if neither fails more.
Record wall time, pass/fail, per-agent decode and prefill, queue waits and host peaks.
