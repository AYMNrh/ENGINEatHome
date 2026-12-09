# Case study: two model copies, 30 GB of swap

## What happened

A quality job measured "runtime KLD": it runs the inference engine in a special mode (forced continuation, logits dump)
over a corpus. The benchmark runner was written so one script start did everything: start the server, optionally run
the correctness gate and speed tests, then run KLD. For a KLD-only call it still **started the server first**, then the
KLD tool started **its own engine** with the same ~21 GB model, on a 32 GB machine.

- Swap grew by ~30 GB written / 7 GB read over 66 minutes (average ~440 MiB swapped out per minute).
- The existing memory guard only checked `MemAvailable < 2 GiB`; available memory stayed ≥ 3.5 GiB because the kernel
  kept swapping, so the guard never fired.
- The KLD numbers were still valid (placement does not change the arithmetic), the server recovered, but the run broke
  the "no sustained swap" rule and degraded everything else on the machine for an hour.

## Root causes

1. Two engines with the same model were allowed to coexist (no "release verified" step).
2. The guard watched a level (available memory) but not a rate (swap-out), so steady paging went unnoticed.
3. The KLD tool ran in its own session; the runner's cleanup did not reach it reliably.

## The fix (implemented in `scripts/benchmarking/guarded_run_linux.sh`)

- **One model resident at a time.** A KLD-only call never starts the server. Otherwise the server and its engine are
  stopped (TERM, then KILL after a grace period) and KLD starts only after release is **verified**: no engine process
  left, GPU memory ≤ 1 GiB, and available RAM ≥ the stopped engine's measured peak RSS + 2 GiB. If release is not
  confirmed within 120 s, KLD is refused (exit 5) and nothing is loaded.
- **Pre-load budget:** the server starts only with no other engine, an idle GPU and ≥ 24 GiB available (Qwen4 values).
- **Guards on level and rate:** stop the workload when available < 2 GiB, > 128 MiB swapped out within 60 s, or > 1 GiB
  swapped out since start. Clean runs swap out < 10 MiB; the incident would have been stopped within a minute.
- **Fail-safe cleanup:** an EXIT/INT/TERM trap kills the KLD process group, the server, the engine and the watchers. The
  KLD tool runs in its own process group (setsid) so a service manager's TERM to the runner still reaches it.

## Validation of the fix

1. An impossible memory budget → KLD refused in 10 s, no engine started.
2. Real run: server served one request, was unloaded, release verified (28.9 GB available, 0 engines, 1 MiB VRAM),
   then one-chunk runtime KLD = 0.03515 (identical to the earlier value), 0 MiB swapped, min available 10.8 GB
   (incident: 3.5 GB).

## General lessons

- Model-sized jobs need an explicit "release verified" gate between them; process exit ≠ memory released.
- Watch rates (swap-out per minute, pagefile writes), not only levels.
- Put cleanup in traps and give helper jobs process groups you control.
- Test the safety mechanism itself with an impossible budget before relying on it.
