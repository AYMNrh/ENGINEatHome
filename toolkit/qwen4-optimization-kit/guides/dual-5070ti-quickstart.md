# Quickstart: 2x RTX 5070 Ti 16 GB + 32 GB RAM

From a machine with two RTX 5070 Ti to a working local Qwen4 endpoint, one safe step at a time.

> **Status.** Every dual-GPU configuration here is **PROPOSED**: derived from our single-GPU measurements, the Strata
> v0.2.29 documentation and a third-party report, and **never run on this machine**. Each step below is also the test
> that validates it. 1M context is an **untested target**.

Prerequisites: the normal [QUICKSTART.md](../QUICKSTART.md) up to "install Strata" and "download the GSQ profile's
files" (one copy, ~39 GB). Python 3.10+. Paths below use `KIT` for the kit folder and `MODES` for
`KIT/skills/multi-gpu-optimization/profiles/example-configurations`.

## 0. Look before you plan (read-only, 2 minutes)

```bash
python KIT/scripts/hardware-detection/detect_hardware.py
python KIT/skills/multi-gpu-optimization/scripts/hardware-audit/gpu_topology_audit.py --json audit.json
```

Write down: which card drives the monitor (`display=Enabled`), each card's PCIe width (x16/x8/x4) and generation,
available RAM with your usual apps open, Windows commit limit and committed (or Linux swap). Check the PSU label:
two 5070 Ti can draw ~600 W together.

## 1. Plan memory (read-only)

```bash
python KIT/skills/multi-gpu-optimization/scripts/memory-estimation/dual_gpu_plan.py --display-gpu 0 --ram-avail-gib 24 --os windows
```

Use your own numbers (`--display-gpu -1` if the monitor is on the CPU's graphics; `--os linux`). Every mode you plan
to use must say OK at the context you want. Typical result on 32 GB: Mode A (two instances) OK up to ~256K per
instance, split modes OK up to 1M with the KV on the GPUs (estimates, ±15 %).

## 2. One card at a time (stage 1)

```bash
python KIT/scripts/launch/serve.py start KIT/profiles/desktop-gsq-fast/profile.json --gpu 0 --port 8097
python KIT/scripts/launch/smoke_test.py --url http://127.0.0.1:8097
python KIT/scripts/benchmarking/q4bench.py --url http://127.0.0.1:8097 --label gpu0-solo --out stage1.jsonl --corpus <some source tree> --depths 4096,32768
python KIT/scripts/launch/serve.py stop --port 8097
```

Check `nvidia-smi` shows the card's memory back to idle, then repeat with `--gpu 1`. On 32 GB note the engine's RAM:
this validated profile uses an arena (all experts pinned in RAM, ~19-22 GiB on our 64 GB desktop). If available RAM
falls under 2 GiB, stop it and continue with the split modes, which keep the host small.

Reference (our desktop, one card, 64 GB RAM): 288 / 271 tok/s decode at 4.3K / 29K. Your cards should be in the same
range; a gap over ~15 % needs an explanation (PCIe width, display, temperature, power limit).

## 3. First multi-GPU mode: single-fast (stage 2-3)

The simplest one: one model split over both cards, small host footprint.

```bash
python KIT/scripts/launch/multi_serve.py check  MODES/dual-gpu-balanced.json
python KIT/scripts/launch/multi_serve.py up     MODES/dual-gpu-balanced.json --dry-run
python KIT/scripts/launch/multi_serve.py up     MODES/dual-gpu-balanced.json
python KIT/scripts/validation/dual_gpu_verify.py --endpoint split=http://127.0.0.1:8099 --expect-split
python KIT/scripts/validation/api_conformance.py --url http://127.0.0.1:8099
```

`dual_gpu_verify` must print VERIFIED (both GPUs busy during one request) and show a "layer split" line from the engine
log. If only one GPU works, see Strata issue #8011 in
[engine-compatibility.md](../skills/multi-gpu-optimization/references/engine-compatibility.md).

## 4. Two agents: dual-fast (stage 2-4)

```bash
python KIT/scripts/launch/multi_serve.py switch MODES/dual-gpu-independent-gsq.json
python KIT/scripts/monitoring/watchdog.py --pidfile KIT/logs/serve-8097.pid --pidfile KIT/logs/serve-8098.pid --stop newest &
python KIT/scripts/validation/dual_gpu_verify.py --endpoint gpu0=http://127.0.0.1:8097 --endpoint gpu1=http://127.0.0.1:8098
python KIT/skills/multi-gpu-optimization/scripts/benchmarking/concurrent_bench.py \
       --endpoint gpu0=http://127.0.0.1:8097 --endpoint gpu1=http://127.0.0.1:8098 --corpus <source tree> --out results/dual-fast
```

`switch` stops the previous mode, waits until each GPU's memory is back to its idle baseline, then starts the new one
(and restores the old one if the new one fails). The benchmark prints solo vs together numbers and warns on memory
pressure.

## 5. Pick your daily mode

| You mostly... | Mode | Endpoint(s) |
|---|---|---|
| run two agents (or two people) at once | `dual-fast` | 8097 + 8098 |
| run one agent and want the most headroom | `single-fast` | 8099 |
| read very long documents | `single-long` ([ladder](dual-gpu-long-context.md)) | 8099 |
| want the highest fidelity per answer (extra 47 GB download) | `single-quality` | 8099 |
| only need one agent and one card is enough | `single-gpu-fast` (the second card stays free) | 8097 |

## 6. Make it a service, add clients

- Service + gateway + keys: [hosting-openai-api.md](hosting-openai-api.md)
- OpenCode on this machine or a laptop: [opencode-integration.md](opencode-integration.md)
- Access from another computer (LAN or Tailscale, never the open internet): [remote-access.md](remote-access.md)
- Several agents, worktrees, reviewer: [multi-agent-coding.md](multi-agent-coding.md)

Before calling a mode "validated on this machine", run stage 5 (an hour of real use with the watchdog armed) and keep
the results: [benchmarking.md](../skills/multi-gpu-optimization/references/benchmarking.md).
