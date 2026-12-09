# Qwen4 Optimization Kit

Everything learned in a two-machine research campaign (November-December 2026) on running **Qwen4-35B-A3B** locally:
validated configurations, the reasoning behind them, reusable scripts, benchmark evidence, and an AI-agent skill that
applies the same method to other hardware and other models.

It contains knowledge, scripts, configuration templates and measurements: no model weights, engine binaries or private
data. Every model and engine file is referenced by its official URL, pinned revision and SHA256 (see [SOURCES.md](SOURCES.md)).

## Start here

| You want to... | Read |
|---|---|
| Get a working Qwen4 endpoint quickly | [QUICKSTART.md](QUICKSTART.md) |
| Know which configuration suits your GPU | [HARDWARE-RECOMMENDATIONS.md](HARDWARE-RECOMMENDATIONS.md) |
| Let an AI coding agent do the setup | the prompt below + [skills/local-llm-optimization/SKILL.md](skills/local-llm-optimization/SKILL.md) |
| Understand and customize the optimizations | [guides/README.md](guides/README.md) (technical guide) |
| See the numbers | [benchmarks/LEADERBOARD.md](benchmarks/LEADERBOARD.md), [MODEL-CARDS/](MODEL-CARDS/README.md) |
| Avoid our mistakes | [LESSONS-LEARNED.md](LESSONS-LEARNED.md), [guides/troubleshooting.md](guides/troubleshooting.md) |
| Use **two GPUs** (e.g. 2x RTX 5070 Ti) | [Two GPUs: which mode](#two-gpus-which-operating-mode) below, [guides/dual-5070ti-quickstart.md](guides/dual-5070ti-quickstart.md), [skills/multi-gpu-optimization/SKILL.md](skills/multi-gpu-optimization/SKILL.md) |
| Host it as an API for OpenCode, scripts or a laptop | [guides/hosting-openai-api.md](guides/hosting-openai-api.md), [guides/opencode-integration.md](guides/opencode-integration.md), [guides/remote-access.md](guides/remote-access.md) |

## The two validated production setups

| Machine | Configuration | Measured |
|---|---|---|
| RTX 5070 Ti 16 GB, 64 GB RAM, native Windows | **GSQ-RCO IQ3_XXS**, Strata 0.1.77, 2026-12-07 MTP depth 2, prompt lookup off, Q8_0 Engram read from the SSD, INT8 KV, 256K ([profile](profiles/desktop-gsq-fast/README.md)) | decode 288 / 271 tok/s at 4.3K / 29K; 266 tok/s during agentic coding; 6/6 on our six-task SWE-bench Verified subset in 28.1 min; 14.1 GB VRAM |
| RTX 2080 Ti 22 GB, 32 GB RAM, Ubuntu | **Unsloth UD-IQ4_XS**, Strata 0.1.77, 2026-12-07 MTP depth 3, engine-default prompt lookup, IQ4_NL Engram locked in RAM, INT8 KV, 256K, 175 W ([profile](profiles/server-iq4xs/README.md)) | decode 137 / 128 / 102 / 101 tok/s at 4.3K / 29K / 106K / 213K; 172 tok/s on the 6-turn agent replay; all 10,240 experts on the GPU |

Both serve an OpenAI-compatible API (`/v1/chat/completions`, streaming, tool calls) that OpenCode, Claude Code proxies,
Codex-style clients and anything else speaking the OpenAI protocol can use.

## Two GPUs: which operating mode

Preferred model: **GSQ-RCO IQ3_XXS** (the validated 16 GB coding default). Two 16 GB cards are never one 32 GB pool:
the model runs either once per card or once across both cards. Pick by workload:

| If you mostly... | Mode | Endpoint(s) | Why |
|---|---|---|---|
| run two agents or two people at once | **`dual-fast`**: one GSQ instance per GPU | 8097 `qwen4-gsq-gpu0`, 8098 `qwen4-gsq-gpu1` | no traffic between cards; each near single-card speed; 64K to start (host RAM limits it on 32 GB) |
| run one agent and want maximum headroom | **`single-fast`**: GSQ split over both GPUs | 8099 `qwen4-gsq-distributed` | every expert on a GPU, small host footprint |
| read very long documents | **`single-long`**: GSQ split, KV on both GPUs | 8099 `qwen4-gsq-long` | 256K → 512K → 1M ladder; host stays ~5 GiB |
| want the highest fidelity per answer | **`single-quality`**: UD-Q4_K_XL split | 8099 `qwen4-q4kxl-distributed` | needs both cards; extra 47 GB download |
| only need one agent and one card is enough | `single-gpu-fast` | 8097 | a split adds hand-off cost and gains nothing |

An optional gateway on **8080** gives one endpoint for all of them (explicit ids, or the alias `qwen4-gsq` that keeps
each agent session on the same GPU), with API keys, a bounded queue, cancellation and transactional mode switching
(`scripts/launch/multi_serve.py switch`: stop, verify GPU memory is released, start, roll back on failure).

**Evidence levels.** *Validated single-GPU measurements*: the two production setups above. *Documented engine
capabilities*: Strata v0.2.29 layer split, batch slots, replicas (read 2026-12-09). *Third-party*: 2x RTX 5070 Ti with
UD-Q4_K_XL split, 244.7 tok/s chat decode (Strata issue #8011). *Proposed configurations*: all four modes above; never run
on a two-GPU machine by us. *Untested target*: 1M context on 2x 16 GB. The
[dual-GPU quickstart](guides/dual-5070ti-quickstart.md) turns a proposed mode into a validated one, stage by stage.

## Prompt for your AI coding agent

Give this to Claude Code, Codex or OpenCode, opened in this folder:

> Read this optimization toolkit and inspect my hardware. Use the validated methodology to install and configure the best
> local Qwen4 inference setup for my machine. Reuse the provided scripts and configurations. Do not blindly copy
> hardware-specific settings. Calculate memory and storage requirements first, validate correctness, benchmark actual
> performance and preserve system stability.

With two or more GPUs, add: *"This machine has several GPUs: also follow skills/multi-gpu-optimization/SKILL.md. Treat
every dual-GPU configuration as proposed until it passes its validation stages here."*

The agent should start with [skills/local-llm-optimization/SKILL.md](skills/local-llm-optimization/SKILL.md). That file
is also self-contained, so you can install it as a skill in your agent (`.claude/skills/`, `~/.codex/skills/` or the
equivalent folder) and reuse it for other models.

## Folder map

```text
README.md                   this file
QUICKSTART.md               clean machine -> working endpoint (Windows and Linux, copy-paste)
HARDWARE-RECOMMENDATIONS.md validated configurations, trade-offs, what to pick for other GPUs
LESSONS-LEARNED.md          the 15 most valuable findings, measured vs hypothesis
SOURCES.md                  every upstream file: URL, revision, size, SHA256
LICENSES.md                 upstream licenses and attribution
guides/                     technical guide: quantization, expert placement, Engram, KV/context, speculative decoding,
                            native execution, mixed precision, agentic coding, troubleshooting, engine upgrades;
                            two GPUs, hosting, OpenCode, remote access, long context on two cards, multi-agent coding
skills/local-llm-optimization/  reusable agent skill (SKILL.md + references + helper scripts)
skills/multi-gpu-optimization/  multi-GPU skill: topology audit, per-GPU memory planner, modes A-D, concurrent benchmark,
                            engine support (dated), example mode files
profiles/                   launch templates: validated single-GPU configurations + proposed dual-GPU modes
                            (dual-fast, single-fast, single-long, single-quality)
scripts/                    hardware detection, installation, downloads, conversion, launch (serve, multi_serve),
                            gateway, hosting (Task Scheduler, systemd, keys), monitoring, validation, benchmarking
benchmarks/                 curated leaderboard, methodology, results.json, raw evidence (JSONL)
MODEL-CARDS/                one card per model: recommended, alternative, historical, rejected
```

## Requirements

- An NVIDIA GPU (validated: Turing sm_75 and consumer Blackwell sm_120; the engine package also targets sm_86/89).
- A recent NVIDIA driver (R580+ for the CUDA 13 packages; the validated Windows machine ran 621.x, the Linux one 580.x).
- Python 3.10+ (3.11-3.14 tested). All kit scripts use only the standard library, except where noted.
- Disk: about 40-75 GB during setup for the recommended profiles (calculated per profile by `scripts/downloads/download_models.py`).

## Honest limits

- Two machines, one or two runs per configuration. Desktop measurements vary about ±5-20 % between sessions because the
  desktop was an interactive machine; server measurements vary less than ±1 %.
- The coding evaluation is six frozen SWE-bench Verified tasks, one attempt each. It is not a SWE-bench score.
- KLD (numerical fidelity) and task success disagreed in our data. Neither alone is "intelligence".
- Strata is a fast-moving community engine. The pinned v0.2.29 release is what was validated; newer releases need the
  short re-qualification in [guides/engine-upgrades.md](guides/engine-upgrades.md).
