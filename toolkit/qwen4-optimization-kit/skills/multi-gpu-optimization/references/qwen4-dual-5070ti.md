# Qwen4-35B-A3B on 2x RTX 5070 Ti 16 GB + 32 GB RAM

The concrete plan for the target machine. **Nothing on this page has been run on that machine.** CPU, motherboard,
PCIe layout and OS are unknown until the hardware audit runs; every number below is labelled.

## What we know

| Fact | Label |
|---|---|
| One RTX 5070 Ti + 64 GB RAM, Windows, GSQ IQ3_XXS, Strata 0.1.77, 256K: decode 288 / 271 tok/s at 4.3K / 29K, 266 tok/s agent, 14.1 GB VRAM, 79 % experts on the GPU, engine RAM 21.6 GiB (arena) | MEASURED (1 GPU) |
| Same card, six frozen SWE-bench Verified tasks: 6/6 in 28.1 min | MEASURED (1 GPU) |
| Strata splits Qwen4 over several NVIDIA cards (pipeline), per-card expert caches, no P2P needed | DOC (v0.2.29) |
| 2x RTX 5070 Ti, UD-Q4_K_XL, 262K, split by hand-edited config: 244.7 tok/s chat decode, 4K prompt 3,809 tok/s, 16K 6,534 tok/s, all experts resident | THIRD-PARTY (#8011, engine 0.1.74) |
| Two independent models on two NVIDIA cards | not documented as run (DOC) |
| ~1M context on ONE card: 1,020,043 tokens on one RTX 5070 Ti with 64 GB RAM (Q6+BF16 mix, Q4_0 KV, engine 0.1.74, ~48 GiB host private memory, needles found, 83 tok/s); 979,629 tokens on the 2080 Ti 22 GB with 32 GB RAM (IQ4_XS, 0.1.77) | MEASURED (1 GPU) |
| 1M context on 2x 16 GB + 32 GB RAM | UNTESTED TARGET |

## Preferred model and why

**GSQ-RCO IQ3_XXS** (experts 11.3 GiB, dense 2.4 GiB): the validated desktop coding default. It is the only Qwen4
quant where one full instance fits on **each** 16 GB card with most experts resident, which is what Mode A needs; in a
split it leaves the most room for context. UD-Q4_K_XL (experts 19.9 GiB) is the quality option and only makes sense
split over both cards.

## The four operating modes (kit profiles)

| Mode | Profile / mode file | Endpoints | Model ids | Memory plan (PROPOSED) | Expected behaviour (hypothesis) |
|---|---|---|---|---|---|
| `dual-fast` (A) | `profiles/dual-fast` / `dual-gpu-independent-gsq.json` | 8097 (GPU 0), 8098 (GPU 1) | `qwen4-gsq-gpu0`, `qwen4-gsq-gpu1` | 64K start; GPU 0 ~79 %, GPU 1 ~100 % experts on GPU; host ~13 GiB | each near the single-card baseline; some interference when both decode |
| `single-fast` (B) | `profiles/single-fast` / `dual-gpu-balanced.json` | 8099 | `qwen4-gsq-distributed` | 100 % experts on GPU; host ~5 GiB | per-token speed close to the single card, better prefill and no expert misses |
| `single-long` (C) | `profiles/single-long` / `dual-gpu-max-context.json` | 8099 | `qwen4-gsq-long` | 256K → 512K (int8) → 1M (q4_0), KV on the GPUs | long documents; decode falls with depth as on one card |
| `single-quality` (B') | `profiles/single-quality` / `dual-gpu-max-intelligence.json` | 8099 | `qwen4-q4kxl-distributed` | 90-100 % experts on GPU up to 256K | THIRD-PARTY: ~245 tok/s chat decode |

All four keep both GPUs busy with **one** mode at a time; `multi_serve.py switch` moves between them.

**VRAM-first placement:** every profile first fills the GPUs (experts, KV) and only then uses host RAM. On 32 GB the
host-side choices are fixed: `--resident-experts` (no arena per process), Engram Q8_0 `--ple-io direct` (no locked
copy), an explicit `--conversation-cache-mib`, and a KV window only when a card is short.

## Steps on the target machine

1. Audit: `gpu_topology_audit.py --json audit.json` and the kit's `detect_hardware.py`. Decide which card drives the
   display; note PCIe widths.
2. Plan: `dual_gpu_plan.py --display-gpu <n> --ram-avail-gib <measured> --os <os>` for GSQ (and `--model ud-q4kxl`).
3. Install Strata v0.2.29 and download GSQ IQ3_XXS + MTP + Engram Q8_0 **once** (QUICKSTART). ~39 GB final disk.
4. Stage 1: `serve.py start profiles/desktop-gsq-fast --gpu 0`, correctness gate, q4bench 4K/32K; stop; verify release;
   same on `--gpu 1`. Compare with the MEASURED desktop numbers (288 / 271 tok/s): a gap above ~15 % needs explaining
   before going on.
5. Stage 2-4 for `single-fast` (simplest multi-GPU mode, no host pressure): `multi_serve.py up dual-gpu-balanced.json`,
   `dual_gpu_verify.py --expect-split`, `api_conformance.py`, q4bench.
6. Stage 2-4 for `dual-fast` at 64K: `multi_serve.py switch dual-gpu-independent-gsq.json`, `dual_gpu_verify.py` with
   both endpoints, `concurrent_bench.py` solo then together, with the watchdog armed on both PIDs.
7. `single-long`: the ladder in [guides/dual-gpu-long-context.md](../../../guides/dual-gpu-long-context.md); stop at the
   first stage that fails its checks.
8. `single-quality` only if the owner wants it (extra ~47 GB download).
9. Stage 5 for the mode(s) the owner will use daily; then the service set-up (`scripts/hosting/`) and the gateway.

## Risks to check first

- **Windows commit** with two busy cards (WDDM charges ~2x15 GB) on 32 GB RAM: the planner's `commit~` column must fit
  under `commit limit - committed at rest - 1.5 GiB`. If it does not, the owner can enlarge the page file or use Linux;
  do neither unasked.
- **Resident-experts on Windows**: a poor fit on our busy 64 GB desktop (commit pressure). Here it is required for Mode A;
  measure it in stage 2.
- **A chipset x4 slot** for the second card: Mode A's GPU 1 instance is expected to hold all its experts, which makes
  the link matter less; in a split give the slower-link card the smaller layer share if prefill suffers.
- **Installer writes one GPU (#8011)**: the kit's `serve.py --gpu 0,1` writes the array form itself; still verify.
- **RTX 50 compact format on several GPUs (unverified note in 0.2.24)**: watch the engine log for a refusal.
- **PSU and heat** under both cards at once: check before stage 4.
