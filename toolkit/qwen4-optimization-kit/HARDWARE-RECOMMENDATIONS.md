# Hardware recommendations

Two machines were measured in depth. The numbers below come from the saved captures in [benchmarks/raw/](benchmarks/raw/README.md)
and [benchmarks/LEADERBOARD.md](benchmarks/LEADERBOARD.md). Advice for other GPUs at the end is extrapolation and is
labelled as such.

Units: decode and prefill in tokens/s on fresh prompts with thinking off and 256-token answers, at the *actual* prompt
length (4.3K / 29K / 106K / 213K tokens). "Agent replay" is the median decode over six short, tool-calling turns. KLD and
top-1 are measured against UD-Q8_K_XL with the Q8_0 Engram (see [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md)).

---

## A. RTX 5070 Ti 16 GB (Blackwell sm_120), Ryzen 7 7800X3D, 64 GB DDR5, Windows 11 (native)

The binding constraints on this machine:

- **VRAM.** Decode collapses once total VRAM use passes about 15.5 GB of the 16 GB card (WDDM), and Windows itself used
  about 1.9 GB.
- **Windows commit, not physical RAM.** WDDM charges the GPU allocation to commit, and pinned arenas are private commit.
  The commit limit was 100.8 GiB (64 GB RAM plus the page file). At rest the interactive desktop already had about
  47-61 GiB committed.

### Recommended for coding: `desktop-gsq-fast` ([profile](profiles/desktop-gsq-fast/README.md))

| Setting | Value |
|---|---|
| Weights | ISTA-DASLab **Qwen4-35B-A3B GSQ-RCO IQ3_XXS** (experts IQ1_M-IQ3_S chosen per layer by RCO search; 15.5 GB shard 1) |
| Engine | Strata 0.1.77, native Windows (release v0.2.29, CUDA 13 package) |
| Drafter | 2026-12-07 MTP draft layer, depth 2 (`--spec 3`), compact iq4_nl pack |
| Prompt lookup | off (`--suffix-draft 0`) |
| Engram | Q8_0, read directly from the SSD (`--ple-io direct`) |
| KV | INT8, 20,480 cells per sparse-attention layer on the GPU, the rest pinned in RAM; 262,144 tokens |
| Other | learned expert profile, `--vram-reserve-mib 1024`, prefill chunk 4096 |

| Measured | Value |
|---|---|
| Decode 4.3K / 29K (this exact profile) | **288 / 270-271 tok/s**; earlier sessions with the same drafter: 272-296 / 272-301 |
| Prefill 4.3K / 29K, TTFT | 4,636 / 6,454-6,513 tok/s; 0.9 s / 4.5 s |
| Agentic coding (6 frozen SWE-bench Verified tasks, 1 attempt each) | **6/6 strict in 28.1 min**, agent-side decode 265.7 tok/s, prefill 2,497 tok/s, 98.3 % of prompt tokens from the prefix cache |
| GPU experts | 8,083 of 10,240 slots (79 %), 99.3 % decode hit rate |
| Memory | VRAM 14.1 GB peak; engine RAM 21.6 GiB; peak commit 93.7 / 100.8 GiB; min available RAM 7.8 GiB |
| Quality | KLD 0.118 / top-1 87.0 % (stored, Q8_0 Engram); runtime KLD 0.119 |
| Tool reliability | 311 calls, 2 invalid (both recovered), 0 refusals in the coding run; the 32-case tool suite scored 29-31/32 (it sometimes declined the `bash` tool) |

**Why it wins here.** It has the smallest experts, so 79 % of them fit in the roughly 8 GiB left on the GPU. On a
VRAM-starved card residency drives speed. It decoded 27 % faster than Q4_K_XL at equal settings and needs 5 GiB less RAM.

**Trade-offs.** It has 2.9x the KLD of Q4_K_XL (87 % vs 92.5 % top-1 agreement) and a few more tool refusals in short
tests. Its coding result held in our six-task subset; that is a small sample, not proof of general capability.

### Alternative 1: `desktop-q4kxl`, higher numerical fidelity ([profile](profiles/desktop-q4kxl/README.md))

These are the same settings as gsq-fast with Unsloth **UD-Q4_K_XL** weights. It is the controlled comparison: only the
weights differ.

| Measured | Value |
|---|---|
| Decode 4.3K / 29K | 207 / 203-204 tok/s |
| Agentic coding | **6/6 strict in 42.6 min**; agent-side decode 216 tok/s |
| Quality | KLD **0.041** / top-1 **92.5 %**; 0 invalid tool calls; 31-32/32 tool suite |
| Memory | VRAM 14.1 GB; engine RAM 26.5 GiB; peak commit 92.7 GiB, which needed an idle 5 GB app stopped |
| GPU experts | 4,335 slots (42 %) |

Choose it when output fidelity matters more than speed (general chat, writing, non-agentic work) and you have about 5 GiB
of commit to spare.

### Alternative 2: `desktop-max-intelligence`, maximum numerical fidelity ([profile](profiles/desktop-max-intelligence/README.md))

Custom **Q6_K experts plus BF16 dense projections** ("MIX-Q6E-BF16D"). It is built from Unsloth's UD-Q6_K_XL, replacing
300 dense tensors with the BF16 versions from UD-Q8_K_XL. The recipe is in [guides/mixed-precision.md](guides/mixed-precision.md).

| Measured (Strata 0.1.74, older MTP, prompt lookup on) | Value |
|---|---|
| Quality | KLD **0.0236** / top-1 **94.33 %**: the closest to the reference of everything measured, better than plain Q8_0 (0.0285) |
| Decode 4.3K / 29K / 106K | 148.8 / 151.5 / 143.4 tok/s (512 MiB reserve); 142.4 / 142.6 / 134.8 (1024 MiB reserve) |
| Agentic coding | 6/6 strict in 54.0 min (older engine, so not directly comparable with the two rows above) |
| Memory | VRAM 15.3 GB; engine private 47 GiB; peak commit 89-91 GiB |

**Disadvantages.**

- It is slowest: 2,257-2,509 expert slots (22-25 %) on the GPU.
- The 512 MiB reserve leaves too little VRAM for anything else on the GPU (a browser video can tip it over the WDDM cliff).
- It needs about 123 GB of disk during preparation.
- It was not re-validated with the 2026-12-07 MTP on Strata 0.1.77. On 0.1.77 without speculation it decoded 102-109 tok/s.

### Alternative 3: `desktop-max-context`, prompts up to about 1M tokens ([profile](profiles/desktop-max-context/README.md))

The same custom weights with Q4_0 KV, `--max-context 1048576` and a 1 GiB conversation cache.

| Actual prompt | Prefill | TTFT | Decode | Needles |
|---|---|---|---|---|
| 846,782 | 3,036 tok/s | 279 s | 82.9 | found |
| **1,020,043** | 2,790 tok/s | 366 s | **83.1** | found |

Memory peaked at 92.2 GiB commit with 8.5 GiB available (Strata 0.1.74, dedicated machine). With the desktop's normal
background load, UD-Q4_K_XL reached 811,392 tokens at 96.7 tok/s (Engram via mmap) and failed at about 1.0M on commit. Use
this profile only for genuinely long single documents. Below 256K, the 256K profiles are faster.

### Profile comparison (desktop)

| | gsq-fast | q4kxl | max-intelligence | max-context |
|---|---|---|---|---|
| Best for | agentic coding, throughput | fidelity with good speed | reference-quality output | 300K-1M token documents |
| Decode at 29K | ~270 | ~203 | ~150 | ~83 at 1M |
| KLD / top-1 | 0.118 / 87.0 % | 0.041 / 92.5 % | 0.024 / 94.3 % | 0.024 / 94.3 % |
| Engine RAM (approx.) | 21.6 GiB | 26.5 GiB | 33-47 GiB | 48 GiB private at 1M |
| Validated engine | 0.1.77 | 0.1.77 | 0.1.74 | 0.1.74 |
| Disk (final / peak) | ~39 / 57 GB | ~47 / 74 GB | ~57 / 123 GB | same files |

---

## B. RTX 2080 Ti 22 GB (Turing sm_75, a memory-modded card), Ryzen 5 2600, 32 GB DDR4, Ubuntu

The binding constraints: 32 GB of RAM (30 GiB visible), no BF16 tensor cores, and power and heat. The card ran
permanently capped at 175 W. 22 GB is enough to hold **every** routed expert of IQ4_XS.

### Recommended: `server-iq4xs` ([profile](profiles/server-iq4xs/README.md))

| Setting | Value |
|---|---|
| Weights | Unsloth **UD-IQ4_XS** (experts 16.25 GiB, dense 2.30 GiB) |
| Engine | Strata 0.1.77, native Linux (release v0.2.29, CUDA 12.9 package) |
| Drafter | 2026-12-07 MTP, **depth 3** (`--spec 4`) |
| Prompt lookup | engine default (on) |
| Engram | IQ4_NL, locked in RAM (`--ple-io ram`; needs memlock unlimited) |
| Experts | `--resident-experts`, uniform profile: **all 10,240 slots on the GPU** |
| KV | INT8, 20,480 GPU cells per sparse-attention layer, the rest pinned in RAM (2.6 GiB at 256K); 262,144 tokens |
| Power | 175 W cap (`nvidia-smi -pl 175`), optional |

| Measured (two passes, medians) | Value |
|---|---|
| Decode 4.3K / 29K / 106K / 213K | **137.2 / 128.4 / 101.8 / 101.2 tok/s** |
| Draft acceptance (same depths) | 0.59 / 0.61 / 0.44 / 0.45 (2.8 tokens per verify step at 29K) |
| Agent replay (6 turns, ~15K final prompt) | **171.8 / 172.2 tok/s** in the two passes; 12/12 valid tool calls |
| Prefill | ~1,490-1,630 tok/s; TTFT 2.8 s at 4.3K, 18 s at 29K, 67 s at 106K, 142 s at 213K |
| Memory | VRAM 21.3 GB; engine RSS ≤ 23.1 GiB; min available RAM ≥ 6.8 GB; no swap |
| Quality | KLD 0.055 / top-1 91.0 % (stored); runtime KLD 0.057; correctness gate passed (36/36 answers, 6/6 parallel tool calls, 0 parser failures) |
| Agentic coding | 5/6 strict in 35.7 min on 0.1.77, with depth 2, lookup off and `STRATA_BF16_TC=1`. The miss was a tool-format slip: a `read_file` call written as text. Earlier run: 6/6 in 58.1 min on the older ac85058 engine |

### Why IQ4_XS and not GSQ on this card

GSQ IQ3_XXS was the clear winner on the 16 GB desktop but loses here:

1. **Residency.** IQ4_XS already puts all 10,240 experts on the GPU. GSQ's smaller experts buy no extra residency, so its
   main advantage is gone.
2. **Kernels.** GSQ's IQ1_M-IQ3_S expert formats decoded 4-12 % slower than IQ4_XS on Turing at identical settings
   (130 / 121 / 100 / 102 vs 142 / 126 / 113 / 109 tok/s at 4.3K-213K).
3. **Fidelity.** KLD 0.119 vs 0.057.
4. **Coding.** It scored 6/6 against IQ4_XS's 5/6 but took 52.5 instead of 35.7 minutes, with more energy per solved task
   (19.6 vs 17.3 Wh).
5. **Its spare VRAM did not help.** Keeping the whole 256K KV in VRAM (GSQ fits it, 18.6 GB) cut PCIe traffic but not
   decode time, because Strata's sparse attention reads only about 2,048 selected cells per token.

### Alternative for fresh long documents: `server-iq4xs/profile-longdoc-depth2.json` (not the default)

MTP depth 2 with prompt lookup off.

| | Depth 3 + lookup (production) | Depth 2, no lookup (alternative) |
|---|---|---|
| Decode 4.3K / 29K / 106K / 213K | 137.2 / 128.4 / 101.8 / 101.2 | **147.9 / 133.2 / 112.3 / 108.7** |
| Agent replay | **171.8 / 172.2** | 160.5 / 160.8 |

It is 8-10 % faster on fresh 106K-213K prompts and 7 % slower on short agent turns. Production keeps depth 3 because the
server mostly serves coding agents. Use the alternative for one-shot long-document work.

### Experimental: `server-long-context` (up to about 1M tokens) ([profile](profiles/server-long-context/README.md))

Q4_0 KV (5.6 GiB pinned for 1M), 1 GiB conversation cache, MTP depth 2.

| Measured | Value |
|---|---|
| Decode 4.3K / 29K / 106K / 213K / 478K / 980K | 113.6 / 105.4 / 94.2 / 88.6 / 87.6 / 76.4 tok/s |
| At 979,629 tokens | prefill 934 tok/s, TTFT 17.5 min, needles found |
| Memory | engine RSS 26.8 GiB; min available 4.1 GB on a 32 GB machine |

It passed the correctness gate. It is one long-context capture, so treat it as experimental; it is the tightest fit in
this kit.

### Power cap

Short tests at 175 / 200 / 225 / 250 W gave decode 106 / 116 / 119 / 119 tok/s at 4K. 200 W is the knee: +6-9 % decode
for +14 % power. We kept 175 W for heat and noise. Any change needs a thermal soak test; the modded card's VRAM temperature
was not readable.

---

## C. Other GPUs (extrapolation, not measured)

The rule that held on both machines: **maximize GPU expert residency first, then fidelity, then tune drafting for your
workload.** Use `scripts/hardware-detection/feasibility.py` for numbers, then confirm with a short load and benchmark.

| GPU class | Likely starting point (hypothesis) | Reasoning |
|---|---|---|
| 24 GB Ampere/Ada (RTX 3090 / 4090) | `server-iq4xs` settings (all experts resident); try UD-Q4_K_XL if about 23.5 GB fits with your OS share | IQ4_XS experts 16.25 GiB plus about 3.6 GiB overhead fit with room; Q4_K_XL (19.9 GiB of experts) is borderline |
| 32 GB (RTX 5090) | UD-Q4_K_XL fully resident, or the Q6 + BF16 mix (about 27 GiB) for fidelity | residency is no longer the constraint, so spend VRAM on precision |
| 16 GB on Linux | `desktop-gsq-fast` settings with `--ple-io ram` or `direct` | Linux has no WDDM commit charge, but the same VRAM limit |
| 12 GB | GSQ IQ3_XXS with partial residency; expect well under the 16 GB numbers | about 60 % of experts would fit; PCIe expert streaming dominates |
| Turing / pre-Ampere | IQ4_XS / Q4_K; avoid BF16-heavy mixes | no BF16 tensor cores; selective BF16 cost decode on the 2080 Ti |
| Blackwell with NVFP4 | consider Basalt's NVFP4 pack for raw speed | fastest decode measured (260-274 tok/s) but the lowest fidelity (KLD 0.066) and 1/10 valid tool calls in our replay |
| 2x 16 GB (e.g. 2x RTX 5070 Ti), 32 GB RAM | GSQ IQ3_XXS: one instance per card (`dual-fast`) for two agents, or one model split over both (`single-fast`, `single-long`, `single-quality`) | two cards are two 16 GB budgets, not one 32 GB pool; see the [mode chooser](README.md#two-gpus-which-operating-mode) and [guides/dual-5070ti-quickstart.md](guides/dual-5070ti-quickstart.md) (PROPOSED, not run by us) |

Before buying hardware for this model: on MoE models, VRAM capacity (expert residency) and host RAM (Engram, KV, expert
complement) matter more than peak compute.
