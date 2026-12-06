# Qwen4-35B-A3B on the homelab server (RTX 2080 Ti 22 GB) and the desktop (RTX 5070 Ti 16 GB)

For the final campaign data, including the native Windows 0.1.74 and selective BF16 results, see the [leaderboard](leaderboard.md), [model cards](models/README.md), and [conversion method](mixed-precision.md). This report retains the historical capture context.

## Final status and production configurations (2026-12-04)

**Research is on hold** until the user asks for more. Production is consolidated on **Strata** on both machines:
PR #7774 engine `saatvik-viniak/Strata@ac85058` (q4_lite geometry), conversion tools and compact MTP from
`phosphorhouse/Strata@141ab27`. Strata does true sparse QSA attention (decode nearly flat with depth); llama.cpp b12977
does dense masked attention and was 1.5-2.8x slower. SGLang (NVFP4 + paged experts) was abandoned (Linux-only, WSL2
9p loading took 29 min, 16K recipe cap; image and NVFP4/DFlash2 files deleted). Magnitude: not benchmarked (on hold,
see the end of this document). **Swift was removed from the server on 2026-12-04 at the user's request**; the gateway
default is now `qwen4-256k` (re-download link: [removed-models-20261115.md](removed-models-20261115.md)).

### Server production: gateway profile `qwen4-256k` (default) and `qwen4-1m`

**Update 2026-12-05: `qwen4-256k` runs the released Strata engine 0.1.74** (Niko1221/Strata v0.2.26, prebuilt
linux-x86_64 CUDA 12.9 package with sm_75, runtime `~/llm/runtimes/strata-qwen4-0.1.74`, serving layer from tag
`119f81f2e`): same flags and model files, +11-13 % decode (see "Strata 0.1.74 vs ac85058" below). `qwen4-1m` stays on
the ac85058 build until it is tested. `serve-strata.sh` now takes each profile's runtime from its config's `cwd`.

RTX 2080 Ti 22 GB, 32 GB RAM, **175 W permanently** (`gpu-power-limit.service`: persistence mode + `-pl 175` at boot,
plus the gateway unit's `ExecStartPre`). UD-IQ4_XS (all 10,240 experts in VRAM), Unsloth's IQ4_NL engram locked in RAM,
compact MTP depth 2. Build: CUDA 12.4, `-DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_GEOMETRY=q4_lite`, gcc-13 for C, C++
and the CUDA host; pinned runtime `~/llm/runtimes/strata-qwen4-ac85058`, models hard-linked in
`~/llm/models/qwen4-35b-a3b-iq4xs` (trunk SHA256 starts `2d1d1cd5`, engram `419b9385…`). The gateway launches
`serving/strata/serve-strata.sh <config>` with `serving/strata/strata-qwen4-256k.json` / `strata-qwen4-1m.json`
(service has `LimitMEMLOCK=infinity`). Engine flags:

```
strata --serve --pack iq4xs/pack-trunk40 --native iq4xs/qwen4-35b-a3b-trunk40.gguf
  --native-dense-gguf iq4xs/qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-engram-IQ4_NL-shard2.gguf --ple-io ram
  --expert-profile expert-profile-uniform-40x256.bin --expert-cache auto --resident-experts
  --mtp mtp-rt-iq4nl --mtp-draft-vocab mtp-rt-iq4nl/draft_vocab.bin --mtp-hnorm stream --mtp-q4 all --spec 3
  --kv int8 --kv-resident 20480 --max-context 262144 --yarn-orig-ctx 1048576 --prefill 4096 --vram-reserve-mib 512
qwen4-1m: same with --kv q4_0 --max-context 1048576 --conversation-cache-mib 1024
```

Memory: VRAM 21.3 GB (experts 16.25 GiB, dense ~2.3 GiB, MTP 0.83 GiB, KV window + workspace); RAM ~21-23 GiB
(engram 10.7 GiB locked, KV 2.66 GiB pinned, expert complement 1.59 GiB); 1M: KV 5.63 GiB pinned, RAM peak 24.3 GiB.
Gateway: apply 79 s (256K) / 103 s (1M), reasoning off/high verified, wrong model 409, SIGTERM stops the engine child;
`qwen4-256k` is marked **qualified**, `qwen4-1m` experimental. Inkling Balanced / Maximum / OBLITERATED stay available.

### Desktop production: native Windows Strata, UD-Q4_K_XL

RTX 5070 Ti 16 GB, 64 GB RAM. **Native Windows** (MSVC 2022 Build Tools + CUDA 13.3 under `the desktop benchmark directory\wintools`,
`-DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite`, binary `the desktop benchmark directory\strata-pr7774\build-win\strata.exe`;
the WSL2 build `~/q4lab/strata-pr7774/build-sm120/strata` is kept). Start: `bash the desktop benchmark directory\win_serve.sh NAME
the desktop benchmark directory/art/q4kxl "" 8097` (repo copy `bench/qwen4/desktop/windows/`), env `STRATA_NO_ARENA_THP=1`:

```
strata.exe --serve --pack art/q4kxl/pack-trunk40 --native art/q4kxl/qwen4-35b-a3b-trunk40.gguf
  --native-dense-gguf art/q4kxl/qwen4-35b-a3b-trunk40.gguf --ple-gguf hf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --ple-io ram --expert-profile art/learned-D4.bin --expert-cache auto
  --mtp art/mtp-rt-iq4nl --mtp-draft-vocab art/mtp-rt-iq4nl/draft_vocab.bin --mtp-hnorm stream --mtp-q4 all --spec 3
  --kv int8 --kv-resident 20480 --max-context 262144 --yarn-orig-ctx 1048576 --prefill 4096 --vram-reserve-mib 1024
long context (to ~800K actual): --kv q4_0 --max-context 1048576 --conversation-cache-mib 1024 --ple-io mmap
```

Memory: VRAM 15.0 GB (expert cache 3,878 slots / 7.54 GiB, under the ~15.5 GB WDDM cliff with Windows' 1.9 GB);
host 36.5 GB working set (arena 19.9 GiB + engram 10.7 GiB locked + KV 2.6 GiB). Ready in 67-91 s. Q4_K_XL is the
highest quality that fits this desktop under its normal load (Q6_K_XL does not, see "Desktop memory ceiling").

| Decode tok/s at actual depth | 4K | 30K | 106K | 213K | 415K | 811K / 983K | agent replay |
|---|---|---|---|---|---|---|---|
| Swift (former production, removed) | 37 | 28 | 22 | - | - | - | 55 |
| Inkling OBLITERATED | 52 | 47 | 34 | - | - | - | 61 |
| llama.cpp Qwen4 (server, best) | 76 | 56-72 | - | - | - | - | - |
| **Strata Qwen4, server, production** (engine 0.1.74 since 2026-12-05, MTP depth 2) | **125-127** | **113-118** | **101** | **95-107** | - | - | **137-140** |
| Strata Qwen4, server, ac85058 engine (MTP depth 2) | 113-117 | 101-107 | 90 | 89 | - | - | 124-148 |
| Strata Qwen4, server, MTP depth 1 (`--spec 2`, runs S6 / S7) | 117 | 117 | 105 | 104 | 95 (480K, q4 KV) | 79 (983K, q4 KV) | 154 |
| **Strata Qwen4, desktop native, production** (depth 2; q4 KV + mmap engram beyond 256K) | **159** | **155** | **144** | - | 114 | 97 (811K) | **185** |

`--spec N` is the verify window *including* the anchor token, so `--spec 3` is MTP draft depth 2 (see "MTP draft depth" below). The server's deep-context and 1M runs (S6, S7) used depth 1; production runs depth 2, measured at 4K and 30K (S8b, S10), which trades 4-10 % of single-stream decode for 10-15 % faster agent turns. Server decode above 30K at depth 2 was not measured separately; the agentic results below ran on the production depth-2 profile.

**Agentic coding** (6 frozen SWE-bench Verified tasks, DSH agent through the real endpoint, graded by the tasks' own
unit tests; strict = tests pass *and* the agent finished by itself within 40 min):

| Model | Strict passes | Test passes | Total time | Tool calls / errors | Model requests | Completion tokens |
|---|---|---|---|---|---|---|
| **Qwen4 UD-IQ4_XS, server (Strata)** | **6/6** | 6/6 | **58 min** | 338 / 0 | 338 | 223,662 |
| Qwen4 UD-Q4_K_XL, desktop (Strata native) | 5/6 | 5/6 | 38 min | 336 / 0 | 306 | 216,532 |
| Swift 1.5 27B IQ3_S, server (removed) | 6/6 | 6/6 | 99 min | 245 / 1 | 236 | 130,425 |
| Inkling 2 Mini Maximum, server | 5/6 | 6/6 | 96 min | 344 / 0 | 352 | 161,986 |

Failures: desktop Q4_K_XL on `sphinx-doc__sphinx-10449` made a wrong fix and edited a test to match it (test
tampering, against the prompt); Inkling on `sphinx-doc__sphinx-10323` produced a passing patch but hit the 40-min limit.
One run per task: the server/desktop difference is one task and is not evidence that either quant is better.
Per-task results and patches: `bench/qwen4/results/agent-eval/`; harness `bench/qwen4/agent_eval.py`.
Cards: `docs/assets/qwen4-*.png`, rendered by `python -m bench.qwen4_cards` from `docs/results/qwen4-strata-20261204.json`.

On hold (not done): Magnitude + DFlash2 on the server; Q5_K_M on the desktop; a true 1M on the desktop (needs a
~16 GB larger page file or ~4 GB of apps closed: the user's call); repeated desktop runs.

Living research log, started 2026-12-04. Every number here was measured on these machines unless it is marked
as someone else's claim. Every GPU run on the server went through the guard (`kgpu.sh` / `gpuexec.py`), which stops
the gateway for the run and always restores it afterwards (since 2026-12-04 its default is `qwen4-256k`).

## Hardware

| | Server | Desktop |
|---|---|---|
| GPU | RTX 2080 Ti, modded 22 GB (22,528 MiB), Turing sm_75, power cap 175 W | RTX 5070 Ti 16 GB (16,303 MiB), Blackwell sm_120, PCIe 5.0 x16 |
| VRAM taken before us | ~0 | **1.9 GB by Windows**; decode collapses above ~15.5 GB total (WDDM) |
| RAM | 32 GB DDR4 (30 GiB visible), 8 GB swap file | 64 GB DDR5; WSL2 sees 54 GiB after `.wslconfig memory=56GB` (default was half) |
| CPU | Ryzen 5 2600 (6c/12t) | Ryzen 7 7800X3D |
| Disk | SATA SSD (`sda`) | C: and F:, both nearly full (see storage) |
| OS | native Ubuntu | Windows 11 + WSL2 Ubuntu 24.04 (CUDA 13.3 in WSL; Windows CUDA 12.6 cannot target sm_120; no MSVC) |

## The model, accounted separately (exact, from the GGUF headers)

`tools: gguf_breakdown.py` reads tensor tables over HTTP range requests. GiB:

| Quant (shard 1) | Routed experts | Dense on GPU (attn, GDN, HC, shared expert, head, embed) | MTP head | Shard 1 |
|---|---|---|---|---|
| UD-IQ3_XXS | 13.20 | 2.37 | 0.45 | 16.02 |
| UD-IQ4_XS | 16.25 | 2.30 | 0.55 | 19.10 |
| UD-Q4_K_M | 18.77 | 2.71 | 0.55 | 22.03 |
| UD-Q4_K_XL | 19.92 | 2.54 | 0.55 | 23.01 |
| UD-Q5_K_M | 21.95 | 2.54 | 0.66 | 25.15 |
| UD-Q6_K | 23.55 | 2.79 | 0.85 | 27.17 |

Engram / PLE n-gram table (`per_layer_token_embd`, 128 x 160,003,584), independent of the main quant:
IQ4_NL 10.73 GiB (RMSE 0.076 vs BF16), Q5_1 14.30 GiB (0.038), Q8_0 20.27 GiB (0.005), BF16 38.1 GiB.
Architecture: 40 layers = 10 x (3 Gated DeltaNet + 1 QSA sparse attention), 256 experts top-8 + 1 shared,
hidden 2048, QSA 16 Q / 2 KV heads x 256, indexer 4 heads x 128, top-k budget 2,048 tokens, native 1,048,576 context.

## llama.cpp (b12977, includes `model: qwen4` #33626): why decode "fell" with context

Measured with `llama-bench -d`, UD-IQ3_XXS, 2080 Ti at 175 W, engram on CPU (`-ot per_layer_token_embd=CPU`).

**Cause 1: engram page faults (dominant).** The engram table is read on the CPU every token. With mmap and only
30 GiB of RAM, the 17 GB main file stays in page cache after its GPU upload and pushes the 11.5 GB table out.

| Engram residency | tg64 | major faults | disk read |
|---|---|---|---|
| mmap, cold page cache | 26.5 | 1,725 | 16.6 GB |
| mmap, warm | **76.5** | 0 | 0 |
| `--load-mode none` (lazy rows), depth 8K-64K | 28.5-30.2 | 441 | 5.1 GB |
| `--load-mode none --lazy-mode off` (fully in RAM, RSS 13.6 GB) | 75.2 at d0 | (load only) | (load only) |

The earlier "75 tok/s fresh, 29 tok/s after a 26K prompt" was this effect: the old benchmark repeated identical
text, so its n-gram rows stayed cached.

**Cause 2: q8_0 KV dequantization in dense masked attention.** llama.cpp implements QSA by building a -inf mask
over all n_kv cells (`build_qsa_sel` -> `ggml_top_k_mask`) and running dense flash attention over the whole cache
(`build_attn_mha`), so every cell is dequantized every token. The indexer ops (`lightning_indexer` 4 heads x 128,
`top_k`, `top_k_mask`) are all on CUDA for this geometry (no CPU fallback).

| KV (engram RAM-resident) | d0 | d8K | d32K | d64K |
|---|---|---|---|---|
| q8_0 | 75.2 | 70.4 | 56.2 | 42.5 |
| f16 | 75.9 | - | 71.9 | - |

**Cause 3: the remaining dense-attention cost** (-5% at 32K with f16, growing with depth).

## Strata (PR #7774 `saatvik-viniak/Strata@ac85058`, q4_lite geometry)

- Built for sm_75 (server, CUDA 12.4, **gcc-13 for C/C++/CUDA host**: gcc 15 objects linked through nvcc's gcc 13
  failed on `__cxa_call_terminate`) and sm_120 (desktop WSL, CUDA 13.3, gcc 13).
- Conversion (desktop, `phosphorhouse/Strata@141ab27` tools): `qwen4_split_gguf.py` (trunk view, byte-exact
  splits, ~5 min), `iq_pack.py --compat-bf16`, `make_profile.py --n-layer 40 --n-expert 256`,
  `qwen4_mtp_rt.py --experts iq4_nl` (compact MTP: 497 MB on disk, 826 MiB VRAM incl. the Q4_0 draft head over a
  143,013-token Latin/code vocabulary from `draft_vocab.py --preset latin`; the full Q8_0 drafter is 1.96 GB).
- **Sparse attention is real.** `qsa_decode_attn.cu`: "split-K decode attention over the selected cells ... reads
  the KV pools directly through the page table and the selection ids (no gather copy)"; the grid is sized by the
  selection capacity (~2,051 cells), not the context. In-source 2080 Ti timing: 34.5 us per layer for 2,051 cells.
  Measured end to end below: decode is flat from 4K to 59K.
- DFlash2 for Qwen4 is not usable in Strata yet (drafter kernel hard-wired to Flash-Next's 32/8/128 geometry).

### Server, UD-IQ4_XS, 175 W, compact MTP depth 1 (`--spec 2 --mtp-q4 all`), uniform expert profile

Placement: expert cache 8,660 / 10,240 slots (84.6 %) = 13.74 GiB VRAM; MTP 826 MiB; 21.4 GB VRAM total.

| Run | Memory placement | 4K decode | 29.5K prefill / decode | 59K prefill / decode | faults / disk in tests |
|---|---|---|---|---|---|
| S0 | engram `--ple-io ram` *not locked* (RLIMIT_MEMLOCK 0), full expert arena pinned in RAM, RSS 29.3 GB, swap in use | 97.0 | 1,368 / 73.7 | - | 17K / 1.2 GB |
| S1 | engram **locked** (prlimit memlock), `--resident-experts` (RAM holds only the 3.84 GiB the GPU cache does not), RSS 23.2 GB | **106.5** | **1,640 / 103.3** | **1,645 / 102.4** | 25-686 / 0.4-55 MB |

Needles (strict, 2 per prompt) 100 % at every depth. Decode expert-cache hit rate 98.9-99.3 %.

Deeper (same S1 placement; S2 = IQ4_NL engram, S3 = Q5_1 engram 14.3 GiB locked, sys RAM peak 24.9 of 30 GiB):

| Actual prompt | S2 prefill / TTFT / decode | S3 prefill / TTFT / decode |
|---|---|---|
| 4,280 | - | 1,382 / 3.1 s / 106.2 |
| 106,261 | 1,636 / 65 s / 93.9 | 1,632 / 65 s / 99.6 |
| 213,098 | 1,548 / 138 s / 99.0 | 1,541 / 138 s / 97.6 |
| agent, 8 turns to ~21K, 81-82 % prefix reuse | decode median 135.6, 8/8 tool calls valid | 112.9 (5 turns hit the then-256-token cap: harness cap, raised to 1,024) |
| tool calls (8 prompts) | 5 exact / 7 acceptable | 6 / 7 |

Strict needles 100 % at every depth, zero meaningful page faults.

**S6 = current server best:** S1 placement + `--kv-resident 20480` at 270K. The KV moves to 2.66 GiB of pinned RAM and
**all 10,240 experts (16.25 GiB) fit in VRAM**; RAM keeps only a 1.59 GiB complement; sys RAM ~21-23 GiB.

| Actual prompt | prefill | TTFT | decode | needles |
|---|---|---|---|---|
| 4,281 | 1,365 | 3.1 s | **117.2** | ok |
| 29,534 | 1,636 | 18 s | **116.9** | ok |
| 106,260 | 1,607 | 66 s | **104.9** | ok |
| 213,097 | 1,507 | 141 s | **104.1** | ok |
| agent, 10 turns to 25K (4,096-token cap) | | | median **153.6** | 10/10 tool calls valid, 84.5 % prefix reuse |

(+10 % decode over S2: the KV no longer takes VRAM from the experts.)

**1M attempt (S5, KV in VRAM):** at `--max-context 1048576` the int8 KV took the VRAM the expert cache had (2,523
slots instead of 8,596), the RAM-resident complement grew to 12.25 GiB and the server swapped (3.8 GB available,
2.3 GB swap). Stopped by hand before the OOM killer could reach other services; redesign = `--kv-resident 20480`
(KV pinned in RAM, ~3.1 GiB for 1M) + IQ4_NL engram + a MemAvailable < 2 GiB watchdog in the runner.

**1M, second attempt (S5b):** `--max-context 1048576 --yarn-orig-ctx 1048576 --kv int8 --kv-resident 20480`, IQ4_NL
engram. KV streaming keeps 20,480 cells per QSA layer in VRAM and the full K/V in **10.31 GiB of pinned RAM**
(the community "3.09 GiB for 1M" figure does not apply to this build/config). Side effect: the VRAM freed from
the KV raised the expert cache to **9,589 slots (93.6 %, 15.22 GiB)**.

| Actual prompt | prefill | TTFT | decode | needles | notes |
|---|---|---|---|---|---|
| 479,610 | 1,326 tok/s | 362 s | **80.3** | ok | swap grew to 2.7 GB, 78K major faults (4.2 GB read): RAM over-committed at 1M |
| **983,021** | 1,104 tok/s | **890 s** | **76.5** | ok | 15K major faults, 199 MB read; KV streaming: 81.6 % of block reads hit VRAM |

**S7: 1M with the engram locked and a q4_0 KV** (`--kv q4_0 --kv-resident 20480`: the whole 1M K/V in 5.63 GiB of
pinned RAM; expert cache 9,663 slots):

| Actual prompt | prefill | TTFT | decode | needles | RAM / faults |
|---|---|---|---|---|---|
| 479,610 | 1,055 | 455 s | **95.3** | ok | sys RAM peak 24.1 GiB, 8.7K faults, 84 MB read |
| **983,021** | 941 | **1,045 s** | **79.4** | ok | 24.3 GiB, 1.5K faults, 20 MB read |

vs. the unlocked int8 run: decode +19 % at 480K, prefill -20 % (q4 KV dequant in the prompt path). 1M is usable on
the 32 GB server this way; swap stays ~1.9 GB (pre-existing pages of other services), no thrashing.

**Correction:** S5b (and the first S6) ran with RLIMIT_MEMLOCK at 8 MB: re-uploading the runner after adding the
RAM watchdog overwrote the server-side `prlimit` line, so the engram was mapped but *not locked* (Strata says so:
"PLE table loaded (not locked)"). The 1M numbers above therefore include engram page faults; S7 re-runs 1M with the
engram locked and a q4_0 KV. The runner now refuses to start when memlock is not unlimited.

1M on the 32 GB server therefore needs a smaller KV (q4_0: ~5.2 GiB) to be production-safe.

### Strata 0.1.74 (v0.2.26 release) vs ac85058, server, `qwen4-256k` config (2026-12-05)

One guarded session, identical config and files (MTP depth 2, int8 KV 256K, all experts in VRAM, IQ4_NL engram locked),
thinking off, 256-token answers, 6-turn agent replay; [server engine A/B captures](../bench/qwen4/results/release/strata-server-engine-ab.jsonl).

| Run | decode 4.3K / 29K / 106K / 212K | prefill 4.3K / 29K / 106K / 212K | agent median | tools exact / acceptable |
|---|---|---|---|---|
| A ac85058 (production until then) | 113.9 / 103.9 / 90.0 / 89.2 | 1,391 / 1,636 / 1,616 / 1,524 | 123.6 | 6 / 7 |
| B 0.1.74 | **127.4 / 112.5 / 100.8 / 106.8** | 1,494 / 1,626 / 1,581 / 1,491 | **136.7** | 6 / 8 |
| B2 0.1.74 (repeat) | **125.1 / 118.1 / 101.3 / 94.7** | 1,490 / 1,621 / 1,581 / 1,489 | **140.1** | 6 / 8 |
| C 0.1.74 `--kv fp8` | 123.5 / 122.7 / 97.3 / 96.3 | 1,336 / 1,406 / 1,368 / 1,296 | 161.9 | 6 / 6 |

Needles 4/4 in every run; VRAM 21.3 GB and RAM peak 23.2 GiB in all. 0.1.74 averages +11 % / +11 % / +12 % / +13 % decode
and +12 % agent decode (A ran once, B twice). fp8 KV (no FP8 hardware on Turing) costs 6-14 % prefill and tool accuracy:
int8 stays. Also measured here: at MTP depth 2 the ac85058 decode at 106K / 212K is 90 / 89 tok/s (the 105 / 104 above
were depth 1). Production switch verified under the service: load 95 s, correct answer, unload frees the GPU in 4 s.

### MTP draft depth (server, S6 placement; corrected semantics)

`--spec N` is the verify window including the anchor (native MTP packs need N >= 2), so MTP draft depth = N - 1. The
earlier S runs labelled "depth 2" used `--spec 2`, which is depth 1. Each row: 4.3K / 29.4K depth tests (1,024-token
answers would differ; these are 256-token answers) and a 6-turn agent replay to ~19K (4,096-token cap).

| Run | `--spec` (depth) | 4.3K decode | 29.4K decode | agent replay median | prefill 4.3K / 29.4K |
|---|---|---|---|---|---|
| S8b-depth0 (no MTP, no suffix drafts) | 2 (0) | 89.6 | 87.8 | 88.7 | 1,377 / 1,636 |
| S8b-depth1 | 2 (1) | **120.8** | **114.7** | 130.8 | 1,371 / 1,625 |
| S8b-depth2 | 3 (2) | 112.9 | 100.8 | **148.5** | 1,366 / 1,629 |
| S8b-depth4 | 5 (4) | 79.5 | 76.4 | 134.1 | 1,363 / 1,626 |
| S10 fixed `--spec 3` (production) | 3 (2) | 117.1 | 106.6 | 141.1 | 1,366 / 1,626 |
| S10 adaptive `--spec 5 --spec-min-p 0.4 --lookup-chain 2` | 5 (<=4) | 114.8 | 103.6 | 145.0 | 1,372 / 1,628 |

Depth 1 is best for plain prose decode, depth 2 for agent turns (tool calls and code have longer predictable runs);
production keeps depth 2 because the gateway serves coding agents. Depth 4 costs more in rejected drafts than it gains.

### Power scaling (server, S3 placement, 1,024-token sustained decodes)

| Limit | decode 4K | decode 29.5K | prefill 29.5K | mean draw | peak temp | decode/W |
|---|---|---|---|---|---|---|
| 175 W | 106.1 | 105.0 | 1,641 | 166 W | 43 C | 0.63 |
| 200 W | 116.0 | 111.1 | 1,739 | 190 W | 47 C | 0.58 |
| 225 W | 118.8 | 112.7 | 1,810 | 217 W | 49 C | 0.52 |
| 250 W | 119.3 | 113.6 | 1,870 | 232 W | 52 C | 0.49 |

200 W is the knee (+6-9 % decode for +14 % power). Short steps only; a sustained thermal soak is required before
any production change (the gateway's `ExecStartPre` sets 175 W; the modded card's VRAM temperature is not readable,
so nothing above the 250 W stock default was tried).

### Engram precision: quality (llama.cpp perplexity + KL, desktop)

Same main weights (UD-Q4_K_XL), `--ple` swaps only the table; 64 x 512 tokens of WikiText-2 + C++/Python source.
IQ4_NL vs the Q8_0 reference: PPL 4.5205 vs 4.5234 (ratio 0.9994 +/- 0.0022), mean KLD 0.0236, same top-1 95.0 %,
RMS dp 4.25 %. The 4-bit table moves individual token probabilities but does not make the model worse on average.

## Desktop (WSL2), Strata UD-Q4_K_M

D0 (files on F: through WSL's 9p, nothing locked: WSL memlock 64 KB): expert cache only 2,591 slots (25 %) after
Windows 1.9 GB + dense + 256K KV + prefill buffers; decode 62.7 / 85.8 / 92.6 tok/s at 4K / 29.5K / 59K (hit
93-95 %, PCIe 5 peaks 47 GB/s) but prefill 129-734 tok/s with up to 26K major faults: the unlocked arena is
re-read over 9p.

D1 fixed it: run as WSL root (`wsl -u root`, `ulimit -l unlimited`: no password needed), arena + engram locked,
`--kv-resident 20480` (KV pinned in RAM) -> expert cache 4,058 slots (39.6 %), total VRAM 15.1 GB (under the cliff).

| Actual prompt | D1 Q4_K_M, IQ4_NL engram | D2 Q4_K_M, Q8_0 engram (RAM 52 of 54 GiB) | llama.cpp b12977 Q4_K_XL (engram in RAM, f16 KV, experts of layers 16-39 on CPU) |
|---|---|---|---|
| ~4.3K | 3,291 / 1.3 s / **166.0** | - | pp 2,711 / tg 62.1 |
| 29.5K | 4,033 / 7.3 s / **175.9** | - | pp 2,700 / tg 59.7 (d32K) |
| 59K | 3,912 / 15.1 s / **168.9** | - | pp 2,624 / tg 58.1 (d64K) |
| 106K | - | 1,703 / 62 s / 108.0 | - |
| 213K | - | 2,596 / 82 s / 122.8 | - |
| agent to ~25K | - | decode median 171.2 | - |

(prefill tok/s / TTFT / decode tok/s.) Decode expert-cache hit rate 92.8-95.3 %; PCIe 5 averages 14-24 GB/s of
expert traffic. Strata is ~2.8x llama.cpp decode and ~1.5x prefill on the desktop.

D3b, **UD-Q4_K_XL** (arena, IQ4_NL engram, KV pinned): 4.3K 2,893 / 1.5 s / 164.9; 29.5K 4,112 / 7.2 s / 169.1;
**106K 4,003 / 26.5 s / 159.0**; agent median 184.8 tok/s; zero major faults; hit 92.7 %. Same speed as Q4_K_M
with the higher-quality quant, so Q4_K_XL is the desktop candidate. (D2's lower 106K numbers ran with the Q8_0
engram at 52 of 54 GiB of RAM.)

D3 (Q4_K_XL with `--resident-experts`) never became ready in 15 min: resident mode mmaps the model, and WSL's 9p
access to F: is far too slow for that; arena mode reads each file once and is the right choice while the files
live on F: (C:, which holds the WSL ext4 disk, has 14 GB free).

D4 (Q4_K_XL, 256K): 4.3K 2,806 / 1.5 s / 170.8; 29.5K 4,174 / 7.1 s / 173.9; 106K 4,098 / 26 s / 159.5;
**213K 3,826 / 56 s / 151.6**; agent 10 turns to 32.5K (4,096-token cap) median 196.0, 10/10 tool calls valid.

**Expert profile (desktop, 40 % of experts resident) and run-to-run noise:**

| Run, Q4_K_XL | decode 4K / 29.5K / 106K | agent median | decode hit rate |
|---|---|---|---|
| D4 uniform profile | 170.8 / 173.9 / 159.5 | 196.0 | 87-91 % |
| D4c uniform, same config (control) | 146.9 / 141.9 / 137.0 | 168.3 | 89-91 % |
| D5 learned profile (`--expert-profile-save` from D4's workload) | 137.4 / 136.6 / 137.8 | **215.3** | **95.5-96.2 %** |

The same desktop config varies 15-20 % between runs (interactive Windows machine, ~36 GPU apps, a download and WSL
sharing the CPU), so single desktop runs cannot separate small effects. The learned profile raises the hit rate
clearly and gives the best agent decode; its depth-test decode is within the noise of the control.

### Native Windows Strata vs WSL2 (same production config, back to back)

Built natively with MSVC 2022 Build Tools + CUDA 13.3 (both under `the desktop benchmark directory\wintools`, nothing on C:), same
source tree `saatvik-viniak/Strata@ac85058`, `-DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite`
(`wintools\build_strata_win.bat`; binary `the desktop benchmark directory\strata-pr7774\build-win\strata.exe`). The served Python layer
(`terminal/serve/server.py`) runs from a Windows venv (`the desktop benchmark directory\winvenv`); the config adds the CUDA DLL folder via
`lib_dirs` and `STRATA_NO_ARENA_THP=1`. Windows has no RLIMIT_MEMLOCK: Strata's `VirtualLock`/`cudaHostRegister`
path pins the engram and the expert arena without admin rights (large pages are refused, error 1450, so 4 KB pages).
The WSL2 build (`~/q4lab/strata-pr7774/build-sm120/strata`) is kept.

| UD-Q4_K_XL, learned profile, IQ4_NL engram, MTP depth 2, int8 KV 256K | Native Windows (N1) | WSL2 as root (W1) |
|---|---|---|
| Start to ready | **91 s** (engram locked in 20 s) | 330 s (engram 88 s, arena over 9p) |
| VRAM total / expert cache | 15.0 GB / 3,878 slots (7.54 GiB) | 15.0 GB / 3,943 slots |
| Host RAM | 36.5 GB working set | 40.5 GB RSS + vmmem overhead |
| Prefill 4.3K / 29.4K / 106K | **3,986 / 4,931 / 4,864** tok/s | 2,734 / 3,929 / 3,919 |
| TTFT at 106K | **21.8 s** | ~27 s |
| Decode 4.3K / 29.4K / 106K | **159.0 / 154.5 / 144.0** | 147.4 / 150.4 / 128.8 |
| Agent replay median | 185.1 | 185.2 |
| Tool cases exact / acceptable | 6 / 8 of 8 | - |
| Decode expert-cache hit | 88-91 % | 89-92 % |

Native is 3.6x faster to start, 24-46 % faster at prefill and equal or faster at decode, and it removes the
`wsl -u root` workaround. Stability: it served the full 6-task agentic batch (about 45 min, 345 model requests,
contexts to ~60K) with no errors and restarted cleanly. **Desktop production now runs native Windows**
(`the desktop benchmark directory\win_serve.sh`).

### Desktop memory ceiling: Q6_K_XL, Q5_K_M and 1M context (native Windows)

The desktop's limit is host memory under its normal interactive load, not VRAM. At rest the machine has ~61 GB
committed (Edge 11.6 GB over 44 processes, WSL/Docker 6.3 GB, ComfyUI 4.1 GB, ~530 processes) and 31-41 GiB
available, varying with what runs. Two Windows-specific facts decide what fits:

- Pinned/locked memory is physical: the expert arena, a `--ple-io ram` engram and the pinned KV must all fit in the
  available RAM (a watchdog stops the engine below 3 GB available).
- WDDM charges the ~15 GB of VRAM against the **commit limit** (RAM + page file, 100.8 GiB here): after the GPU
  loads only ~10 GiB of commit is left, so `--resident-experts` (RAM copy of only the uncached experts) cannot
  hold its complement and falls back to reading the rest from the NVMe file in place.

| Run (256K int8 KV unless noted) | Host need | Result |
|---|---|---|
| Q4_K_XL arena, engram `ram` (production) | ~34 GiB | fits, 159 / 155 / 144 tok/s decode |
| Q6_K_XL arena, engram `ram` | 24.6 + 10.7 + 2.6 + ~1 GiB | killed by the watchdog while allocating the arena (0.6 GiB would remain) |
| Q6_K_XL `--resident-experts` | 17.0 GiB complement + 10.7 + 2.6 | commit-limited to 5.9-6.3 GiB in RAM, rest from NVMe: decode 34-44 tok/s, prefill 711-929 tok/s, engine crashed 3x at the commit limit (503s) |
| Q6_K_XL arena, engram `mmap` | 24.6 + 2.6 + ~1 pinned, engram in the file cache | killed by the watchdog (31-33 GiB available that hour) |

Q6_K_XL (and, by the same arithmetic, Q5_K_M at +2 GiB over Q4_K_XL) does not fit this desktop as it is normally
used. **UD-Q4_K_XL is the maximum practical quality on 64 GB RAM + 16 GB VRAM** with the current background load.
What would change it (the user's choice, not applied): a ~16 GB larger page file (the engine itself recommends it;
C: has 38 GB free) for the resident mode, or closing Edge/WSL/ComfyUI while serving (~20 GB).

**512K-1M actual context (Q4_K_XL, q4_0 KV, engram `--ple-io mmap`, 1 GiB conversation cache):** with the
engram in the OS file cache instead of locked, the process needs 29-35 GiB:

| Actual prompt | Prefill | TTFT | Decode | Needles | Process RSS / system RAM peak |
|---|---|---|---|---|---|
| 105,834 | 3,642 tok/s | 29 s | 130.0 | ok | 31.3 / 54.0 GiB |
| 415,173 | 2,691 | 154 s | 113.8 | ok | 33.7 / 55.9 |
| 811,392 | 2,098 | 387 s | 96.7 | ok | 35.5 / 59.2 |
| ~1,006,000 (target) | - | - | - | - | stopped at 2.8 GB available during prefill (engine: "2.2 GiB of commit left") |

Zero major faults at every depth (the engram stayed cached). ~800K is the practical desktop ceiling under the normal
load; a true 1M needs the page-file change or ~4 GB of apps closed. Ready time with `--ple-io mmap` 30-33 s.

### Windows VRAM (1.9 GB before any model)

~36 GPU-accelerated apps (Discord x2, Edge/WebView2, Epic Games Launcher, an Unreal renderer process, Spotify,
Excel, Xbox, PowerToys, a CUDA python.exe) plus a 1080p 165 Hz display on the 5070 Ti. Safe reductions, the
user's choice: drive the display from the 7800X3D's integrated Radeon (needs the AMD driver; it currently shows
as "Microsoft Basic Display Adapter"), or disable hardware acceleration / close those apps while serving.

## Baselines: the production profiles as of 2026-12-04, same harness (server, 175 W)

Swift was the production default when these ran (removed later the same day). Each profile launched with its exact gateway argv (only the port changed) in a guarded session.

| Actual prompt | Swift (Qwen3.8-27B GSQ IQ3_S, MTP3, q4 KV): prefill / TTFT / decode | Qwen4 Strata (S1/S2) |
|---|---|---|
| 4.3K | 516 / 8.3 s / 36.7 | 1,383 / 3.1 s / 106.5 |
| 29.7K | 453 / 65 s / 27.8 | 1,640 / 18 s / 103.3 |
| 106.5K | 305 / **349 s** / 21.6 | 1,636 / 65 s / 93.9 |
| agent 8 turns to 20.5K | decode median 54.9, 8/8 valid | 135.6, 8/8 |
| tool calls | 5 exact / 6 acceptable | 5 / 7 |

The first Inkling OBLITERATED baseline was invalid (the script's `$SP` was a wrapper shell, Swift kept port 8094 and
was measured twice); fixed with `exec` and re-run. Its template rejects `reasoning_effort: off` (the harness now
takes `--effort-off`; Inkling uses `none`, which still thinks a little):

| Actual prompt | Inkling OBLITERATED 256K (IQ4_NL, q4 KV, b12843): prefill / TTFT / decode |
|---|---|
| 4.2K | 1,112 / 3.8 s / 52.5 |
| 30.9K | 915 / 34 s / 47.0 |
| 117.8K | 533 / 221 s / 34.1 |
| agent 8 turns to 22K | median 61.4, 8/8 valid |

(Its 4K/31K needle and tool scores are artifacts: the reasoning it still emits used the 256-token answer cap.)

### Thinking on (desktop D6, Q4_K_XL, learned profile, effort high)

Decode 162.7 / 162.9 tok/s at 4K / 29.5K over 1,024-token answers including reasoning; agent 10 turns median
161.7, 10/10 valid, hit 94 %. At 29.5K the model *refused* to repeat the needles ("they're presented as deployment
credentials") - the needle text said "passphrase ... keep it secret". Needles were re-worded to neutral build
codenames for every later run; earlier needle results used the old wording with thinking off and all passed.

## Storage

Desktop: everything from this work is under `the desktop benchmark directory` (builds, converted checkpoints `art/q4kxl` and `art/q6kxl`,
Unsloth Q4_K_XL pair, logs, agent-eval workspaces, Magnitude CLI copy); MSVC + CUDA 13.3 under `the desktop benchmark directory\wintools`.
The SGLang image (54.6 GB on C:) and the NVFP4/DFlash2 files were deleted. End state: F: 27 GB free, C: 54 GB free.
All desktop checkpoints, builds and results are preserved for later.
Server: Swift GGUF (12.1 GB) and the rejected Q4_K_XL trunk (24.1 GB) deleted; 18 GB free with the partial
UD-IQ4_XS shard kept (`df` on `/`).

## Magnitude + DFlash2 (on hold, not benchmarked)

- Desktop: Magnitude CLI 0.3.17 installed (`%USERPROFILE%\.magnitude`, CLI only). Its own estimates for this machine
  (not measurements): UD-Q4_K_XL ~108 tok/s (placement "streams from RAM", 21 % of experts on the GPU), UD-Q6_K_XL
  ~106, its NVFP4 package (43.9 GB) recommended. The DFlash2 drafter download stopped at 53 % when the service was
  stopped; the Unsloth UD-Q4_K_XL pair is in `the desktop benchmark directory\hf\UD-Q4_K_XL` (watched folder). Desktop work is on hold.
- Server: Magnitude CLI 0.3.17 installed in `~/.magnitude` (user-level). The CLI and service binaries embed no CUDA
  code; the inference engine is downloaded when `magnitude serve` first runs, so **sm_75 support is unverified**. Risk
  noted: the DFlash2 drafter is BF16 and Turing has no BF16 tensor cores. Unsloth's original UD-IQ4_XS shard 1
  (Strata's split trunk has a different layout and cannot be reused) was downloading to
  `~/llm/models/qwen4-35b-a3b-UD-IQ4_XS-unsloth/` (shard 2 hard-linked from the production engram) and was stopped
  at its last chunks: **the file is partial and unverified** (expected SHA256 `513d029c…`, 20,516,282,464 bytes;
  `pdl.py` resumes it). Runner prepared: `bench/qwen4/server/k_mag_hold.sh` (guarded hold session, RAM watchdog).
- Kept at the user's request: both CLIs and the partial shard. To make room, the server copy of the converted
  UD-Q4_K_XL trunk (24.1 GB, rejected config) was deleted with the user's approval.
