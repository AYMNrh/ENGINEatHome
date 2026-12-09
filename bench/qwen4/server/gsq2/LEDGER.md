# GSQ-RCO on the server RTX 2080 Ti, second investigation (2026-12-09)

Question: does GSQ-RCO, which won the desktop's controlled coding comparison, become the most productive configuration on the
2080 Ti 22 GB when its VRAM headroom is used? Server: RTX 2080 Ti 22 GB, 175 W cap (held throughout), Ryzen 5 2600, 32 GB DDR4.
Every run: Strata 0.1.77 engine + serving layer, official 2026-12-07 MTP pack (mtp-rt-iq4nl-1207), IQ4_NL Engram locked in RAM,
262,144 tokens, STRATA_BF16_TC=1, under the gateway guard (gpuexec); the production gateway was paused only inside it and restored.
Status site: `status_server.py` + `status.html` (desktop, port 8766). Driver: `campaign.py`; server runner `gsq2_run.sh` / `phase.sh`.

## Preparation and storage

| Item | Result |
|---|---|
| IQ3_XXS | No download: the desktop's verified 2026-12-08 conversion (trunk 15.05 GB + pack 1.87 GB) copied over the LAN in 161 s, sha256 OK |
| IQ3_S | ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF @5ad37d06, shard 1 16,613,949,728 B, sha256 4177fa74…73c6 OK. Converted on the desktop (Strata 0.1.77 tools, same recipe): 911/911 types = published allocation, 741 trunk tensors byte-identical, 40/40 expert layers, no RCO tensor converted. Its dense pack is byte-identical to IQ3_XXS's (the variants differ only in the routed experts) |
| Storage | Server had 24 GB free: one GSQ at a time (IQ3_XXS 17 GB, then IQ3_S 18 GB + the 2 GB KLD reference). Desktop C: dipped to 69 GB during conversion. End state: server 24 GB free (no GSQ kept), desktop C: 97 GB (IQ3_S and the cut KLD reference removed; desktop IQ3_XXS kept: it is desktop production) |
| KLD reference | 16 of the 64 Q8_K_XL + Q8_0 Engram chunks (0,4,…,60), recut with `cut_kld_base.py` (same subset as the 2026-12-08 server numbers) |

## Memory probes (load only)

| Model / KV | VRAM | GPU expert slots | Engine RAM |
|---|---|---|---|
| IQ4_XS, 20,480 GPU KV cells (production) | 21.3 GB | 10,240 | 21.6 GB |
| IQ4_XS, whole 256K int8 KV in VRAM | 21.3 GB | **8,654** (3.85 GiB pinned complement) | 23.4 GB |
| IQ3_XXS, 20,480 cells | 15.9 GB | 10,240 | 21.9 GB |
| IQ3_XXS, whole KV int8 / fp16 | 18.6 / 21.3 GB | 10,240 / 10,240 | 18.9 / 18.9 GB |
| IQ3_S, 20,480 cells | 16.9 GB | 10,240 | 22.0 GB |
| IQ3_S, whole KV int8 / fp16 | 19.6 / 21.3 GB | 10,240 / **9,407** | 18.9 / 20.8 GB |

## Identical settings vs optimized (decode tok/s at 4.3K / 29K / 106K / 213K actual tokens)

Identical: depth 2 (`--spec 3`), prompt lookup off, int8 KV, 20,480 GPU KV cells, prefill 4096, reserve 512.
Optimized: depth 3 + default prompt lookup (IQ4_XS = production); GSQ also whole int8 KV in VRAM.

| Model | Identical | Prefill 29K / TTFT 106K | Optimized | Gate: fences / parallel / stream / tool cases | Runtime KLD (16 ch) |
|---|---|---|---|---|---|
| Stock IQ4_XS | **142 / 126 / 113 / 109** | 1,988 / 55 s | 123 / 128 / 102 / 98 | 36/36, 6/6, 6/6, 31/32 | 0.0566 |
| Selective BF16 | 130 / 116 / 106 / 95 | 1,987 / 55 s | 119 / 128 / 92 / 87 | 36/36, 6/6, 4/6, 30/32 | **0.0531** |
| GSQ IQ3_XXS | 130 / 121 / 100 / 102 | 1,915 / 56 s | 124 / 119 / 91 / 98 | 36/36, 5/6, 6/6, 29/32 | 0.1186 |
| GSQ IQ3_S | 125 / 115 / 104 / 101 | 1,924 / 56 s | 115 / 119 / 93 / 83 | 36/36 (35 tests), 6/6, 6/6, **32/32** | 0.0929 (88.1 % top-1, PPL ratio 1.003) |

KV experiment (IQ3_XXS, identical otherwise): whole KV int8 128 / 119 / 96 / 103, fp16 124 / 116 / 103 / 100 (prefill −10 %);
PCIe rx at 213K 681 (int8) and 543 (fp16) vs 1,132 MB/s streamed, but no decode gain: Strata's sparse attention reads only
selected cells, so KV streaming is not the bottleneck. Larger prefill chunks (`--prefill auto:16384`, whole KV): prefill
1,928 / 2,511 / 2,419 tok/s (+20-31 %, TTFT 106K 44 s vs 55 s) but 4.5 GiB of experts move to pinned RAM (engine RAM 24.2 GB)
and decode drops (117 / 107 / 96). Depth 3 + lookup never beat depth 2 without lookup on these prompts.
Per-request telemetry (VRAM, RSS, power, PCIe, SSD) is in `results/q4bench.jsonl`; load/memory/energy per run in `results/summary.json`.
Swap and SSD: no swap during the timed phases (≤ 130 MiB swap-in, once, at the first load); SSD reads are model loads only.

**Protocol deviation:** the IQ3_S runtime-KLD step ran the KLD engine while the benchmark server it had started was still loaded
(a runner flaw), so the server swapped ~30 GB out / 7 GB in over 66 min (MemAvailable ≥ 3.5 GB, memory guard not tripped). The
KLD values are unaffected (placement does not change the arithmetic); swap was back to 0.6 GB used with no paging afterwards,
gateway and Home Assistant healthy. Fix for future runs: compute runtime KLD without a resident server (as the 2026-12-08 runner did).

## SWE-bench (six frozen tasks, identical settings, DSH harness via SSH tunnel)

| | Stock IQ4_XS | GSQ IQ3_XXS |
|---|---|---|
| Strict | 5/6 | **6/6** |
| Total / mean / median | **35.7 min** / 358 s / 239 s | 52.5 min / 525 s / 434 s |
| Strict passes per hour | **8.4** | 6.9 |
| Five tasks both passed | **35.4 min** | 37.5 min |
| Generated (reasoning) tokens | 196,794 (163,086) | 238,718 (199,961) |
| Agent decode tok/s | **131.5** | 119.1 |
| Tool calls / invalid / refusals | 266 / 2 / 0 | 268 / 0 / 0 |
| Prompt cache | 98.5 % | 97.9 % |
| GPU energy per strict pass | **17.3 Wh** (86.4 Wh) | 19.6 Wh (117.4 Wh) |
| Peak VRAM / engine RAM | 21.3 GB / 23.0 GiB | 16.0 GB / 23.4 GiB |
| Test edits | requests-5414: 1 existing line (trailing comma to append cases), additive | same |

IQ4_XS's failure: sphinx-10323 ended after 19 s; the model wrote a hallucinated `<function=read_file>` call as text (no such tool), which
DSH took as the final answer (tool-use failure, not serving). Per task (s, IQ4_XS vs IQ3_XXS): 189/263, 160/395, 289/338, 616/474, 19 (fail)/899, 871/780.
IQ3_S and selective BF16: not run (IQ3_S judged too slow by the user after its identical-settings results; selective BF16 slowest at long context, no memory advantage).
Historical server IQ4_XS (2026-12-04, ac85058, production settings): 6/6 in 58.1 min — context only.

## Rankings (one run per configuration; six tasks)

- **Actual coding productivity:** 1. IQ4_XS (8.4 strict/h, 35.7 min, 17.3 Wh/pass) 2. GSQ IQ3_XXS (6.9 strict/h; 6/6). IQ3_S, selective BF16 not measured.
- **Short context (4.3K / 29K, identical):** 1. IQ4_XS 142 / 126 2. IQ3_XXS 130 / 121 3. selective BF16 130 / 116 4. IQ3_S 125 / 115.
- **Long context (106K / 213K):** 1. IQ4_XS 113 / 109 2. IQ3_S 104 / 101 3. IQ3_XXS 100 / 102 4. selective BF16 106 / 95.
- **Numerical fidelity (runtime KLD):** 1. selective BF16 0.0531 2. IQ4_XS 0.0566 3. IQ3_S 0.0929 4. IQ3_XXS 0.1186.
- **VRAM / RAM efficiency:** 1. IQ3_XXS (15.9 GB; whole-KV 18.6 GB with 3 GB less RAM) 2. IQ3_S (16.9 / 19.6 GB) 3. IQ4_XS (21.3 GB) 4. selective BF16 (21.4 GB, 9,857 slots).
- **Energy (J/token at 29K; Wh per strict pass):** 1. IQ4_XS 1.25; 17.3 2. IQ3_XXS 1.37; 19.6 3. selective BF16 1.40 4. IQ3_S 1.45.

## Recommendations (nothing promoted)

- Best server daily driver: **stock IQ4_XS, unchanged** (fastest at every depth, best energy, production config untouched).
- Best server coding model: **IQ4_XS** (more strict passes per hour and less energy per pass); IQ3_XXS's extra pass is one task in one run.
- Best long-context configuration: IQ4_XS with MTP depth 2 and prompt lookup off measured 113 / 109 tok/s at 106K / 213K vs 102 / 98 for the
  production depth 3 + lookup; worth an A/B on the long-context profile before any change (not promoted).
- IQ3_S: **no permanent profile** (fits fully in VRAM, middle KLD, perfect tool gate, but slower; removed from the server).
- GSQ's VRAM headroom: real (whole 256K KV + every expert in ≤ 19.6 GB) but **no practical speed advantage** on Turing; only ~3 GB less host RAM,
  or faster prefill at the cost of decode.

## Closing work (2026-12-09, after the campaign)

### Runtime-KLD runner fix (`gsq2_run.sh`)

Cause of the swap incident: `phase.sh kldm` started the benchmark server and then ran `runtime_kld.py`, whose own `strata generate`
engine loaded a second copy of the model next to the idle server. Fix:

- **One model resident at a time.** A KLD-only call no longer starts the server; otherwise the server and its engine are stopped
  (TERM, then KILL after a grace period) and KLD starts only when release is **verified**: no `strata` process, GPU memory
  <= 1,024 MiB and MemAvailable >= the stopped engine's measured peak RSS + 2 GiB (24 GiB when no server ran). Not released within
  120 s -> `KLD_REFUSED`, exit 5, nothing loaded.
- **Pre-load budget:** the server starts only with no other engine, an idle GPU and MemAvailable >= 24 GiB (`PRELOAD_REFUSED`, exit 4).
- **Guards** on the server and on the KLD process group (own session via `setsid`): MemAvailable < 2 GiB, > 128 MiB swapped out
  in 60 s, or > 1 GiB swapped out since the start stops the workload (`MEMGUARD` / `SWAPGUARD`; `KLD_ABORTED`, exit 6). The
  incident averaged ~440 MiB per 60 s, so it would have been stopped within a minute even without the release check.
- **Fail-safe cleanup:** an EXIT/INT/TERM trap always kills the KLD process group, the server, the engine and the watchers
  (gpuexec's SIGTERM does not reach a `setsid` group by itself).

Validation (`phase.sh kldtest`, under gpuexec): (1) an impossible budget -> `KLD_REFUSED` in 10 s, no engine started; (2) IQ4_XS
served one 4K request, was unloaded, release verified (28.9 GB available, 0 engines, 1 MiB VRAM), then runtime KLD on chunk 0 =
**0.03515** (identical to the 2026-12-08 value), 0 MiB swapped out, min MemAvailable 10.8 GB (incident: 3.5 GB). Logs: `results/logs/T-kld-*.out`.

### Drafting A/B on stock IQ4_XS (`phase.sh draftab`, `draftab_report.py`, `results/draftab.json`)

The unchanged production qwen4-256k config (Strata 0.1.77, 2026-12-07 MTP, IQ4_NL Engram in RAM, INT8 KV, 20,480 GPU KV cells,
262,144 tokens, no `STRATA_BF16_TC`, 175 W); only `--spec` (3 = depth 2, 4 = depth 3) and `--suffix-draft` (0 = prompt lookup off,
3 = the engine default) vary. Two passes in opposite order (p2: d2off d2on d3off d3on; p1: reversed); per pass 2 x 4.3K, 2 x 29K,
106K, 213K fresh prompts (256 generated tokens), the 8-case tool test and the 6-turn agent replay (OpenCode-like, ~3K-token tool
results, 15.3K final prompt, 77 % prefix-cache reuse). Medians of both passes:

| Config | Decode 4.3K / 29K / 106K / 213K | Acceptance 4.3K / 29K / 106K / 213K | Tokens / step at 29K | Agent replay decode p1 / p2 | Agent acceptance | J/token at 106K |
|---|---|---|---|---|---|---|
| Depth 3, lookup on (**production**) | 137.2 / 128.4 / 101.8 / 101.2 | 0.59 / 0.61 / 0.44 / 0.45 | 2.81 | **171.8 / 172.2** | 0.82 | 1.67 |
| Depth 3, lookup off | 136.5 / 130.6 / 97.7 / 91.8 | 0.58 / 0.61 / 0.40 / 0.38 | 2.81 | 171.6 / 171.7 | 0.84 | 1.74 |
| Depth 2, lookup on | 139.9 / 129.4 / 110.6 / 109.5 | 0.70 / 0.66 / 0.53 / 0.54 | 2.32 | 160.0 / 160.0 | 0.85 | 1.54 |
| Depth 2, lookup off | **147.9 / 133.2 / 112.3 / 108.7** | 0.74 / 0.70 / 0.55 / 0.54 | 2.38 | 160.5 / 160.8 | 0.88 | **1.52** |

All runs: 12/12 valid agent tool calls, tool test 6/8 exact and 8/8 acceptable per pass, needles found at every depth, prefill
1,495-1,625 tok/s, VRAM 21.2-21.3 GB, engine RSS <= 23.1 GiB, min MemAvailable >= 6.8 GB, 0 swap, ~15 Wh per run, 175 W limit
(momentary power samples up to 196 W).

- **Drafting depth** (3 vs 2) is the larger effect: +7 % on the agent replay (172 vs 160 tok/s, identical in both passes, ~76-token
  replies where the third draft token is usually accepted), roughly neutral at 4.3K-29K, and -8 to -16 % at 106K / 213K where
  acceptance falls (0.38-0.45 vs 0.54).
- **Prompt lookup** is small and depth-dependent: at depth 3 it recovers long-context decode (+4 % at 106K, +10 % at 213K) and is
  neutral elsewhere; at depth 2 it never helps (-5 % at 4.3K, ~0 elsewhere). It does not change the agent replay (±0.3 %).
- The 2026-12-09 "depth 2 without lookup beats depth 3 with lookup" observation holds for long fresh prompts (+10 % / +7 % at 106K /
  213K) but not for agent-style short turns, which is what the production criterion measures.

**Decision (rule of the 2026-12-07 MTP promotion: >= +3 % agent replay in both passes, no long-context loss, tool calls not worse):
no configuration qualifies; production stays MTP depth 3 + prompt lookup (`--spec 4`, engine-default `--suffix-draft`).** Depth 2
without lookup is the better setting for long-document / long-prompt work (and is what the desktop gsq-fast profile already uses);
it is recorded as a candidate for a long-context profile, not applied. Observation, not tested further: the gsq2 runs with
`STRATA_BF16_TC=1` had ~20 % higher prefill at 29K (1,988 vs 1,621 tok/s) and somewhat lower decode than this A/B without it.

## Housekeeping (2026-12-09, campaign closed)

**Desktop storage.** Deleted the abandoned 2026-12-05 experiment conversions `F:\q4lab\art\q4bf16` (Q4_K_XL + BF16 dense, full trunk),
`art\q4bf16z` (zero-copy variant) and `art\iq4bf16` (IQ4_XS + BF16 pack without its trunk). No desktop profile, launcher, OpenCode entry
or kept recipe used them (only the historical `maxq/e9_mixed.sh`). NTFS hardlinks: `q4bf16z`'s trunk is the same file as the kept
`art\q4kxl` trunk and its pack's `dense.bin` the same file as `q4bf16`'s, so the deletion freed 32.9 GB (F: 33.7 -> 66.6 GB free) rather
than the folders' apparent 60 GB. Kept: GSQ IQ3_XXS (C:), Q4_K_XL, custom Q6 + BF16 (`art\mixq6`, its own BF16 dense pack), the Q8_0 and
IQ4_NL Engram files, both MTP packs, the 64-chunk KLD reference. Server: the one-chunk KLD test reference and KLD work files removed.

**Gateway.** The experimental `inkling-gsq` profile pointed at a checkpoint no longer on the server. It was removed from the live
config (backup `~/llm/serving/backups/inkling-gsq-removal-20261209T114036`); `serving/add_profiles.py` now drops retired profiles from an
existing config and refuses `--gsq-measured`, so it cannot be regenerated. The Home Assistant package was regenerated (only the
`inkling-gsq` entries changed), validated by HA's config check and loaded with a container restart. The llama.cpp b12843 runtime it
shared with `inkling-obliterated` is kept. The obsolete desktop status pages (ports 8766, 8777, 8778) and their SSH polling were stopped.

**qwen4-1m on Strata 0.1.77** (`phase.sh m1`, logs `results/logs/M1-*.out`). The unchanged 1M launch config (compact MTP depth 2,
q4_0 KV, 1,048,576 tokens, 20,480 GPU KV cells, 1 GiB conversation cache) on its ac85058 engine (control) and on 0.1.77; every 1M flag
exists in 0.1.77, which adds prompt lookup by default.

| Engine | Decode 4.3K / 29K / 106K / 213K | 478K / 980K | Prefill 29K / 980K | Gate (fences, parallel, tools, parser) | Engine RSS / min MemAvailable |
|---|---|---|---|---|---|
| ac85058 (control) | 100.5 / 100.2 / 89.6 / 84.2 | — | 1,226 / — | 36/36, 6/6, 32/32, 0 | 26.7 GiB / 4.4 GB |
| 0.1.77 | **113.6 / 105.4 / 94.2 / 88.6** | 87.6 / 76.4 | 1,220 / 934 (TTFT 17.5 min) | 36/36, 6/6, 32/32, 0 | 26.8 GiB / 4.1 GB |

Needles found at every depth up to 979,629 tokens; VRAM 21.45 GB; 70 MiB swapped out over the 36-minute run (memory guards not
tripped). The gateway profile was moved to 0.1.77 with its arguments unchanged and **kept experimental** (one long-context capture is not
a qualification); rollback = the ac85058 runtime and the backup `~/llm/serving/backups/strata-0177-1m-20261209T123627`.
`qwen4-256k` was not changed.
