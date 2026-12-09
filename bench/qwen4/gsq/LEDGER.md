# GSQ-RCO IQ3_XXS and Strata 0.2.29 / engine 0.1.77: controlled comparison (2026-12-08)

Machines: **desktop** RTX 5070 Ti 16 GB, 7800X3D, 64 GB, Windows 11 (native Strata); **server** RTX 2080 Ti 22 GB at 175 W, 30 GB RAM, Ubuntu.
Production was not changed: the server gateway (`qwen4-256k`, Strata 0.1.74) was paused only through `gpuexec` and restored
after each batch, and the GPU stayed at 175 W. The desktop serve scripts were not changed either. Nothing is promoted.

## Provenance

| Item | Value |
|---|---|
| Strata release | v0.2.29 (tag commit 3f72fa282604), engine/Control 0.1.77 |
| Desktop engine | `C:\q4lab\rt-0177` ← `strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz` sha256 01fadbf3…b808, build 84b1e8307f54+cuda13.0, strata.exe b0d4e9bc…16f3; 12/12 files match engine-component.json |
| Server engine | `~/llm/runtimes/strata-qwen4-0.1.77` ← `…linux-x86_64-cuda-cuda12.tar.gz` sha256 e6e77574…c104c, release-0.1.77-cuda12-12.9 (sm_60…120), bin/strata 3262e99a…755d; 10/10 files match |
| Serving layer | `terminal/` from the v0.2.29 source tarball; production 0.1.74 runtimes untouched (separate dirs, port 8097, own logs) |
| Model | ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF @57c1c9fe (Strata's pin; HF main 5ad37d06 has the same file), `…IQ3_XXS-00001-of-00002.gguf` 15,537,914,144 B, sha256 6c9edd5e…b033 (= the new 2026-12-07 MTP layer) |
| Engram | Reused: Unsloth UD-Q4_K_XL shard 2 (IQ4_NL, `per_layer_token_embd` 128 × 160,003,584) and `hf/engram-q8` (Q8_0). Same tensor/shape and identical PLE hash metadata (`ple.layer_multipliers`, `head_offsets`, `head_vocab_sizes`) as the GSQ file. BF16 engram not downloaded. |
| Drafters | Old MTP `art/mtp-rt-iq4nl` (Qwen 12-04 weights); 1207 MTP `art/mtp-rt-iq4nl-1207` (Unsloth Q8_0 sidecar @400b911 → iq4_nl pack); in-file 1207 MTP `mtp-rt-blk40` (blk.40 of the GSQ file, Q4_K, `qwen4_mtp_rt.py --experts native`); DFlash2 RadixArk/Qwen4-35B-A3B-Dflash2 @e2d57346 (safetensors 50dd263e…), packed Q4_0 + Q4_0 selector: sha256 5998c272…008b = Strata's pin |
| Managed updates | None possible: the engine is started directly with explicit `--mtp`/pack paths through `serve/server.py`; no `strata launch`/Control flow ran, so no draft layer was replaced. Old packs unchanged. |
| KLD reference | Unsloth **UD-Q8_K_XL + Q8_0 engram** (not BF16), llama.cpp b12977, 64 × 512-token mixed corpus, scored rows 256-511 (16,320) |

## Format preservation (format_check.py, results/format_check.json)

- Original file vs the published RCO allocation: 911/911 tensor types match.
- Trunk view (`qwen4_split_gguf.py`): 741 tensors byte-identical; the 170 fused tensors it splits (attn_qkv_gate, hc_*_down_inject, ssm_beta_alpha) keep their type and the pieces concatenate to the original bytes exactly; only blk.40 (MTP) is left out.
- Pack (`iq_pack.py --compat-bf16`): the native expert table carries each layer's exact GSQ types (gate/up IQ1_M…IQ3_S, down IQ2_XXS…IQ3_S; 40/40 layers match). **No RCO-searched tensor is converted.** The engine gets 240 fixed Q8_0 hyper-connection projections as BF16 (rounded, max |err| 0.0018), 80 F32 → BF16 (exact) and one BF16 → F16 (`ple_conv1d`): the same treatment every Unsloth build gets.

## 1. Controlled non-speculative comparison (Strata 0.1.77)

Speculation fully off: no `--mtp`, `--suffix-draft 0`, `--spec 2`; engine reports `drafts accepted 0 of 0`. Thinking off, greedy, q4bench prompts
(4.3K / 29K actual tokens, 256 generated), 3 × 4.3K + 2 × 29K per session. Needles 100 % in every run.
Desktop: IQ4_NL engram `--ple-io direct`, learned profile, int8 KV, 262,144 ctx, prefill 4096, reserve 1024 MiB.
Server: production settings (IQ4_NL engram locked in RAM, uniform profile, `--resident-experts`, int8 KV, 262,144 ctx, reserve 512) plus `STRATA_BF16_TC=1` for all three.

| Machine | Config | Decode 4.3K | Decode 29K | Prefill 4.3K / 29K | TTFT 4.3K / 29K | Stored KLD / top-1 | Runtime KLD / top-1 | GPU experts | Peak VRAM | Engine RAM (WS / private) | Peak commit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Desktop | UD-Q4_K_XL | 128-137 (2 sessions) | 129-135 (one 104 outlier) | 4.7-5.1K / 7.2K | 0.9 / 4.1 s | .0422 / 92.25 % | .0431 / 92.2 % | 4,335 (42 %) | 14.1 GB | 26.4 / 39.4 GiB | 94.1 GiB |
| Desktop | custom Q6 + BF16 (mixq6) | 102-109 | 102-107 | 4.3-4.5K / 6.7K | 1.0 / 4.4 s | .0297 / 93.34 % | stopped by watchdog (commit) | 2,331 (23 %) | 14.1 GB | 30.9 / 43.3 GiB | 98.0 GiB (min avail 3.1 GiB) |
| Desktop | **GSQ-RCO IQ3_XXS** | **164-170** | **163-169** | 5.2K / 6.7K | 0.8 / 4.4 s | **.1202 / 87.07 %** | **.1211 / 87.2 %** | 8,083 (79 %), 99.3 % hit | 14.0 GB | 18.6 / 31.4 GiB | 85.8 GiB |
| Server | UD-IQ4_XS (production) | 94.5 | 92.8 | 1.83K / 2.00K | 2.3 / 14.7 s | .0551 / 91.01 % | .0566 / 91.0 % (16 ch.) | 10,240 (100 %) | 20.5 GB | RSS 21.0 GiB | - |
| Server | selective BF16 | 90.5 | 88.9 | 1.83K / 2.00K | 2.3 / 14.7 s | .0530 / 91.45 % | .0531 / 90.7 % (16 ch.) | 10,240 | 21.2 GB | RSS 21.0 GiB | - |
| Server | **GSQ-RCO IQ3_XXS** | **90.2** | **88.7** | 1.58K / 1.93K | 2.7 / 15.2 s | **.1202 / 87.07 %** | **.1186 / 86.6 %** (16 ch.) | 10,240, 11.3 GiB | 15.1 GB | RSS 21.3 GiB | - |

Desktop decode spread within a session is ±3-5 %; server spread < 0.5 %. Runtime KLD = Strata's own decode-path logits
(`runtime_kld.py`: prompt = first 257 tokens, the true continuation forced with `--spec-follow`, `STRATA_LOGITS_DUMP`), scored
exactly like llama-perplexity against the same reference; the native GGUF path does not support `--dump-logits`. Strata's
runtime (int8 KV, BF16 copies, kernels) adds ~0.001 KLD to every model. PPL ratios: GSQ 1.009 (stored) / 1.011 (runtime);
PPL cannot separate these quants, KLD and top-1 can. Desktop SSD reads per session 15-31 GiB (the expert arena read at start),
**0 pages written to the pagefile** anywhere; server swap in/out 0-1 page per session.

## 2. Engine 0.1.74 vs 0.1.77 (same weights, same settings)

| Machine | Config | 0.1.74 decode 4.3K / 29K | 0.1.77 decode 4.3K / 29K | 0.1.74 prefill 4.3K / 29K | 0.1.77 prefill 4.3K / 29K |
|---|---|---|---|---|---|
| Desktop | Q4_K_XL, no speculation | 126.6 / 130.4 | 128-132 / 132 (r2) | 4,044 / 5,051 | 4,724-5,126 / 7,153-7,197 (+27-40 %) |
| Desktop | Q4_K_XL + 1207 MTP, `--spec 3` | 228 / 216 | 224 / 225 | 3,837 / 5,058 | 4,951 / 7,094 (+29-40 %) |
| Server | IQ4_XS, no speculation | 94.2 / 92.5 | 94.5 / 92.8 | 1,827 / 1,992 | 1,832 / 2,001 |

Decode is unchanged within noise on both machines; prefill/TTFT improve 27-40 % on the desktop and not at all on the server.
The serving layer of 0.1.77 fixes a real production bug (section 5).

## 3. Old MTP vs 1207 MTP vs DFlash2 (GSQ-RCO IQ3_XXS, 0.1.77, `--suffix-draft 0`)

MTP: `--mtp-hnorm stream --mtp-q4 all`, window = production (desktop `--spec 3`, server `--spec 4`). DFlash2: tap block-input, window 8 (desktop) / 6 (server), conf 0.5 = Strata's own choice for each card.
Tokens per verify step = completion / (completion − accepted).

| Machine | Drafter | Decode 4.3K | Decode 29K | Draft acceptance | Tokens / step | Extra VRAM vs none | Correctness gate | Deterministic output = no-spec |
|---|---|---|---|---|---|---|---|---|
| Desktop | none | 164-170 | 163-169 | - | 1.00 | - | pass | ref (median 176 tok/s) |
| Desktop | old MTP (12-04) | 255-269 | 245-265 | 58 % | 2.15 | ≈ 0 (expert slots 8,083 → ~7,400) | pass | 16/16 identical (280) |
| Desktop | 1207 MTP, iq4_nl pack | 272-296 | 272-290 | 67-69 % | 2.35 | ≈ 0 (fewer slots) | pass | 16/16 (314) |
| Desktop | **1207 MTP, in GSQ file (Q4_K)** | **282-287** | **277-301** | 66-71 % | 2.35 | ≈ 0 (fewer slots) | pass | 16/16 (302) |
| Desktop | DFlash2 | 243-260 | 205-216 | 63-71 % | 1.73-2.15 | ≈ 0 | pass | 16/16 (276) |
| Server | none | 90.2 | 88.7 | - | 1.00 | - | pass | ref (93) |
| Server | old MTP | 96-102 | 92-94 | 42 % | 2.25 | +0.8 GB | pass | 16/16 (111) |
| Server | 1207 MTP, iq4_nl pack | 112-121 | 117-118 | 56-62 % | 2.75 | +0.8 GB | pass | 16/16 (147) |
| Server | **1207 MTP, in GSQ file** | 114-133 | **117-123** | 58-62 % | 2.8 | +0.8 GB | pass | 16/16 (141) |
| Server | DFlash2 | 112-119 | 101-108 | 65-71 % | 1.9-2.15 | +0.6 GB | pass | 16/16 (120) |

The old MTP runs on the new engine (no limitation). The 1207 weights are the gain (+15-25 % over the old on the desktop,
+25-30 % on the server); the in-file Q4_K pack and our iq4_nl pack of the same weights are equal within noise. DFlash2 is
slower than MTP on both cards, most at 29K (it accepts a similar share but proposes shorter windows). Same-settings control on
the desktop: **Q4_K_XL + 1207 MTP = 224 / 225 tok/s vs GSQ + 1207 MTP = 284 / 289** (+27 %).

## 4. Engram precision (GSQ-RCO IQ3_XXS)

| Engram | Stored KLD / top-1 / PPL ratio | Runtime KLD / top-1 (desktop, 64 ch.) | Decode 4.3K / 29K (desktop, direct reads) |
|---|---|---|---|
| IQ4_NL (Unsloth shard 2, 11.5 GB) | .1202 / 87.07 % / 1.0091 | .1211 / 87.2 % | 164-170 / 163-169 |
| Q8_0 (21.8 GB) | .1180 / 87.05 % / 1.0087 | .1192 / 87.3 % | 164-171 / 164-168 |

The table's precision is ~2 % of GSQ's error and costs nothing in speed when read from the SSD. The 41 GB BF16 table is not justified (ISTA's own task scores used it; ours cannot be assumed equal).

## 5. Correctness and tool-call reliability (correctness.py + qeval.py)

Fence = 12 coding specs × (greedy + 2 seeds at the model card's T 1.0 / top-p .95 / top-k 20), thinking on (effort low): answer present + hidden tests.
Multi = one request needing 2-3 parallel calls; result = continuation after a tool result; stream = same greedy request streamed / not / streamed again.

| Machine | Config | Fence answers / tests | Empty answers (cause) | Multi | Result | Stream = non-stream | qeval IF / code / tools |
|---|---|---|---|---|---|---|---|
| Desktop | Q4_K_XL, **0.1.74 serving layer** | 35/36 / 34 | **1: PARSER (fence glued to the end of thinking)** | 6/6 | 6/6 | 4/6 (rest nondeterminism) | 23/24, 20/20, 32/32 |
| Desktop | Q4_K_XL 0.1.77 (2 sessions) | 36/36 / 35-36 | 0 | 5-6/6 | 6/6 | 4/6 | 22/24, 20/20, 31-32/32 |
| Desktop | Q6 + BF16 0.1.77 (2 sessions) | 36/36 / 35-36 | 0 | 6/6 | 6/6 | 3-4/6 | 22-23/24, 20/20, 31-32/32 |
| Desktop | GSQ 0.1.77 (2 sessions + Q8 engram) | 36/36 / 35-36 | 0 | 6/6 | 6/6 | 3/6 (+1 preamble-only) | 22/24, 20/20, **29-31/32** |
| Server | IQ4_XS 0.1.74 / 0.1.77 | 36/36 / 36 | 0 | 6/6 | 6/6 | 6/6 | 23/24, 20/20, 31/32 |
| Server | selective BF16 0.1.77 | 36/36 / 35 | 0 | 6/6 | 6/6 | 6/6 | 22/24, 20/20, 32/32 |
| Server | GSQ 0.1.77 (+ 4 drafters) | 36/36 / 36 | 0 | 5/6 | 6/6 | 6/6 | 22/24, 20/20, **29/32** |

- The 0.2.29 parser bug is reproduced on **our production model with the 0.1.74 serving layer**: a sampled answer whose thinking ended in a closed code fence came back empty (finish=stop, 148 tokens, all kept as reasoning). Replaying Strata's own cases through `serve.frontend.OutputParser`: 0.1.74 returns an empty answer for a fence glued to `</think>`, 0.1.77 returns the code. Both production gateways still run the 0.1.74 serving layer.
- GSQ's tool misses are all the same: it refuses the provided `bash` tool ("I can't run shell commands directly") on `pytest`, `rm -rf build`, `pip install` (2-3 of 32 per session vs 0-1 for the others). No parser failure anywhere on 0.1.77.
- Strata's logprobs stream carries only the answer's tokens (no reasoning, no `</think>`, no tool-call markup), so raw-token inspection cannot separate parser from model failures; the classifier uses finish reason + reasoning tail instead (documented in correctness.py).
- One streamed vs non-streamed difference that is not nondeterminism: the stream sends a short preamble ("I'll open the file for you.") before a tool call that the non-streamed message drops; the call itself is identical.

## 6. Quality vs throughput (Pareto, 29K decode with each machine's best drafter where measured)

| Machine | Config | Runtime KLD | Decode 29K, no spec | Decode 29K, 1207 MTP | On the frontier? |
|---|---|---|---|---|---|
| Desktop | Q6 + BF16 | ~.030 (stored) | 102-107 | not measured today | yes (quality end) |
| Desktop | Q4_K_XL | .043 | 129-135 | 218-231 | yes (middle) |
| Desktop | GSQ IQ3_XXS | .121 | 163-169 | 277-301 | yes (speed end; 2.8× Q4's KLD) |
| Server | selective BF16 | .053 | 88.9 | not measured | yes |
| Server | IQ4_XS (production) | .057 | 92.8 | (prod 12-07: 114-121 at depth 3) | yes |
| Server | GSQ IQ3_XXS | .119 | 88.7 | 117-123 | **no**: slower than IQ4_XS without speculation and 2.1× the KLD |

## Recommendation (nothing promoted)

- **Server: keep UD-IQ4_XS.** GSQ is dominated on the 22 GB card: everything already fits, GSQ decodes 4-5 % slower, prefills up to 14 % slower, has twice the KLD and more tool refusals; its only gain (5 GB less VRAM) is not needed. The 1207 MTP gain is already in production. Engine 0.1.77 brings no speed; its serving layer fixes the empty-answer bug.
- **Desktop: keep Q4_K_XL (or the Q6 + BF16 mix for quality).** GSQ + 1207 MTP is the fastest configuration measured (~285 tok/s, +27 % over Q4_K_XL + MTP at equal settings, 8 GiB less RAM) but at 2.8× Q4_K_XL's KLD (87 % vs 92 % top-1) and with more shell-tool refusals; worth it only as an optional "fast" profile. Engine 0.1.77 is worth taking on the desktop: +27-40 % prefill at equal decode, plus the parser fix.
- Drafter: the 1207 MTP everywhere (in-file or our pack, equal); DFlash2 loses on both cards.
- Not run (by instruction or not justified): 106K (GSQ not promising at 29K on quality), SWE-bench, 1M, BF16 engram.

## Files

`results/desktop/*.jsonl`, `results/server/*` (q4bench, correctness, qeval, runtime KLD, equivalence, per-run logs), `results/kld-gsq-*.log`,
`results/format_check.json`, `results/peaks-20261208.txt` (desktop peaks recomputed: the watchdog CSV has no date and the first
phase-A PEAK lines mixed in rows from earlier days), summary `docs/results/gsq-rco-20261208.json`.
Scripts: `correctness.py`, `equiv.py`, `runtime_kld.py`, `format_check.py`, `summarize.py`, `desk_*.sh`, `server/*.sh`;
desktop harness extended in place (`F:\q4lab\maxq\srun.sh`, `run_kld.sh`; backups `*.bak-gsq`).
Incidents: first GSQ phase-A gate rule too strict (fixed, re-run as r2); a queued control briefly hit the GSQ in-file-MTP server
(that session re-run as `-r2`); phase C's first pass split Windows paths on `:` (re-run); the mixq6 runtime-KLD pass was stopped by the memory watchdog at chunk 44.

## 7. Agentic coding: the six frozen SWE-bench Verified tasks (desktop, 2026-12-08 evening, user-requested)

Harness unchanged: `bench/qwen4/agent_eval.py` (DSH agent in a network-isolated container, same prompt, max_tokens 32,768,
262,144 context, 40-min limit, strict = held-out tests pass AND the agent finished on its own), one task at a time, fresh
workspace and session per task. The DSH images had been removed in the 2026-12-05 Docker cleanup and were rebuilt with the
original recipe (`swe/build_dsh_images.sh`: frozen task images by digest + `@deepseek-ai/dsh@0.2.2-rc.1`, node 24.15). Identity
check: the first tool-bearing request is byte-identical in size to every historical desktop run (23,555 / 24,776 / 26,258 /
25,411 / 26,524 / 28,008 B), i.e. same system prompt and tool schema.

Server: Strata 0.1.77 engine + 0.1.77 serving layer, GSQ-RCO IQ3_XXS trunk/pack, 1207 MTP iq4_nl pack depth 2 (`--spec 3`),
Q8_0 Engram direct (SSD), int8 KV, 262,144 ctx, reserve 1,024 MiB, **`--suffix-draft 0`** (q4bench check: 288 / 270 tok/s at
4.3K / 29K; with the default prompt lookup it was 265-277 / 202-213). All historical runs used the default prompt lookup.

| Run | Engine · MTP | Strict | Total min | Mean / median s | Generated tok (reasoning) | Strict/h | Tok per pass | Calls / invalid | Agent decode tok/s | Max ctx | Test edits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **GSQ IQ3_XXS desktop** | 0.1.77 · 1207 d2, lookup off | **6/6** | **28.1** | 281 / 240 | 245,197 (199,745) | **12.8** | 40,866 | 311 / 2 | 265.7 | 112,097 | none (2 tasks added tests) |
| Q4_K_XL desktop | ac85058 · old d2 | 5/6 | 38.2 | 382 / 330 | 216,532 (169,001) | 7.9 | 43,306 | 336 / 0 | 163.1 | 130,769 | 10449: 6 lines (failed) |
| Q4_K_XL desktop | 0.1.74 · old d2 | 5/6 | 37.4 | 374 / 266 | 280,757 (245,964) | 8.0 | 56,151 | 240 / 1 | 200.7 | 174,443 | none |
| Q6 + BF16 desktop | 0.1.74 · old d2 | 6/6 | 54.0 | 540 / 554 | 320,299 (272,063) | 6.7 | 53,383 | 337 / 0 | 148.8 | 135,650 | none |
| IQ4_XS server | ac85058 · old d2 | 6/6 | 58.1 | 581 / 512 | 223,662 | 6.2 | 37,277 | 338 / 0 | 104.2 | 117,258 | 10449: 3 lines (passed) |
| Swift 1.5 server | llama.cpp b12519 | 6/6 | 99.2 | 992 / 1002 | 130,425 | 3.6 | 21,738 | 245 / 1 | 28.6 | 90,754 | none |
| Inkling Maximum server | llama.cpp fork | 5/6 | 96.4 | 964 / 702 | 161,986 | 3.1 | 32,397 | 344 / 0 | 43.0 | 163,015 | 10449: 3 lines |

Per task (s, P = strict pass): requests-1142 P190, requests-5414 P173, pytest-10081 P179, pytest-6202 P290, sphinx-10323 P404,
sphinx-10449 P449 (the task both Q4_K_XL runs failed). GSQ: 0 timeouts, 0 shell refusals, 2 invalid calls (bash without a
`command`, sphinx-10323) both followed by successful calls; 98.3 % of 12.7M prompt tokens served from the prefix cache; 16.9 min
in the model, 11.2 min in tools. Peak VRAM 14.1 GB, min available RAM 7.8 GiB, peak commit 93.7 GiB, no MEMGUARD stop.
One run per configuration: a one-task difference does not establish general coding ability, and engine / MTP / prompt-lookup
settings differ from the historical runs (no rerun of historical models by instruction). Raw: `F:\q4lab\agent-eval\qwen4-gsq3xxs-desktop`,
copies `swe/` (patches, results, batch log); metrics `docs/results/gsq-swe-20261208.json` (`swe/swe_report.py`); leaderboard regenerated.

## 8. Controlled comparison: Q4_K_XL vs GSQ on identical settings (desktop, 2026-12-08 21:30-22:13)

The section 7 table compares GSQ with historical runs on older engines, the old MTP and prompt lookup on. To isolate the weights,
Q4_K_XL (UD-Q4_K_XL trunk/pack, `art/q4kxl`) was run on the same six tasks with the server config of the GSQ run except the model
paths (verified by a JSON diff of the two engine configs): Strata 0.1.77 engine + serving layer, 1207 MTP iq4_nl pack depth 2,
Q8_0 Engram direct, int8 KV, 262,144 ctx, reserve 1,024 MiB, `--suffix-draft 0`, `--stats`; same DSH images, prompt, tools,
budgets, limits and grader; first tool-request sizes identical. q4bench check of this config: 207 / 203-204 tok/s at 4.3K / 29K
(GSQ 288 / 270-271). Q4_K_XL needs ~7 GiB more engine RAM: to keep its idle commit (96.3 of 100.8 GiB) from tripping the memory
guard, the idle ComfyUI service (5.3 GB committed, 0.03 GB resident) was stopped for this run only and restarted afterwards
(queue HTTP 200); the Docker VM page cache was dropped between tasks (untimed). Neither changes physical RAM available to the engine.

| | Q4_K_XL (control) | GSQ-RCO IQ3_XXS |
|---|---|---|
| Stored KLD / top-1 (Q8_0 Engram) | 0.0410 / 92.5 % | 0.1180 / 87.0 % |
| Strict | 6/6 | 6/6 |
| Total / mean / median | 42.6 min / 426 s / 460 s | **28.1 min / 281 s / 240 s** |
| Strict passes per hour | 8.5 | **12.8** |
| Generated (reasoning) tokens | 278,703 (230,793) | 245,197 (199,745) |
| Agent decode / prefill tok/s | 216.3 / 2,198 | 265.7 / 2,497 |
| Prompt cache hit | 98.6 % | 98.3 % |
| Model / tool minutes | 23.0 / 19.5 | 16.9 / 11.2 |
| Tool calls / invalid / refusals / timeouts | 319 / 0 / 0 / 0 | 311 / 2 (recovered) / 0 / 0 |
| Test edits | sphinx-10449: 3 existing expectation lines removed = the same lines the upstream held-out patch removes (legitimate, grader replaces the file) | none (2 tasks added tests) |
| Peak VRAM / engine RAM / commit / min available | 14.1 GB / 26.5 GiB / 92.7 GiB (ComfyUI stopped) / 4.6 GiB | 14.1 GB / 21.6 GiB / 93.7 GiB / 7.8 GiB |

Per task (s, Q4_K_XL vs GSQ): requests-1142 166 vs 190, requests-5414 420 vs 173, pytest-10081 179 vs 179, pytest-6202 595 vs 290,
sphinx-10323 694 vs 404, sphinx-10449 500 vs 449. Both strict on all six. On identical settings Q4_K_XL also passed sphinx-10449,
which it failed in both historical runs, so that historical failure was not a stable model limitation.

Finding: KLD did not predict the coding outcome here (2.9x the KLD, same 6/6, 34 % less time). One run per configuration on six
tasks; not a claim of general superiority. Q4_K_XL keeps the better fidelity and a cleaner tool-call record.

Profiles (`bench/qwen4/desktop/maxq/serve_profile.sh`, F: copy backed up as `serve_profile.sh.bak-gsqfast`): `gsq-fast` = the exact
GSQ SWE config, `q4kxl-0177` = the control config (both DRY-run-diffed against the run configs: identical). Existing profiles and
`win_serve.sh` (production Q4_K_XL) unchanged. Server GSQ checkpoint deleted (`~/llm/models/qwen4-35b-a3b-gsq-iq3xxs`, 17 GB,
no references; server 24 GB free; 175 W, gpu-power-limit enabled, gateway up). Desktop GSQ checkpoint kept.
Leaderboard: separate "Controlled desktop coding comparison" section (`bench/qwen4/results/release/coding-controlled.json`,
`swe/controlled_release.py`), historical table unchanged and labelled as context.

## 9. Promotion (2026-12-09, user-approved)

**Desktop default = `gsq-fast`.** `win_serve.sh` is now a profile launcher (`win_serve.sh [PROFILE] [PORT]`, default gsq-fast/8097;
stops whatever serves the port first; `stop`). Profiles from `maxq/serve_profile.sh`: gsq-fast (default), q4kxl-0177 (higher-fidelity
general purpose), max-intelligence (highest numerical fidelity, 0.1.74), max-context. Rollback: the previous launcher is kept verbatim
as `win_serve-legacy-pr7774.sh` (F: and repo; also `win_serve.sh.bak-gsqdefault` on F:); old-style calls (model dir as 2nd arg) forward to it.
Verification (no benchmarking): default start 16 s, engine config identical to the SWE run (JSON diff), engine 0.1.77, 14.5 GB VRAM;
`correctness.py --quick --skip-qeval` gate pass (fence 8/8 answers, 8/8 tests, multi 6/6, result 6/6, stream: 0 real diffs, 3/6
byte-identical + preamble/nondeterminism only, 0 parser failures); `prod/verify_cache.py`: continued conversation reused 13,836 of
13,860 prompt tokens (first token 0.09 s, streamed usage OK), a diverging branch reused 0 (single-conversation cache); OpenCode 1.18.16
(new local provider `desktop/gsq-fast`, config backed up as opencode.json.bak-20261209-desktop): file write + bash tool, correct output, 7 s;
`prod/switch_check.sh`: q4kxl-0177 29 s, max-intelligence 74 s (0.1.74), back to gsq-fast 16 s, a correct tool call and answer on each,
one engine process left. gsq-fast left running on 8097.

**Server production upgraded to 0.1.77** (qwen4-256k, stock UD-IQ4_XS; arguments unchanged: 1207 MTP --spec 4, IQ4_NL engram
locked RAM, int8 KV, 262,144 ctx). Qualification under gpuexec (`Q77-prod-iq4xs`): correctness gate pass (fence 36/36 answers, 35/36
tests, multi 6/6, result 6/6, stream 6/6, 0 parser failures), decode 125.6 / 137.2 tok/s at 4.3K / 29.4K, prefill 1,462 / 1,616,
VRAM 21.3 GB, swap negligible. Deployed: backups `~/llm/serving/backups/strata-0177-20261209T010813` (+ add_profiles' own
config.json.before-profiles-20261209T011039); qwen4-measured.json runtime/qualification/notes/description; `add_profiles.py
--qwen4-strata-measured` (checksums re-verified; every other profile byte-identical); strata-qwen4-256k.json exe/cwd -> 0.1.77;
serve-strata.sh comment; 0.1.77 MANIFEST purpose; gateway restarted. Post-deploy: gateway autoload on 0.1.77, cache reuse 13,838/13,863
(first token 0.15 s), gate pass on the live backend (fence 8/8, multi 6/6, result 6/6, stream 6/6, 0 parser failures), OpenCode
through the gateway (qwen4-256k-low): file write + bash, correct, 13 s; Home Assistant polling /admin/status every 15 s (its decode-speed
template error appears only while the gateway is paused: 1,184 times in 72 h, none after the restart); 175 W, gpu-power-limit enabled.
qwen4-1m and the Inkling profiles unchanged. Rollback: exe/cwd back to strata-qwen4-0.1.74 + gateway restart.
SWE-bench Docker images kept (C:, ~10 GB) for future evaluations.
