# Speculative decoding: MTP, draft depth, prompt lookup, DFlash2

## How it works

A cheap drafter proposes several next tokens. The full model verifies them all in one forward pass (a "verify step") and
keeps the longest correct prefix plus one token of its own. If drafts are accepted often, each expensive pass yields
several tokens. Greedy output is unchanged: we verified byte-identical answers with every drafter (16/16 prompts,
`scripts/benchmarking/equiv.py`).

- **Acceptance rate** = accepted draft tokens / proposed draft tokens.
- **Tokens per verify step** = completion tokens / (completion tokens - accepted). This is what speed scales with.

## Drafters measured

| Drafter | What | Desktop GSQ (sm_120) 29K decode | Server (sm_75) 29K decode | Acceptance | Tokens/step |
|---|---|---|---|---|---|
| none | | 163-169 | 88.7 | | 1.00 |
| MTP 2026-12-04 weights | Qwen4's own `blk.40`, compact iq4_nl pack | 245-265 | 92-94 | 42-58 % | 2.15-2.25 |
| **MTP 2026-12-07 weights** | updated official MTP layer (Unsloth sidecar), same pack recipe | **272-301** | **117-123** | 56-71 % | 2.35-2.8 |
| DFlash2 | external block drafter (RadixArk) | 205-216 | 101-108 | 63-71 % | 1.73-2.15 |

The 2026-12-07 MTP weights are the single biggest drafting gain: +15-25 % over the older weights on the desktop and
+25-30 % on the server. DFlash2 accepted a similar share but proposed shorter windows, so it lost on both cards. Basalt's
engine showed the same: MTP was faster than DFlash2.

## Draft depth (`--spec N`)

In Strata `--spec N` is the verify window **including the anchor token**, so draft depth = N - 1: `--spec 3` is depth 2
and `--spec 4` is depth 3. Native MTP packs need N ≥ 2.

Deeper is not automatically faster. Each extra draft position costs drafter time and verify width, and acceptance falls
with distance. Long natural-language or code continuations favour depth. Short replies and fresh long contexts, where
acceptance drops, favour shallow drafting.

Server, older MTP weights, 4.3K / 29.4K decode and the agent replay:

| `--spec` (depth) | 4.3K | 29.4K | agent replay |
|---|---|---|---|
| 2 (1) | **120.8** | **114.7** | 130.8 |
| 3 (2) | 112.9 | 100.8 | **148.5** |
| 5 (4) | 79.5 | 76.4 | 134.1 |

## Prompt lookup (`--suffix-draft N`)

Prompt lookup drafts tokens by finding an earlier repeat of the last N+ tokens in the context and copying what followed.
It costs nothing to compute and helps when the output repeats the input (code edits, quoting). It can hurt when it
proposes long wrong runs that the verifier must reject. Strata 0.1.77 enables it by default (`--suffix-draft 3`);
`--suffix-draft 0` disables it.

## The controlled A/B (server, IQ4_XS, production config, two passes in opposite order)

Only `--spec` and `--suffix-draft` varied. Medians of both passes:

| Config | Decode 4.3K / 29K / 106K / 213K | Acceptance (same) | Agent replay p1 / p2 |
|---|---|---|---|
| **Depth 3, lookup on (production)** | 137.2 / 128.4 / 101.8 / 101.2 | 0.59 / 0.61 / 0.44 / 0.45 | **171.8 / 172.2** |
| Depth 3, lookup off | 136.5 / 130.6 / 97.7 / 91.8 | 0.58 / 0.61 / 0.40 / 0.38 | 171.6 / 171.7 |
| Depth 2, lookup on | 139.9 / 129.4 / 110.6 / 109.5 | 0.70 / 0.66 / 0.53 / 0.54 | 160.0 / 160.0 |
| Depth 2, lookup off | **147.9 / 133.2 / 112.3 / 108.7** | 0.74 / 0.70 / 0.55 / 0.54 | 160.5 / 160.8 |

- **Depth is the larger effect.** Depth 3 was +7 % on short agent turns (replies of about 76 tokens where a third draft
  token is usually accepted) and 8-16 % slower on fresh 106K-213K prompts, where acceptance falls.
- **Prompt lookup depends on depth.** At depth 3 it recovered long-context decode (+4 % at 106K, +10 % at 213K). At
  depth 2 it never helped (-5 % at 4.3K). It did not change the agent replay (±0.3 %).
- On the desktop with GSQ, depth 2 with lookup off gave 288 / 270 tok/s against 265-277 / 202-213 with lookup on, at
  4.3K / 29K.
- **Decision rule used:** promote a drafting change only if it is ≥ +3 % on the agent replay in both passes, with no
  long-context loss and tool calls no worse. Nothing beat production, so it stayed.

The lesson: optimize drafting for the workload you serve. Coding agents (many short turns) and document analysis (fresh
long prompts) want different settings. Run `scripts/benchmarking/draft_ab.py` on your own hardware. It runs both passes
in opposite order and applies the same promotion rule.

## Output-equivalence testing

Before trusting a drafter's speed, confirm it does not change outputs:

```bash
# start each configuration with greedy settings (and --deterministic if the engine has it), then:
python scripts/benchmarking/equiv.py --url http://127.0.0.1:8097 --label nospec --out equiv.jsonl --qeval-dir scripts/benchmarking
python scripts/benchmarking/equiv.py --url http://127.0.0.1:8097 --label mtp1207 --out equiv.jsonl --qeval-dir scripts/benchmarking
python scripts/benchmarking/equiv.py --compare equiv.jsonl --ref nospec
```

All four drafters gave 16/16 identical answers to no-speculation in deterministic mode. Without deterministic mode, small
nondeterminism (batch order, memory state) changes a few outputs between any two runs; compare streamed vs non-streamed
twice before calling something a drafter bug.

## Practical settings

| Situation | Setting |
|---|---|
| Coding agent, fast GPU with partial residency (desktop GSQ) | `--spec 3 --suffix-draft 0` |
| Coding agent, all experts resident (server) | `--spec 4`, lookup default |
| Fresh long documents | `--spec 3 --suffix-draft 0` |
| New drafter weights released | rebuild the MTP pack (`convert_qwen4.py --model mtp-1207` pattern), then run the A/B |
