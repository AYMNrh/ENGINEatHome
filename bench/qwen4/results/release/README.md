# Qwen4 release evidence

The files in this directory preserve measured numeric outcomes and run identifiers from the final campaign. The earlier capture files are in the [parent results directory](..). [Published normalized JSON](../../../../docs/results/qwen4-campaign.json) · [Leaderboard](../../../../docs/leaderboard.md) · [Model cards](../../../../docs/models/README.md)

| File | Contents |
| --- | --- |
| [strata-server-mixed.jsonl](strata-server-mixed.jsonl) | B0/B3/B4 fresh-depth and tool-call measurements |
| [strata-server-engine-ab.jsonl](strata-server-engine-ab.jsonl) | Server ac85058 and 0.1.74 A/B, repeat, and FP8 KV trial |
| [strata-desktop.jsonl](strata-desktop.jsonl) | Native Strata performance, long-context runs, tool calls and invalid attempts |
| [basalt-desktop.jsonl](basalt-desktop.jsonl) | NVFP4 MTP and DFlash2 timing and replay measurements |
| [quality.json](quality.json) | Raw numerical extracts from llama.cpp KLD logs and the Basalt gate |
| [coding.jsonl](coding.jsonl) | All per-task results from the finished frozen-subset evaluations (eight runs, 48 tasks), plus patch-derived test edit counts |
| [coding-controlled.json](coding-controlled.json) | 2026-12-08 controlled desktop comparison (Q4_K_XL vs GSQ-RCO IQ3_XXS on identical engine, drafter, Engram, KV and harness settings), rendered as its own leaderboard section |
| [quick-eval.jsonl](quick-eval.jsonl) | Short instruction, code and tool-call totals |
| [historical-notes.md](historical-notes.md) | Resource and reference microbench evidence |

## Normalized format

`docs/results/qwen4-campaign.json` is schema version 1. `models` maps stable IDs to checkpoint, architecture, status and recipe metadata. Each `records` entry has a type (`depth`, `agent`, `tools`, `quality`, `quality-reference`, `short-eval` or `coding`), capture ID, model ID, hardware, quantization, engine, revision, date, allocated context, KV, MTP, Engram placement, validity, notes, and source with a relative path and row/field locator. The model metadata supplies fields shared by all capture types. Runtime facts and memory values are attached only where measured. `metrics.prompt_tokens` is actual input for the request. Null and omitted fields denote unavailable or inapplicable values.

Memory uses MiB or GiB as indicated in keys, and `windows_commit_gib` is committed memory, not physical RAM. `request_ssd_*` and `request_swap_*` summarize the sampled request window. `disk_read_mib` is per measured request. `run_ssd_*` includes startup. Throughput fields use tokens/s, TTFT and task durations use seconds. `valid=false` preserves failed or misattributed captures in the dataset. For agent replay, validity and `eligible_for_headline` are separate. A completed coding task remains a valid result when it fails its grader or times out.

`python -m bench.qwen4.publication` regenerates the JSON, model cards, leaderboard and SVG from the checked-in capture files and configuration metadata. Public extracts omit prompts, answers, exact tool arguments, private endpoints, workspace contents and runtime logs containing operator-specific paths.
