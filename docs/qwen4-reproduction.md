# Reproduce the Qwen4 campaign

[Model catalog](models/README.md) · [Leaderboard](leaderboard.md) · [Mixed-precision weights](mixed-precision.md) · [Sanitized raw captures](../bench/qwen4/results/release/README.md) · [Original research report](qwen4-35b-a3b-research-20261204.md)

## Engine, weights and generation settings

The server used RTX 2080 Ti SM75, 22 GB VRAM, 32 GB DDR4 and a 175 W cap. The desktop used RTX 5070 Ti SM120, 16 GB VRAM and 64 GB DDR5. Use the [pinned checkpoint files](models/README.md) and verify their SHA256 following the model card. Qwen4's advertised size is 35B with about 3B active per token. GGUF tools may report 56.38B entries when counting the Engram and other checkpoint tensors. This is a storage count, not the active model size.

- **Current server** Strata v0.2.26 release engine 0.1.74, Linux CUDA 12.9 package, `119f81f2e`. The separate 1M profile used `ac85058` with the `141ab27` serving/tool tree. The 256K profile uses `--spec 3`, INT8 KV and `--ple-io ram`.
- **Current desktop** Strata 0.1.74 native Windows CUDA 13 package, `4b13772d7b0a`. The historical WSL2 and early Windows measurements were `ac85058`. The mixed 1M run used Q4 KV, a 1 GiB conversation cache, and direct read-only Q8_0 Engram.
- **Basalt** native Windows `fe03cb21`, official NVFP4 pack. The two configurations used INT8 KV and 262,144 context. `--drafter mtp` selects MTP. The default uses DFlash2. The archived replay accepted one valid tool call in ten turns for either driver.

For Strata, `--spec N` counts the verifier's anchor as well as drafts. `--spec 3` means draft depth 2. Context capacity includes generation headroom. It is not the measured input depth. `--kv-resident 20480` controls the GPU KV tier in the tested configs. Use model cards and source captures for the exact run-specific cache budget and placement.

## Prepare a Strata checkpoint and launch

Set `STRATA_TERMINAL` to the release's `terminal` checkout. Convert an original GGUF shard 1; keep shard 2 intact. Create the draft artifacts with the upstream Strata setup for the selected checkpoint, including the compact Q4 MTP pack and draft vocabulary. The capture configs show the expected path layout and separate expert-profile inputs. Existing expert profiles were either uniform on the server or learned on the desktop. Without a matching learned profile, placement and throughput can differ.

```sh
python "$STRATA_TERMINAL/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$TRUNK"
python "$STRATA_TERMINAL/tools/iq_pack.py" --gguf "$TRUNK" --out "$PACK" --compat-bf16
python -m bench.qwen4.recipes.prepare_strata B0-prod-control --root "$HOME/llm" --output qwen4-benchmark.json
```

`prepare_strata` prints the loopback launch command. Use the selected release's Python environment. Its [captured inputs](../bench/qwen4/recipes/strata-runs.json) include B0/B3/B4, the S7 long-context replay, Windows E1b/E3/E6 and E9, and the 1M E5c run. Pass the Windows benchmark directory for `--root` when rendering a desktop capture. For running an existing server profile, use a separate rendered config and the [production wrapper](../serving/strata/serve-strata.sh) during a maintenance window. Historical desktop scripts are archived in [windows](../bench/qwen4/desktop/windows) and [WSL](../bench/qwen4/desktop/wsl_run.sh).

```sh
python serving/strata_config.py serving/strata/strata-qwen4-256k.json qwen4-256k.runtime.json --root "$HOME/llm"
```

## Inference and replay

Point `CORPUS` at the matching Strata `engine/src` tree. Use an isolated loopback engine and the existing [q4bench harness](../bench/qwen4/q4bench.py). Measure fresh requests with thinking off, no initial prefix reuse, two strict needles, and a 256-token generation cap. The harness calibrates requested target depth against its tokenizer and records actual prompt tokens, cached tokens, decode, prefill, TTFT and resource samples. Small differences in actual prompt length are expected. A depth with missing usage or throughput is marked invalid.

```sh
python bench/qwen4/q4bench.py --url http://127.0.0.1:8097 --label B0-prod-control --out bench/results/qwen4-reproduction.jsonl --corpus "$CORPUS" --depths 4096,32768,131072 --gen 256 --tools
```

For B3/B4 use their captured config and label. E9d/E9e/E9f used `--depths 4096,32768 --tools`. E1b/E3/E6 and the Basalt comparisons also used a 10-turn replay (`--agent --agent-turns 10`). The server V0–V3 engine comparison used `--agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096`. The server S7 used requested targets `600000,1200000`; the desktop E5c used `1255000`. These targets allow for the harness's calibration undershoot. The actual populated depths appear in the raw rows.

```sh
basalt serve "$BASALT_PACK" --python "$BASALT_PYTHON" --port 8098 --max-context 262144 --kv int8 --drafter mtp
llama-bench -m "$SHARD1" -ngl 99 -fa 1 -ot 'per_layer_token_embd=CPU,blk\.(1[6-9]|[23][0-9])\.ffn_.*_exps=CPU' -p 4096 -n 128 -d 0,32768,65536 -r 2
```

Use the Basalt command without `--drafter mtp` for the default DFlash2 comparison. For the historical llama.cpp series use build b12977 (`1579b0254`), Flash Attention and the placement listed in the matching capture. The archived [server baseline launcher](../bench/qwen4/server/k_baselines.sh) used the historical gateway's exact argv on loopback. Recover the required retired weights with the [Swift card](models/swift.md) or the relevant Inkling model card. Run such profiles against their own local config; the modern production gateway is independent of these captures.

Telemetry comes from NVIDIA device memory, process RSS, system memory and disk counters. Linux swap counts are system-wide. Windows `Pages Output/sec` includes modified mapped files as well as pagefile activity. The reports label the measurement accordingly and record commit separately. For SSD results distinguish startup from timed request reads. Startup includes checkpoint I/O and, for example, can reflect other host writes. The median agent-replay speed is meaningful only when the model performs the requested tools. Short-tool scores are exact schema and argument matches out of eight unless labeled as the separate 32-case suite.

## Frozen coding evaluation

Use the same frozen Docker task images, repository issues, DSH harness and single 40-minute timeout. Agent tool-call count and completion tokens correlate with how the agent works, so report them alongside held-out outcomes. The aggregate leaderboard uses the exact per-task result rows. Reproduce one task with the [harness](../bench/qwen4/agent_eval.py):

```sh
python bench/qwen4/agent_eval.py --task-index 0 --label reproduction --model-id qwen4-35b-a3b-256k --upstream "$GATEWAY_URL" --api-key-file "$INFERENCE_KEY_FILE" --context 262144 --timeout 2400
```

These six selected SWE-bench Verified tasks are a small frozen subset. Results include timeouts and test edits, and each variant was evaluated once per task. The held-out grader overwrites protected tests before execution. Public evidence ships numerical results and edit summaries. It excludes private workspaces, task transcripts, prompts and newly created patch artifacts.

The DSH agent images can be rebuilt from the frozen task images with [build_dsh_images.sh](../bench/qwen4/gsq/swe/build_dsh_images.sh) (`@deepseek-ai/dsh@0.2.2-rc.1`). A rebuilt image is checked against earlier runs by the size of each task's first tool-bearing request, which is identical across all desktop runs. The 2026-12-08 desktop runs ([runner](../bench/qwen4/gsq/swe/desk_swe.sh), [metrics](../bench/qwen4/gsq/swe/swe_report.py)) also publish their agent patches under `bench/qwen4/gsq/swe/`. The controlled GSQ-RCO IQ3_XXS vs UD-Q4_K_XL comparison changed only the weights; the historical rows mix engines, drafters, Engram placement and prompt-lookup settings. Six tasks with one run per configuration cannot rank models in general.
