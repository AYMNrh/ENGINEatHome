# Engine and model upgrades: qualify before you promote

Inference engines for new model architectures change weekly. Every upgrade in the campaign followed the same short
procedure. It caught one regression and one bug, and it confirmed two real gains.

## Procedure

1. **Install side by side.** Use a new folder (`install_strata.py --dest .../strata-<version>`) and keep the old runtime
   untouched for rollback. Verify package checksums against the release's published digests.
2. **Same everything else.** Same weights, profile, sampling, prompts, power limit and machine state. Change only the
   engine, or only the weights, never both.
3. **Correctness gate first** (`scripts/benchmarking/correctness.py`): code-fence answers with thinking on, parallel tool
   calls, tool-result continuation, streamed = non-streamed, zero parser failures. Then `smoke_test.py`.
4. **Performance.** Run q4bench at 4.3K and 29K, plus 106K and 213K if you serve long context, with the agent replay.
   Alternate old and new in the same session, two passes in opposite order on noisy machines.
5. **Decide with a rule written before the run.** We used: promote only if correctness passes and the agent replay or the
   target metric improves ≥ 3 % in both passes, with no long-context loss and tool calls no worse.
6. **Deploy with a backup** of every changed config, a one-line rollback note, and a post-deploy check: real request,
   cache reuse, tool call, and the engine version in the log.

## What upgrades actually did

| Upgrade | Measured effect | Decision |
|---|---|---|
| Strata PR build `ac85058` → 0.1.74, server | decode +11-13 %, agent +12 % | adopted |
| 0.1.74 → 0.1.77, desktop | prefill +27-40 %, decode unchanged | adopted |
| 0.1.74 → 0.1.77, server | speed unchanged; serving-layer bug fix (empty answers after code fences) | adopted for correctness |
| MTP 2026-12-04 → 2026-12-07 weights | +15-25 % decode (desktop), +25-30 % (server) | adopted |
| `--kv fp8` on Turing | prefill -6 to -14 %, worse tool accuracy | rejected |
| DFlash2 instead of MTP | slower on both GPUs | rejected |
| Depth 2 vs depth 3 on the server | depth 3 +7 % agent, -8-16 % long prompts | kept depth 3 |
| GSQ on the 2080 Ti | slower, 2x KLD | rejected |
| qwen4-1m profile ac85058 → 0.1.77 | +5-13 % decode at 4.3K-213K; 979,629-token run passed | moved, kept experimental |

## Versions validated by this kit

| Component | Version | Pin |
|---|---|---|
| Strata release | v0.2.29 (engine and Control 0.1.77; serving layer from the tag) | tag commit `3f72fa282604` |
| Windows engine | `strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz` | sha256 `01fadbf3…b808`; build `84b1e8307f54+cuda13.0` |
| Linux engine | `strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz` | sha256 `e6e77574…9104c`; build release-0.1.77-cuda12-12.9 |
| Unsloth GGUF | `unsloth/Qwen4-35B-A3B-GGUF` | revision `85a51187d937d87d799be9a10fa30732ee31432c` |
| MTP sidecar | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b` |
| GSQ-RCO | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | revision `57c1c9fe6aeb68330d48cbe970f17e514896ba88` |

Full hashes are in [SOURCES.md](../SOURCES.md).

## Managed updates

Strata's desktop app and "Control" component can update engines and drafters automatically. The kit starts the engine
directly with explicit paths (`serve/server.py --config`), so nothing changes behind your back. If you use the managed
app, pin versions for anything you benchmark, and re-qualify after each update.

## Re-converting after an engine upgrade

Conversion tools change too. Rule: serve with the trunk and pack produced by the same release's `terminal/tools`, or a
release documented as compatible. The 0.1.77 tools produced byte-identical trunk views for the GSQ files. Check yours
with `format_check.py` and compare `converted.sha256`.
