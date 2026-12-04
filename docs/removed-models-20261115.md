# Models selected for removal — 15 November 2026

Selected to make room for photo recovery:

- Qwen3.8 Flash Next IQ3_S: `F:\Strata-QAH-comparison\models\IQ3_S`
- Qwen3.8 Flash Next GSQ-RCO Coder IQ1_M: `F:\Strata-QAH-comparison\models\Coder-IQ1_M-20261017`
- Qwen3.6 35B-A3B IQ3_XXS: `F:\Strata-QAH-comparison\models\Qwen3.6-35B-A3B-IQ3_XXS`
- Qwen3.8 27B UD-IQ4_XS: `F:\llama.cpp\models\Qwen3.8-27B-UD-IQ4_XS.gguf`

The two Flash Next variants shared a 26.82 GiB hard-linked shard. Benchmark results remain in the repository and results directories.

# Removed — 2 December 2026 (to free drive F: for the TikTok pipeline)

Strata serving moved to the homelab on 19 November; these desktop copies were only used for the 9–24 November tests. User-approved:

- `F:\Strata-IQ3S-0160` (Qwen3.8 Flash Next GSQ-RCO IQ3_S weights + Strata 0.1.60/0.1.61 release bundles)
- `F:\Strata-QAH-comparison\models\coder-IQ1_M`, `models\Dense-UD-IQ3_S`, `mtp`, `packs`, `dflash2`, `edge0-runtime`, `agent-tmp`
- `F:\llama.cpp\strata-data`

Kept: `F:\Strata-QAH-comparison\agent-results` (raw test logs) and `models\inkling-2-mini`.

# Removed — 4 December 2026 (homelab server, at the user's request)

- **Swift 1.5 Qwen3.8-27B GSQ-RCO IQ3_S (MTP)**, the former default gateway profile `swift` / model id `swift-1.5-qwen3.8-27b`:
  `/home/marvin/llm/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, 12,120,016,896 bytes,
  SHA256 `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5`.
  Source (pinned revision, to re-download):
  [ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF @ d74895b](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/resolve/d74895bbe5db4bec1e0024e7cc87d59c02d7631a/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf)
  (repository: https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF).
  The gateway profile was removed from `~/llm/serving/config.json` (recorded under `removed_profiles`), the default
  profile is now `qwen4-256k` (Strata Qwen4-35B-A3B UD-IQ4_XS), and `add_profiles.py` no longer re-creates Swift from
  the legacy top-level keys. Backup of the config before the change: `~/llm/serving/backups/swift-removal-20261204T201450`.
  Its runtime (`~/llm/llama.cpp`, shared with other profiles), qualification docs (`docs/swift-*.md`) and benchmark
  results are kept. Last measured: 6/6 strict on the frozen SWE-bench agent tasks (99 min total), see
  `docs/qwen4-35b-a3b-research-20261204.md`.
- Also removed the same day: the server copy of the converted Qwen4 UD-Q4_K_XL trunk
  (`~/llm/q4lab/models/q4kxl/qwen4-35b-a3b-trunk40.gguf`, 24.1 GB; rejected on the server at -22 % decode;
  reproducible from Unsloth's UD-Q4_K_XL shard 1 + `qwen4_split_gguf.py`), to make room for the Magnitude test.
