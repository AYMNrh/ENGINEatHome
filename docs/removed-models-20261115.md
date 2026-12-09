# Models selected for removal — 15 November 2026

Historical desktop checkpoint cleanup:

- Qwen3.8 Flash Next IQ3_S: `Strata-QAH-comparison\models\IQ3_S`
- Qwen3.8 Flash Next GSQ-RCO Coder IQ1_M: `Strata-QAH-comparison\models\Coder-IQ1_M-20261017`
- Qwen3.6 35B-A3B IQ3_XXS: `Strata-QAH-comparison\models\Qwen3.6-35B-A3B-IQ3_XXS`
- Qwen3.8 27B UD-IQ4_XS: `llama.cpp\models\Qwen3.8-27B-UD-IQ4_XS.gguf`

The two Flash Next variants shared a 26.82 GiB hard-linked shard. Benchmark results remain in the repository and results directories.

# Removed — 2 December 2026

Strata serving moved to the homelab on 19 November; these desktop copies were only used for the 9–24 November tests. Removed:

- `Strata-IQ3S-0160` (Qwen3.8 Flash Next GSQ-RCO IQ3_S weights + Strata 0.1.60/0.1.61 release bundles)
- `Strata-QAH-comparison\models\coder-IQ1_M`, `models\Dense-UD-IQ3_S`, `mtp`, `packs`, `dflash2`, `edge0-runtime`, `agent-tmp`
- `llama.cpp\strata-data`

Kept: `Strata-QAH-comparison\agent-results` (raw test logs) and `models\inkling-2-mini`.

# Removed — 4 December 2026 (homelab server)

- **Swift 1.5 Qwen3.8-27B GSQ-RCO IQ3_S (MTP)**, the former default gateway profile `swift` / model id `swift-1.5-qwen3.8-27b`:
  `~/llm/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, 12,120,016,896 bytes,
  SHA256 `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5`.
  Source (pinned revision, to re-download):
  [ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF @ d74895b](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/resolve/d74895bbe5db4bec1e0024e7cc87d59c02d7631a/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf)
  (repository: https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF).
  The gateway profile was removed from `~/llm/serving/config.json` (recorded under `removed_profiles`), the default
  profile is now `qwen4-256k` (Strata Qwen4-35B-A3B UD-IQ4_XS), and `add_profiles.py` no longer re-creates Swift from
  the legacy top-level keys. A private backup was kept.
  Its runtime (`~/llm/llama.cpp`, shared with other profiles), qualification docs (`docs/swift-*.md`) and benchmark
  results are kept. Last measured: 6/6 strict on the frozen SWE-bench agent tasks (99 min total), see
  `docs/qwen4-35b-a3b-research-20261204.md`.
- Also removed the same day: the server copy of the converted Qwen4 UD-Q4_K_XL trunk
  (`~/llm/q4lab/models/q4kxl/qwen4-35b-a3b-trunk40.gguf`, 24.1 GB; rejected on the server at -22 % decode;
  reproducible from Unsloth's UD-Q4_K_XL shard 1 + `qwen4_split_gguf.py`), to make room for the Magnitude test.

# Removed — 9 December 2026 (desktop and homelab server)

The Qwen4 research campaign closed on 9 December. Nothing below is used by a production profile, a rollback launcher or a kept
recipe; benchmark results stay in the repository. Sources are pinned for re-download (SHA256 = Hugging Face LFS object id).

- **Ternary Bonsai 2 27B Uncensored Heretic PTQ1_0** (desktop `F:\`, 5,946,648,928 bytes, never benchmarked here):
  [OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF @ 5ab50fd](https://huggingface.co/OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF/blob/5ab50fd49410941a8d4f97912303b1c7d458ffa2/Ternary-Bonsai-2-27B-Uncensored-Heretic-PTQ1_0.gguf),
  SHA256 `a18c3e17da397838305522b3ee877f9d2cbf4facd04ba01a394b22f3f3a477be`. [Card](models/bonsai2-heretic-ptq1.md)
- **Qwen3.8 27B DSpine b16 drafter, Q4_K_M** (desktop `ENGINEatHome\build\dspine`): [card](models/dspine-drafter.md), [results](dspine-results.md).
- **Ornith 1.5 9B DFlash drafter, Q4_K_M** and **EAGLE-3 Qwen3.5 9B head, Q8_0** (desktop `ENGINEatHome\build\ornith-dflash`):
  [card](models/ornith-dflash.md), [card](models/eagle3-qwen35-9b.md), [results](ornith-9b-testing-20261113.md).
- **Qwen4 UD-IQ4_XS shard 1** desktop copy (`F:\q4lab\hf\UD-IQ4_XS`, 20.5 GB): the server keeps its production copy; shard 2 (the IQ4_NL
  Engram, same file as the UD-Q4_K_XL shard 2) stays on the desktop for the rollback launcher.
- **Desktop Q4_K_XL + BF16 dense conversions** (`F:\q4lab\art\q4bf16`, `q4bf16z`) and the **IQ4_XS + BF16 desktop pack** (`art\iq4bf16`,
  its trunk already gone): rebuildable with [mixed-precision.md](mixed-precision.md); [card](models/desktop-q4-bf16.md).
- **2026-12-04 MTP pack** desktop copy (`F:\q4lab\art\mtp-rt-iq4nl`), superseded by the 2026-12-07 pack (the server keeps its copy for `qwen4-1m`).
- **64-chunk Q8_K_XL + Q8_0 KLD logit reference** (`F:\q4lab\maxq\kld\base-q8kxl-mix64.kld`, 8.1 GB): [card](models/q8kxl.md).
- **Server:** GSQ-RCO IQ3_XXS and IQ3_S conversions ([IQ3_XXS card](models/server-gsq-iq3xxs.md), [IQ3_S card](models/server-gsq-iq3s.md)) and
  the 16-chunk / 1-chunk KLD cuts. The `inkling-gsq` gateway profile, whose checkpoint was already gone, was retired
  ([card](models/inkling-gsq.md)); `serving/add_profiles.py` refuses to rebuild it.

Kept: GSQ-RCO IQ3_XXS (desktop default), UD-Q4_K_XL, the custom Q6_K + BF16 mix, the Q8_0 and IQ4_NL Engram files, the 2026-12-07 MTP pack,
and on the server stock UD-IQ4_XS and the selective-BF16 pack.
