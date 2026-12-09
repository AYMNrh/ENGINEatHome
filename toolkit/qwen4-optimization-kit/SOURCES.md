# Sources: every upstream file, pinned

SHA256 values are the Hugging Face LFS object ids or GitHub release asset digests, checked on 2026-12-09. Sizes are exact
bytes. `scripts/downloads/models.json` and `scripts/installation/install_strata.py` contain the same pins.

## Engine: Strata (MIT license)

Repository: <https://github.com/Niko1221/Strata>, release **v0.2.29** (tag commit `3f72fa282604`; engine and Control 0.1.77).

| Asset | Bytes | SHA256 |
|---|---|---|
| [strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz](https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz) (validated, Windows) | 694,765,674 | `01fadbf3d2e33d00c9a1be936c80a99563525a59e82b1d6fd6141341fc52b808` |
| [strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz](https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz) (validated, Linux) | 1,192,429,244 | `e6e77574c29c99a69d4c3997058c7fbc15a4db94b6bdb4de3403d03264f9104c` |
| [strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz](https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz) | 717,974,995 | `d158125045a892f4e403f633b00c272c32ff5de99dbc5c36f4581b9a098c7c41` |
| [strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda12.tar.gz](https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda12.tar.gz) | 1,165,028,368 | `7960a610a567d6cc3c3c14e5ca88edac75b2de9f51f4d9be1f95165d7638db8a` |
| [Source archive v0.2.29](https://github.com/Niko1221/Strata/archive/refs/tags/v0.2.29.tar.gz) (`terminal/` serving layer and tools) | | `ae410010d8eec6157e40fc097fb0c8194c828f21da46466521b3e0cdcf845cf8` as downloaded (GitHub may regenerate archives) |

Validated binaries: Windows `strata.exe` build `84b1e8307f54+cuda13.0` (sha256 `b0d4e9bca17a823753905d8aa49218fdb7f7fcad15318150362c542c8d4816f3`);
Linux `bin/strata` release-0.1.77-cuda12-12.9 (sha256 `3262e99a0395416f98140004ea306d9ab59c1a29edc99b6abe74a34705bb755d`).

## Model files (Apache-2.0; base model Qwen/Qwen4-35B-A3B)

### unsloth/Qwen4-35B-A3B-GGUF @ `85a51187d937d87d799be9a10fa30732ee31432c`

| File | Bytes | SHA256 | Used by |
|---|---|---|---|
| UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | server profiles |
| UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (**IQ4_NL Engram**) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | server profiles (same file as UD-Q4_K_XL shard 2) |
| UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | desktop-q4kxl |
| UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | custom Q6 + BF16 base |
| UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf | 40,530,169,952 | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` | BF16 donor (range reads only); KLD reference |
| UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf (**Q8_0 Engram**) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | desktop profiles (same file as UD-Q6_K_XL shard 2) |

### unsloth/Qwen4-35B-A3B-GGUF @ `400b9113d44de8dfb8541a690aebbeaf8f597d3b` (2026-12-07 MTP)

| File | Bytes | SHA256 |
|---|---|---|
| MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` |

### ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF @ `57c1c9fe6aeb68330d48cbe970f17e514896ba88` (Apache-2.0)

| File | Bytes | SHA256 |
|---|---|---|
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf | 16,613,949,728 | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |

### Historical (not needed by the profiles)

| Item | Pin |
|---|---|
| Basalt NVFP4 pack | `jesdga/Qwen4-35B-A3B-Basalt` @ `03fa7457eda12655d96f8aa13cfe3b5852ff6f0c`, `Qwen4-35B-A3B-NVFP4.basalt`, sha256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` |
| Basalt engine | `jesdga95/basalt` @ `fe03cb21` |
| llama.cpp | b12977 (`1579b0254`) for KLD and baselines |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `e2d57346` |
| Swift 1.5 | `ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF` @ `d74895bbe5db4bec1e0024e7cc87d59c02d7631a`, sha256 `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5` |
| Inkling 2 Mini | `unsloth/Inkling-2-Mini-GGUF` @ `8078d149286eec7193795413b9e0643da6d11fa1`, `Inkling-2-Mini-UD-IQ3_XXS.gguf`, sha256 `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` |

## Evaluation inputs

| Item | Source |
|---|---|
| SWE-bench Verified tasks | princeton-nlp/SWE-bench_Verified: the six instance ids are in [guides/agentic-coding.md](guides/agentic-coding.md) |
| DSH agent | npm `@deepseek-ai/dsh@0.2.2-rc.1` |
| KLD corpus | WikiText-2 raw test text + source files from a fixed checkout (`scripts/benchmarking/make_corpus.py`); the corpus itself is not redistributed |

## Research record

The full research history (ledgers, every capture, the SWE-bench harness `agent_eval.py` and its image recipe
`build_dsh_images.sh`) is kept in the author's public ENGINEatHome repository; ask the person who gave you this kit for
the link. This kit is self-contained: you do not need that repository.
