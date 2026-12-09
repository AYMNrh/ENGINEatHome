# Engine support for multi-GPU (as of 2026-12-09)

What each engine documents for several GPUs, with the version and the date it was read. Engines move fast: re-check
before relying on any row, and treat "not re-verified" rows as pointers only.

## Strata v0.2.29 (app 0.2.29, Control 0.1.77, Qwen4 engine `strata-q4-lite` 0.1.77, released 2026-12-08)

Source: the release's own `docs/MULTI_GPU.md`, `docs/QWEN4_35B.md`, `docs/BATCHING.md` and `serve/server.py`, read
2026-12-09 from the v0.2.29 source archive, plus the same files on the main branch
(<https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md>).

| Capability | Status | How |
|---|---|---|
| Layer split (pipeline parallel) | **DOC** | run config `"gpu": [0, 1]`, `"layer_split": "auto"` or first-layer numbers (`"20"`); `strata launch --gpu 0,1`; setup `--gpus 0,1 --layer-split auto` |
| GPU roles | DOC | `"gpu_roles": {"1": "main", "0": "helper", "2": "off"}`, `"gpu_order": "as_given"`; `strata launch --gpu-roles 1=main,0=helper` |
| Per-card dense weights only | DOC | `STRATA_STAGE_TRIM` on by default (`=0` disables) |
| Last card holds head + MTP layer (~0.8 GB) | DOC | |
| Expert cache per card | DOC | each card caches experts of its own layers; `--resident-experts` works on a split (the RAM copy omits experts any card holds) |
| Hand-off without P2P/NVLink | DOC | through pinned host memory |
| WDDM pinning limit | DOC | "only 8 GiB of the expert arena is pinned on a multi-GPU run" under Windows/WSL2; override `STRATA_ARENA_PIN_GIB=N` |
| Pipelined prefill windows | DOC | default on AMD RDNA4; NVIDIA opt-in `--pipeline-windows 2` |
| Reserve on later cards | DOC | `--vram-reserve-later-mib N` |
| Skip the split if one card fits | DOC | `"split_skip_if_fits": true` / `--split-skip-if-fits` (needs `--layer-split auto`); a "FEWER CARDS" advisory line is printed |
| Low-memory fallback sequence | DOC | "short of GPU memory" steps for small cards |
| Other split knobs (main branch) | DOC | `--split-device`, `--prefill-pipe R`, `STRATA_SPLIT_CHUNK16K=1`, `STRATA_SPLIT_UNIFORM=1`, `STRATA_SPLIT_OVERLAP=1`, `STRATA_SPLIT_MTP_BATCH=1` and others: untested by us |
| Batch slots (continuous batching) | DOC | `"parallel": N` / `--batch N`; `--batch-mtp`, `--batch-groups`; Qwen4 measured with 8 slots x 262,144 on V100 |
| Data-parallel replicas | DOC | serving layer `--replicas N` (one engine per GPU group, routed by prefix-cache cost); `replica_shared_arena` = one shared expert arena (Windows named section / Linux memfd), arena mode only, incompatible with `--resident-experts`, `--mmap-experts`, `--resident-budget-gib`, needs ≥ 8 GiB free |
| Prefill/decode disaggregation | DOC | `--split-serve PREFILL,DECODE`; not recommended on alike cards |
| Two models on two NVIDIA cards | **not documented as run** | MULTI_GPU.md: measured on two AMD R9700; "two models on two NVIDIA cards were not run". Mode A is therefore PROPOSED. |
| Tensor parallel / expert parallel | not available | |
| Server API | DOC | `--host` (127.0.0.1 default; other addresses need a key), `--api-key` or `STRATA_API_KEY` (Bearer or `x-api-key`; comma-separated list), `--parallel`, `--max-queue`, `--queue-timeout`, `--idle-unload`, `--min-free-vram-mib`, `--strict-model`, `--shutdown-timeout`; endpoints `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/models`, `/v1/status`, `/v1/load`, `/v1/unload?wait=`, `/v1/vram`, `/health`, `/metrics`, `/metrics/prometheus`, `/slots`; a client disconnect cancels the turn |
| Device numbering | DOC | the serving layer sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` from `"gpu"` |

**Measurements in the docs (NVIDIA):**

- Qwen4-35B-A3B Q4_K_M on V100 16 GB, engine 0.1.73, 256K, c=1: 2 cards 101.7 chat / 96.7 agent decode tok/s vs 1 card
  77.8 / 81.0; with MTP (`--spec 4`) 2 cards 116.8 / 122.6 (acceptance 40.3 %). 1M context with INT8 KV and
  `--kv-resident 20480`: a needle at 1,035,830 tokens was found.
- 2x RTX 5090 (PCIe 4.0 x2 + x8), UD-Q4_K_XL, `STRATA_SPLIT_CHUNK16K=1`: 16K prompt 11.2 → 8.7 s, 32K 20.0 → 12.0 s,
  decode unchanged.
- RTX 5080 + RTX 3090 (2026-09-29, old engine): best split ≈ the 5080 alone. Two RTX 2080 Ti: 35.2 → 51.0 tok/s.

### Issue #8011: setup writes a single GPU for Qwen4 GGUF builds

<https://github.com/Niko1221/Strata/issues/8011>, opened 2026-12-05, read 2026-12-09; appears open (status "Backlog").

- **Reported on:** 2x RTX 5070 Ti 16 GB (sm_120), driver 621.24, Strata 0.2.27, Qwen4 engine 0.1.74
  (windows-x86_64-cuda-cuda13), UD-Q4_K_XL, 262,144 context, INT8 KV.
- **Problem:** `setup.py ... --gpus 0,1 --layer-split auto ...` printed "GPU 0 + GPU 1 together" but wrote
  `"gpu": 0`, no `layer_split`, `"gpus_asked": true`. The engine then used one card.
- **Workaround (verbatim from the issue):** edit the run config to

  ```json
  "gpu": [0, 1],
  "layer_split": "auto"
  ```

  and restart. `gpu` must be a JSON **array**, not `"0,1"` or `0` (a commenter's reading of the materializer).
  Alternative from a commenter (3x RTX 3060, Linux, 0.2.28): `strata launch --gpu 0,1,2` "is remembered from then on".
- **Result with the workaround [THIRD-PARTY]:** chat decode 244.7 tok/s, 4K prompt 3,809 tok/s, 16K prompt 6,534 tok/s,
  all 10,240 experts resident.
- **Fix status:** not in the v0.2.29 release notes; a fork commit (ambu50 `f78161a`) is not merged; linked PR #8082's
  state was not visible. Caution from the thread: `strata launch` writing into the launch directory once overwrote an
  unrelated profile (#7911); v0.2.29 says "a value you set by hand in a profile is never overwritten by a launch".
- **In this kit:** `scripts/launch/serve.py --gpu 0,1` writes the array form and `layer_split` itself, so the kit does
  not depend on the installer. `scripts/validation/dual_gpu_verify.py --expect-split` checks that both cards work.

### Release notes (read 2026-12-09)

- **0.2.29 (2026-12-08):** no multi-GPU changes. DFlash2 drafting opt-in on single NVIDIA cards.
- **0.2.28 (2026-12-05):** no multi-GPU lines; faster long-prompt reading on cards that cannot hold the whole model.
- **0.2.24 (2026-12-02), from a model-extracted summary, NOT verified verbatim:** PR #6986 "CUDA refuses a layer split
  with host experts on a later GPU"; PR #7354 "CUDA refuses RTX 50 COMPACT on several GPUs"; PR #7310 opt-in
  GPU-to-GPU signalling for expert exchange. If #7354 is real, the compact expert format may be refused on an RTX 50
  pair: check the engine log in stage 2.

## Forks

- **thread3d/strata** (<https://github.com/thread3d/strata>): a fork of upstream with the same MULTI_GPU text;
  pipeline split only. Nothing extra for two NVIDIA cards (read 2026-12-09).
- **PolyStrata** (<https://github.com/simplexai-labs/PolyStrata>, MIT): supports Qwen4 (`strata-poly --family qwen4`,
  `qwen4-gsq`); its multi-GPU page does not mention Qwen4 and reports tests on Linux with two cards only (read
  2026-12-09). Not evaluated by us.

## Other engines (NOT re-verified for this kit)

The 2026-12-09 attempt to re-read these pages failed, so the rows below are general knowledge plus our own
single-GPU measurements. Check the linked docs before use.

| Engine | Multi-GPU methods (general) | Qwen4-35B-A3B notes | Docs |
|---|---|---|---|
| llama.cpp | layer split `-sm layer` (default), row split `-sm row`, `--tensor-split`, `--main-gpu`; expert offload with `-ot` | our single-GPU measurements: 1.5-2.8x slower than Strata with CPU experts; used as the KLD reference | <https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md> |
| vLLM | tensor parallel, pipeline parallel, data parallel, expert parallel for some MoE | Qwen4 architecture support and GGUF/IQ quant support not verified; usually needs the full set of weights on the GPUs | <https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html> |
| SGLang | tensor, data, expert parallelism | not verified | <https://docs.sglang.ai/> |

Tensor-parallel engines assume fast GPU-to-GPU links; on two consumer cards over PCIe without P2P, measure before
expecting gains.
